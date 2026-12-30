"""No-training scale sweep, population response tests and gated stability checks."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from flycore.population import PopulationCore
from flycore.connectome_data import sha256_file
from worlds.population_world import PopulationCodeWorld
from .select_connectome import KNOWN_NT, POLICIES

SCALES = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
INPUTS = {"low": 40.0, "medium": 80.0, "high": 200.0}


def load_candidate(folder):
    folder = Path(folder)
    spec = yaml.safe_load((folder / "candidate.yaml").read_text(encoding="utf-8"))
    if sha256_file(folder / "circuit.npz") != spec["circuit_sha256"]:
        raise ValueError("candidate circuit checksum mismatch")
    with np.load(folder / "circuit.npz", allow_pickle=False) as file:
        circuit = {key: file[key] for key in file.files}
    populations = json.loads((folder / "populations.json").read_text(encoding="utf-8"))
    nt = pq.read_table(folder / "neurons.parquet", columns=["consensus_nt"])["consensus_nt"].to_pylist()
    return circuit, populations, nt


def probe(agent, observation, *, on_ticks=120, off_ticks=60):
    """Return rates in Hz, with input cells excluded from propagation checks."""
    agent.reset()
    agent.inject_observation(observation)
    counts = np.zeros(len(agent.ids), dtype=np.int32)
    trace, minimum, maximum = [], float("inf"), -float("inf")
    feature_sum = np.zeros(len(agent.actions))
    finite = True
    for tick in range(on_ticks + off_ticks):
        if tick == on_ticks:
            agent.inject_observation(np.zeros(agent.observation_size))
        agent.simulate(1)
        if tick < on_ticks:
            counts += agent.last_spike_counts
            feature_sum += agent.neural_activity
        trace.append(agent.last_spike_trace[0])
        voltage = agent.engine.voltage
        finite &= bool(np.isfinite(voltage).all())
        minimum, maximum = min(minimum, float(voltage.min())), max(maximum, float(voltage.max()))
    rates = counts / (on_ticks * agent.engine.dt / 1000)
    driven = np.zeros(len(agent.ids), dtype=bool); driven[agent.input_indices.ravel()] = True
    output_rates = rates[agent.output_indices].mean(axis=1)
    on_mean, off_mean = float(np.mean(trace[:on_ticks])), float(np.mean(trace[-max(1, off_ticks // 2):]))
    max_hz = 1000 / (agent.engine.dt * (agent.engine.refractory_steps + 1))
    result = dict(fraction_firing=float((counts > 0).mean()), mean_firing_rate_hz=float(rates.mean()),
                  median_firing_rate_hz=float(np.median(rates)), silent_fraction=float((counts == 0).mean()),
                  saturated_fraction=float((rates >= 0.8 * max_hz).mean()),
                  noninput_fraction_firing=float((counts[~driven] > 0).mean()),
                  output_population_rate_hz=output_rates.tolist(), active_output_populations=int((output_rates > 0).sum()),
                  readout_feature_mean=(feature_sum / on_ticks).tolist(),
                  voltage_min=minimum, voltage_max=maximum, finite=finite,
                  spike_count_over_time=trace, on_mean_spikes_per_tick=on_mean, off_tail_mean_spikes_per_tick=off_mean,
                  activity_cv=float(np.std(trace[:on_ticks]) / max(on_mean, 1e-12)),
                  on_first_half_mean=float(np.mean(trace[:on_ticks // 2])),
                  on_second_half_mean=float(np.mean(trace[on_ticks // 2:on_ticks])))
    result["safe_dynamics"] = bool(finite and minimum >= -200 and maximum <= 0
                                    and result["saturated_fraction"] < 0.05 and result["fraction_firing"] < 0.8
                                    and off_mean <= 0.5 * on_mean + 1)
    result["propagates_to_output"] = bool(result["noninput_fraction_firing"] >= 0.01 and result["active_output_populations"] >= 4)
    return result


def stability_validation(agent, *, windows=120, seed=2026):
    """120 short windows, all on the same continuous network; no weight updates."""
    if not 100 <= windows <= 1000:
        raise ValueError("stability validation requires 100..1000 windows")
    rng = np.random.default_rng(seed)
    patterns = []
    for window in range(windows):
        x = np.zeros(agent.observation_size)
        if window % 3 != 2:
            x[0] = 1
            x[1 + window % 2] = 1
            x[5:11] = rng.uniform(-1, 1, 6)
            x[11 + window % 8] = 1
        patterns.append(x)

    def execute(candidate):
        candidate.reset()
        traces, responses, minima, maxima, fractions = [], [], [], [], []
        finite = True
        for observation in patterns:
            candidate.inject_observation(observation)
            candidate.simulate(12)
            traces.append(int(candidate.last_spike_counts.sum()))
            responses.append(candidate.neural_activity.copy())
            minima.append(candidate.last_voltage_min); maxima.append(candidate.last_voltage_max)
            fractions.append(float((candidate.last_spike_counts >= 4).mean()))
            finite &= candidate.last_finite
        return dict(spike_counts=traces, responses=np.array(responses).tolist(), voltage_min=min(minima),
                    voltage_max=max(maxima), finite=finite, max_saturated_fraction=max(fractions))

    first = execute(copy.deepcopy(agent)); second = execute(copy.deepcopy(agent))
    same = first == second
    response = np.asarray(first["responses"])
    response_change = float(np.max(np.ptp(response, axis=0)))
    activity = np.array(first["spike_counts"])
    on = float(activity[np.arange(windows) % 3 != 2].mean())
    off = float(activity[np.arange(windows) % 3 == 2].mean())
    # Independently stimulate two different signed feature populations from rest.
    distinct = []
    for feature in (5, 7):
        candidate = copy.deepcopy(agent)
        x = np.zeros(agent.observation_size); x[feature] = 1
        measurement = probe(candidate, x)
        distinct.append(measurement["output_population_rate_hz"])
    distinct_delta = float(np.linalg.norm(np.array(distinct[0]) - np.array(distinct[1])))
    numerical = bool(same and first["finite"] and first["voltage_min"] >= -200 and first["voltage_max"] <= 0
                     and first["max_saturated_fraction"] < 0.05 and on > 0 and off < on)
    responsive = bool(response_change > 0 and distinct_delta > 0)
    passed = numerical and responsive
    return dict(**first, windows=windows, repeatable=same, mean_on_spikes=on, mean_off_spikes=off,
                response_range=response_change, distinct_input_response_l2=distinct_delta,
                distinct_input_responses=distinct, numerically_safe=numerical, responsive=responsive, passed=passed)


def calibrate(root, output):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    world = PopulationCodeWorld(1, max_tokens=8)
    observation = world.observe()
    protocol = dict(training=False, scales=list(SCALES), transforms=["linear", "sqrt", "log"], input_currents=INPUTS,
                    on_ticks=120, off_ticks=60, dt_ms=1, refractory_steps=2,
                    gates=dict(voltage_range=[-200, 0], saturated_fraction_below=0.05, fraction_firing_below=0.8,
                               off_tail_max="0.5 * on_mean + 1 spike/tick", noninput_fraction_at_least=0.01,
                               active_output_populations_at_least=4),
                    note="Engineering gates chosen before the sweep; not biological ground truth.")
    protocol["ranking"] = "pass gates, safe input levels, active outputs, proximity to 10% noninput firing, low persistence, smaller scale"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_name("calibration_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    policy_folder = Path("configs/sign_policies"); policy_folder.mkdir(parents=True, exist_ok=True)
    for name, signs in POLICIES.items():
        (policy_folder / f"{name}.yaml").write_text(yaml.safe_dump(dict(name=name, transmitter_signs=signs,
            excluded_labels=sorted(KNOWN_NT - set(signs)) + ["unclear", None],
            unknown_transmitters="exclude", interpretation="simulation assumptions; not biological truth")), encoding="utf-8")
    rows = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and (p / "circuit.npz").exists()):
        circuit, populations, nt = load_candidate(folder)
        for policy, signs in POLICIES.items():
            for model in protocol["transforms"]:
                agent = PopulationCore(circuit, populations, nt, signs=signs, transform=model)
                for scale in SCALES:
                    agent.engine.scale = scale
                    levels = {}
                    for level, current in INPUTS.items():
                        agent.input_current = current
                        levels[level] = probe(agent, observation)
                    eligible = all(r["safe_dynamics"] for r in levels.values()) and levels["medium"]["propagates_to_output"]
                    row = dict(candidate=folder.name, policy=policy, transform=model, scale=scale,
                               levels=levels, passes_screen=eligible)
                    rows.append(row)
                print(f"Calibrated {folder.name}: {policy}/{model}", flush=True)
    return finalize_calibration(rows, protocol, root, output)


def finalize_calibration(rows, protocol, root, output):
    """Try ranked screen-passers until one also passes independent stability gates."""
    root, output = Path(root), Path(output)
    def rank(row):
        m = row["levels"]["medium"]
        return (row["passes_screen"], sum(v["safe_dynamics"] for v in row["levels"].values()),
                m["active_output_populations"], -abs(m["noninput_fraction_firing"] - 0.1),
                -m["off_tail_mean_spikes_per_tick"], -row["scale"])
    ranked = sorted(rows, key=rank, reverse=True)
    selected, attempts = ranked[0], []
    eligible = [r for r in ranked if r["passes_screen"]] or ranked[:1]
    observation = PopulationCodeWorld(1, max_tokens=8).observe()
    for row in eligible:
        circuit, populations, nt = load_candidate(root / row["candidate"])
        kwargs = dict(signs=POLICIES[row["policy"]], transform=row["transform"],
                      scale=row["scale"], input_current=INPUTS["medium"])
        agent = PopulationCore(circuit, populations, nt, **kwargs)
        validation = stability_validation(agent)
        shuffle = PopulationCore(circuit, populations, nt, condition="shuffled", **kwargs)
        shuffle_safe = probe(shuffle, observation)["safe_dynamics"]
        attempts.append(dict(candidate=row["candidate"], policy=row["policy"], transform=row["transform"],
                             scale=row["scale"], stability=validation, shuffled_safe=shuffle_safe))
        print(f"Stability {row['candidate']}/{row['policy']}/{row['transform']}/{row['scale']}: {validation['passed']}", flush=True)
        if row["passes_screen"] and validation["passed"] and shuffle_safe:
            selected = row
            break
    selected_attempt = next(a for a in attempts if all(a[k] == selected[k] for k in ("candidate", "policy", "transform", "scale")))
    validation = selected_attempt["stability"]
    circuit, populations, nt = load_candidate(root / selected["candidate"])
    # All five architecture conditions can be compared without learning.
    diagnostics = {}
    for condition in ("original", "shuffled", "frozen_activity", "random_activity", "frozen_readout", "internal_plasticity"):
        control = PopulationCore(circuit, populations, nt, signs=POLICIES[selected["policy"]],
                                 transform=selected["transform"], scale=selected["scale"],
                                 input_current=INPUTS["medium"], condition=condition)
        diagnostics[condition] = probe(control, observation)
    approved = bool(selected["passes_screen"] and validation["passed"] and diagnostics["shuffled"]["safe_dynamics"])
    recommendation = {k: selected[k] for k in ("candidate", "policy", "transform", "scale")}
    config = dict(schema_version=1, engine="population", candidate_folder=str((root / selected["candidate"]).resolve()),
                  populations="populations.json", **recommendation, transmitter_signs=POLICIES[selected["policy"]],
                  input_current=INPUTS["medium"], dt_ms=1, duration_ms=12, training_enabled=approved,
                  readout_features="output_populations_only", internal_plasticity=False,
                  stage_limit=2, seeds=[7, 11, 23], max_episodes_per_stage=500,
                  pilot_episodes_per_stage=100, evaluation_episodes=100)
    config_path = Path("configs/real_connectome_pilot.yaml")
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = dict(protocol=protocol, measurements=rows, screen_passes=sum(r["passes_screen"] for r in rows),
                  selected_for_validation=recommendation, selected_passes_screen=selected["passes_screen"],
                  validation_attempts=attempts,
                  stability=validation, diagnostics=diagnostics, training_approved=approved,
                  recommendation=recommendation if approved else None,
                  note="If no candidate passes, selected_for_validation is a failed diagnostic candidate, not an approved scale.")
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Connectome ağırlık kalibrasyonu", "", f"Eğitim yapılmadı. {len(rows)} graph/policy/model/scale kombinasyonu, her biri üç girdi seviyesi.",
             f"Ön elemeden geçen: {report['screen_passes']}. 120 pencere stabilite testi: {validation['passed']}.",
             f"Pilot eğitim kapısı: **{approved}**.", "", f"İncelenen aday: `{recommendation}`.",
             "Ham sinaps sayıları korunur; efektif ağırlık scale × linear/sqrt/log1p dönüşümüdür.",
             "İşaret politikaları biyolojik gerçek değil, modelleme varsayımlarıdır.", "",
             "| Girdi | Ateşleyen oranı | Ortalama Hz | Medyan Hz | Sessiz oranı | Saturated oranı | Girdi dışı ateşleme | Aktif çıktı | V min | Uyaran sonrası |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for level, m in selected["levels"].items():
        lines.append(f"| {level} | {m['fraction_firing']:.4f} | {m['mean_firing_rate_hz']:.3f} | {m['median_firing_rate_hz']:.3f} | {m['silent_fraction']:.4f} | {m['saturated_fraction']:.4f} | {m['noninput_fraction_firing']:.4f} | {m['active_output_populations']} | {m['voltage_min']:.2f} | {m['off_tail_mean_spikes_per_tick']:.3f} |")
    lines += ["", f"Tekrarlanabilirlik: {validation['repeatable']}; farklı girdi popülasyonlarının çıktı farkı (L2): {validation['distinct_input_response_l2']:.4f}.",
              "Tüm tarama ölçümleri, spike zaman serileri, değişkenlik ve kontrol koşulları JSON dosyasındadır.",
              "Rastgele/sabit aktivite kontrolleri gerçek spike oranlarıyla eşleştirilmiş değildir; ilk mimari kontrollerdir."]
    output.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subgraphs", type=Path, default=Path("data/analysis/subgraphs"))
    parser.add_argument("--output", type=Path, default=Path("data/analysis/weight_calibration.json"))
    parser.add_argument("--revalidate", action="store_true", help="Reuse recorded sweep values; repeat all eligible stability gates")
    args = parser.parse_args(argv)
    if args.revalidate:
        report = json.loads(args.output.read_text(encoding="utf-8"))
        backup = args.output.with_name(args.output.stem + ".before_revalidation.json")
        with backup.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        return finalize_calibration(report["measurements"], report["protocol"], args.subgraphs, args.output)
    return calibrate(args.subgraphs, args.output)


if __name__ == "__main__":
    main()
