"""Fixed, unlabeled rate scaling followed by a bounded readout ablation study."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from flycore.connectome_data import sha256_file
from flycore.population import PopulationCore
from flycore.training import run_episode
from worlds.population_world import PopulationCodeWorld
from .calibrate_connectome import load_candidate
from .diagnose_readout import diagnose
from .real_connectome_pilot import run_pilot


def fit_feature_scale(samples, *, quantile=0.95, floor=1 / 64):
    """No labels, centering or invented activity; dead channels retain gain 1."""
    values = np.asarray(samples, dtype=float)
    if (values.ndim != 2 or not len(values) or values.shape[1] != 8
            or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)
            or not 0 < quantile <= 1 or not 0 < floor <= 1):
        raise ValueError("invalid feature calibration samples or quantile/floor")
    q = np.quantile(values, quantile, axis=0)
    active = np.any(values > 0, axis=0)
    scale = np.where(active, 1 / np.maximum(q, floor), 1.0)
    return dict(feature_scale=scale.tolist(), quantile=quantile, floor=floor,
                quantile_values=q.tolist(), windows=len(values),
                active_window_fraction=(values > 0).mean(axis=0).tolist(),
                clipped_window_fraction=(values * scale > 1).mean(axis=0).tolist(),
                dead_channels=np.flatnonzero(~active).tolist())


def prepare(base_config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(Path(base_config).read_text(encoding="utf-8"))
    protocol = dict(training_episodes_per_stage=100, evaluation_episodes=100,
                    seeds=[7, 11, 23], stages=[0, 1, 2],
                    conditions=["original", "shuffled", "frozen"],
                    variants=["scaled_bias", "scaled_no_bias"],
                    fit_seed=2026, fit_episodes_per_stage=20, quantile=0.95, floor=1/64,
                    diagnostic_episodes=20, rollout_episodes=100,
                    normalization="Fixed positive diagonal gain then clip to [0,1]; no centering.",
                    control_scaling="Fit on original only, identical frozen gains in all conditions.",
                    interpretation="Partial design using archived raw+bias pilot; not a full factorial or a biological claim.",
                    decision="No Stage 3; inspect success, full-episode ablation and shuffled jointly; no retuning on results.",
                    base_config_sha256=sha256_file(base_config))
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    circuit, populations, nt = load_candidate(config["candidate_folder"])
    agent = PopulationCore(circuit, populations, nt, signs=config["transmitter_signs"],
                           transform=config["transform"], scale=config["scale"],
                           input_current=config["input_current"], seed=protocol["fit_seed"])
    samples = []
    decode = agent.decode_action

    def collect(mask=None, *, deterministic=False):
        samples.append(agent.neural_activity.copy())
        return decode(mask, deterministic=deterministic)

    agent.decode_action = collect
    for stage in protocol["stages"]:
        world = PopulationCodeWorld(stage, max_tokens=populations["max_tokens"])
        for _ in range(protocol["fit_episodes_per_stage"]):
            run_episode(agent, world, duration_ms=config["duration_ms"], learn=False,
                        mask_actions=True, max_actions=world.max_tokens)
    if agent.readout.updates or agent.readout.weights.any():
        raise RuntimeError("feature fitting must not train the policy")
    fit = fit_feature_scale(samples, quantile=protocol["quantile"], floor=protocol["floor"])
    fit.update(training=False, rewards_used_for_fit=False, seed=protocol["fit_seed"],
               source="Untrained masked-uniform policy, 20 episodes per Stage 0/1/2.",
               population_sha256=sha256_file(Path(config["candidate_folder"]) / "populations.json"))
    np.save(output / "feature_samples.npy", np.asarray(samples))
    (output / "feature_calibration.json").write_text(json.dumps(fit, indent=2), encoding="utf-8")
    for variant in protocol["variants"]:
        proposed = dict(config, feature_scale=fit["feature_scale"],
                        readout_config=dict(include_bias=variant == "scaled_bias"),
                        pilot_episodes_per_stage=100, evaluation_episodes=100, seeds=protocol["seeds"],
                        feature_calibration_sha256=sha256_file(output / "feature_calibration.json"))
        (output / f"{variant}.yaml").write_text(yaml.safe_dump(proposed), encoding="utf-8")
    return fit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/runs/readout-dependence"))
    parser.add_argument("--base-config", type=Path, default=Path("configs/real_connectome_pilot.yaml"))
    parser.add_argument("--calibration", type=Path, default=Path("data/analysis/weight_calibration.json"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepared", action="store_true")
    args = parser.parse_args(argv)
    if not args.prepared:
        fit = prepare(args.base_config, args.output)
        print(json.dumps(fit), flush=True)
    if args.prepare_only:
        return
    protocol = json.loads((args.output / "protocol.json").read_text(encoding="utf-8"))
    for variant in protocol["variants"]:
        result = run_pilot(args.output / f"{variant}.yaml", args.calibration, args.output / variant)
        if result["status"] != "completed":
            raise RuntimeError(f"{variant} failed its preflight; training stopped")
        diagnose(args.output / variant, args.output / f"{variant}_diagnostics.json",
                 episodes=protocol["diagnostic_episodes"], rollout_episodes=protocol["rollout_episodes"])


if __name__ == "__main__":
    main()
