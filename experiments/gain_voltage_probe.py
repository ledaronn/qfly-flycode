"""Diagnose output-neuron subthreshold voltage and synaptic gain propagation.

Read-only calibration probe: never updates readout or connectome weights.
Tests whether subthreshold task signal already reaches the 128 output neurons
and whether scaling LIF synaptic gain (1x, 2x, 4x, 8x) converts subthreshold
internal signal into stable output spikes without runaway activity.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import latest_path, restore_live
from flycore.live_session import LiveSession
from worlds.curriculum import Task
from worlds.example_world import EncodedWorld
from worlds.python_world import ARITHMETIC_KINDS, MIXED_SPLITS, target_for
from .connectome_signal_probe import score_features, select_top_anova_f, select_top_variance


def pooled_output_voltage(voltage, output_indices):
    """Mean membrane voltage per action output pool (shape: (n_actions,))."""
    voltage = np.asarray(voltage, dtype=float)
    return voltage[output_indices].mean(axis=1)


def simulate_with_stability(agent, duration_ms):
    """Run LIF simulation and return stability diagnostics without crashing on gain sweeps."""
    agent.simulate(duration_ms)
    stable = bool(
        agent.last_finite
        and agent.last_voltage_min >= -200.0
        and agent.last_voltage_max <= 0.0
    )
    return stable


def run(source, output, decision_ms=12, blocks_per_split=20, multipliers=(1.0, 2.0, 4.0, 8.0)):
    if type(decision_ms) is not int or decision_ms not in (12, 36):
        raise ValueError('decision_ms must be 12 or 36')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / 'source_live_state.npz'
    snapshot.write_bytes(Path(source).read_bytes())

    session = LiveSession(output=output / 'bootstrap', resume=False)
    restore_live(session, snapshot)
    base_agent = copy.deepcopy(session.agent)
    base_agent.capture_spike_frames = False
    base_scale = float(base_agent.engine.scale)

    n_neurons = len(base_agent.ids)
    input_idx = np.sort(base_agent.input_indices.ravel())
    output_idx = np.sort(base_agent.output_indices.ravel())
    io_mask = np.zeros(n_neurons, dtype=bool)
    io_mask[input_idx] = True
    io_mask[output_idx] = True
    internal_idx = np.flatnonzero(~io_mask)

    protocol = dict(
        source=str(source),
        source_sha256=sha256_file(snapshot),
        seeds=[1701, 1702, 1703],
        blocks_per_split=blocks_per_split,
        encoding='relative_v2',
        warmup_ms=36,
        decision_ms=decision_ms,
        prefixes=['INPUT', 'CONST_1'],
        base_scale=base_scale,
        multipliers=list(multipliers),
        diagnostic_only=True,
        classifier='Train-standardized ridge, alpha=1.0; all selection and scaling fitted on train split only',
        automatic_promotion=False,
    )
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    (output / 'source_hashes.json').write_text(
        json.dumps(
            {
                p: sha256_file(p)
                for p in (__file__, 'experiments/connectome_signal_probe.py', 'flycore/population.py', 'worlds/example_world.py')
            },
            indent=2,
        ),
        encoding='utf-8',
    )

    weights = base_agent.readout.weights.copy()
    matrix = base_agent.base_matrix.data.copy()
    updates = base_agent.readout.updates

    results_by_mult = {}
    for mult in multipliers:
        agent = copy.deepcopy(base_agent)
        agent.engine.scale = base_scale * float(mult)
        per_seed = []
        stable_all = True
        min_v = float('inf')
        max_v = float('-inf')
        spike_counts_per_window = []

        for seed in protocol['seeds']:
            rng = np.random.default_rng(seed)
            data = {
                split: {
                    pos: dict(
                        labels=[],
                        smooth_8=[],
                        output_128_spike=[],
                        output_8_voltage=[],
                        output_128_voltage=[],
                        internal_spikes=[],
                        internal_voltage=[],
                    )
                    for pos in range(3)
                }
                for split in ('train', 'heldout')
            }
            for split in ('train', 'heldout'):
                for _ in range(blocks_per_split):
                    xs = list(map(int, rng.choice(MIXED_SPLITS[split][0], size=3, replace=False)))
                    for kind in ARITHMETIC_KINDS:
                        world = EncodedWorld(kind, encoding='relative_v2', require_output=True, max_tokens=16)
                        world.task = Task(2, kind, tuple((x, target_for(kind, x)) for x in xs), (), ())
                        agent.reset()
                        for pos, token in enumerate(('INPUT', 'CONST_1', None)):
                            agent.inject_observation(world.observe())
                            if pos == 0:
                                stable_all &= simulate_with_stability(agent, 36)
                            stable_all &= simulate_with_stability(agent, decision_ms)
                            min_v = min(min_v, float(agent.last_voltage_min))
                            max_v = max(max_v, float(agent.last_voltage_max))
                            spike_counts_per_window.append(int(agent.last_spike_counts.sum()))
                            rates = agent.last_spike_counts / float(decision_ms)
                            scaled = agent.neural_activity * agent.feature_scale
                            smooth_8 = scaled / (1.0 + scaled)
                            bucket = data[split][pos]
                            bucket['labels'].append(ARITHMETIC_KINDS.index(kind))
                            bucket['smooth_8'].append(smooth_8.copy())
                            bucket['output_128_spike'].append(rates[output_idx].copy())
                            bucket['output_8_voltage'].append(pooled_output_voltage(agent.engine.voltage, agent.output_indices))
                            bucket['output_128_voltage'].append(agent.engine.voltage[output_idx].copy())
                            bucket['internal_spikes'].append(rates[internal_idx].copy())
                            bucket['internal_voltage'].append(agent.engine.voltage[internal_idx].copy())
                            if token:
                                world.program.append(token)

            seed_positions = {}
            activity_stats = {}
            for pos in range(3):
                tr = data['train'][pos]
                he = data['heldout'][pos]
                y_tr = np.asarray(tr['labels'], dtype=int)
                y_he = np.asarray(he['labels'], dtype=int)

                tr_int_s = np.asarray(tr['internal_spikes'], dtype=float)
                he_int_s = np.asarray(he['internal_spikes'], dtype=float)
                tr_int_v = np.asarray(tr['internal_voltage'], dtype=float)
                he_int_v = np.asarray(he['internal_voltage'], dtype=float)
                tr_out_s = np.asarray(tr['output_128_spike'], dtype=float)
                he_out_s = np.asarray(he['output_128_spike'], dtype=float)
                tr_out_v = np.asarray(tr['output_128_voltage'], dtype=float)
                he_out_v = np.asarray(he['output_128_voltage'], dtype=float)

                activity_stats[str(pos)] = dict(
                    active_output_neurons=int((tr_out_s.max(axis=0) > 0).sum()),
                    varying_output_voltage_neurons=int((tr_out_v.std(axis=0) > 1e-6).sum()),
                    active_internal_neurons=int((tr_int_s.max(axis=0) > 0).sum()),
                    varying_internal_voltage_neurons=int((tr_int_v.std(axis=0) > 1e-6).sum()),
                )

                idx_s_var = select_top_variance(tr_int_s, 128)
                idx_s_f = select_top_anova_f(tr_int_s, y_tr, 128)
                idx_v_var = select_top_variance(tr_int_v, 128)
                idx_v_f = select_top_anova_f(tr_int_v, y_tr, 128)

                seed_positions[str(pos)] = dict(
                    smooth_8=score_features(tr['smooth_8'], y_tr, he['smooth_8'], y_he),
                    output_128_spike=score_features(tr_out_s, y_tr, he_out_s, y_he),
                    output_8_voltage=score_features(tr['output_8_voltage'], y_tr, he['output_8_voltage'], y_he),
                    output_128_voltage=score_features(tr_out_v, y_tr, he_out_v, y_he),
                    internal_spike_var_128=score_features(tr_int_s[:, idx_s_var], y_tr, he_int_s[:, idx_s_var], y_he),
                    internal_spike_f_128=score_features(tr_int_s[:, idx_s_f], y_tr, he_int_s[:, idx_s_f], y_he),
                    internal_voltage_var_128=score_features(tr_int_v[:, idx_v_var], y_tr, he_int_v[:, idx_v_var], y_he),
                    internal_voltage_f_128=score_features(tr_int_v[:, idx_v_f], y_tr, he_int_v[:, idx_v_f], y_he),
                )
            per_seed.append(dict(seed=seed, activity_stats=activity_stats, positions=seed_positions))

        keys = list(per_seed[0]['positions']['0'].keys())
        aggregate = {}
        for pos in ('0', '1', '2'):
            aggregate[pos] = {}
            for key in keys:
                correct = sum(r['positions'][pos][key]['correct'] for r in per_seed)
                total = sum(r['positions'][pos][key]['total'] for r in per_seed)
                aggregate[pos][key] = dict(correct=correct, total=total, accuracy=correct / total)

        mult_key = f'{mult:g}x'
        results_by_mult[mult_key] = dict(
            multiplier=float(mult),
            scale=base_scale * float(mult),
            stable_all=bool(stable_all),
            min_voltage=min_v,
            max_voltage=max_v,
            mean_spikes_per_window=float(np.mean(spike_counts_per_window)),
            active_stats_seed0_pos0=per_seed[0]['activity_stats']['0'],
            aggregate=aggregate,
            runs=per_seed,
        )
        print(
            json.dumps(
                dict(
                    mult=mult_key,
                    stable=stable_all,
                    mean_spikes=round(float(np.mean(spike_counts_per_window)), 1),
                    active_pos0=per_seed[0]['activity_stats']['0'],
                    pos0={k: round(v['accuracy'], 4) for k, v in aggregate['0'].items()},
                )
            ),
            flush=True,
        )

    np.testing.assert_array_equal(weights, base_agent.readout.weights)
    np.testing.assert_array_equal(matrix, base_agent.base_matrix.data)
    assert updates == base_agent.readout.updates and sha256_file(source) == protocol['source_sha256']

    report = dict(
        status='completed',
        protocol=protocol,
        results=results_by_mult,
        weights_unchanged=True,
        matrix_unchanged=True,
        updates_unchanged=True,
        source_unchanged=True,
    )
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

    analysis = Path('data/analysis')
    (analysis / 'gain_voltage_probe_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

    lines = [
        '# Çıktı voltajı ve LIF sinaptik kazanç kalibrasyon taraması',
        '',
        f"Salt-okunur tanısal tarama: ağırlık/connectome güncellenmedi. 3 seed (`1701, 1702, 1703`), konum başına 240 ayrık heldout örnek, `relative_v2`, 36 ms yerleşme + {decision_ms} ms karar penceresi, temel sinaptik kazanç `scale={base_scale}`.",
        '',
        '## Kararlılık ve aktif nöron sayıları (konum 0, seed 1701)',
        '',
        '| Kazanç | Kararlı | Ort. spike/pencere | Aktif çıktı (/128) | Değişen çıktı voltajı (/128) | Aktif iç (/9408) | Değişen iç voltajı (/9408) |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for mult_key, item in results_by_mult.items():
        st = item['active_stats_seed0_pos0']
        lines.append(
            f"| `{mult_key}` | {item['stable_all']} | {item['mean_spikes_per_window']:.1f} | "
            f"{st['active_output_neurons']} | {st['varying_output_voltage_neurons']} | "
            f"{st['active_internal_neurons']} | {st['varying_internal_voltage_neurons']} |"
        )

    lines += [
        '',
        '## Heldout görev ayrımı doğruluğu — Konum 0 / Konum 1 / Konum 2 (3 seed toplamı, /240)',
        '',
        '| Kazanç | `smooth_8` | `output_128_spike` | `output_8_voltage` | `output_128_voltage` | `internal_spike_var_128` | `internal_spike_f_128` | `internal_voltage_var_128` | `internal_voltage_f_128` |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    cols = [
        'smooth_8',
        'output_128_spike',
        'output_8_voltage',
        'output_128_voltage',
        'internal_spike_var_128',
        'internal_spike_f_128',
        'internal_voltage_var_128',
        'internal_voltage_f_128',
    ]
    for mult_key, item in results_by_mult.items():
        agg = item['aggregate']
        cells = ' | '.join(
            f"{agg['0'][c]['accuracy']:.1%} / {agg['1'][c]['accuracy']:.1%} / {agg['2'][c]['accuracy']:.1%}"
            for c in cols
        )
        lines.append(f'| `{mult_key}` | {cells} |')

    lines += [
        '',
        '## Yorumlama ve denetim',
        '',
        '- `output_8_voltage` ve `output_128_voltage` mevcut 128 çıktı nöronunun kendi eşik altı membran potansiyelini ölçer; yeni nöron veya duyusal kestirme eklenmez.',
        '- `*_var_*` seçimi tamamen etiketsizdir; `*_f_*` seçimi yalnız eğitim etiketli tanısal üst sınırdır.',
        '- Bu tanısal kalibrasyon kod üretim başarısı değildir; aktör eğitilmedi ve ana canlı model (200 bölüm / 200 güncelleme) değiştirilmedi.',
        '',
        'Ham kayıt: `data/runs/gain-voltage-probe/report.json`; özet: `data/analysis/gain_voltage_probe_summary.json`.',
    ]
    (analysis / 'gain_voltage_probe_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--decision-ms', type=int, choices=(12, 36), default=12)
    args = parser.parse_args()
    run(args.source or latest_path('data/runs/live-python'), args.output, args.decision_ms)
