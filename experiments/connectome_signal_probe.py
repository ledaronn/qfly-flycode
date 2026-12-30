"""Diagnose where task-discriminative signal lives across the 10,000-neuron connectome.

Read-only diagnostic: never updates readout or connectome weights. All feature
selection (label-free variance or diagnostic train-only F-score) and ridge
standardization are fitted strictly on the train split and scored on disjoint
heldout inputs.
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
from .output_signal_study import ridge_probe
from .train_mixed_python import checked_simulate


def select_top_variance(train_matrix, k):
    """Label-free selection of top-k columns by train-split variance (fixed tie-break)."""
    train_matrix = np.asarray(train_matrix, dtype=float)
    if train_matrix.ndim != 2 or k <= 0 or k > train_matrix.shape[1]:
        raise ValueError('invalid matrix or k for variance selection')
    variances = train_matrix.var(axis=0)
    # Stable descending sort by variance, then ascending index.
    order = np.lexsort((np.arange(train_matrix.shape[1]), -variances))
    return order[:k]


def select_top_anova_f(train_matrix, labels, k):
    """Diagnostic-only selection of top-k columns by train-split one-way ANOVA F-score."""
    train_matrix = np.asarray(train_matrix, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if train_matrix.ndim != 2 or len(labels) != len(train_matrix) or k <= 0 or k > train_matrix.shape[1]:
        raise ValueError('invalid matrix, labels or k for ANOVA selection')
    overall_mean = train_matrix.mean(axis=0)
    between = np.zeros(train_matrix.shape[1], dtype=float)
    within = np.zeros(train_matrix.shape[1], dtype=float)
    classes = np.unique(labels)
    for c in classes:
        group = train_matrix[labels == c]
        if len(group) == 0:
            continue
        diff = group.mean(axis=0) - overall_mean
        between += len(group) * (diff ** 2)
        within += ((group - group.mean(axis=0)) ** 2).sum(axis=0)
    f_score = np.where(between > 1e-12, between / (within + 1e-12), 0.0)
    order = np.lexsort((np.arange(train_matrix.shape[1]), -f_score))
    return order[:k]


def score_features(train_x, train_labels, held_x, held_labels, alpha=1.0):
    preds = ridge_probe(train_x, train_labels, held_x, alpha=alpha)
    correct = int(sum(int(p) == int(y) for p, y in zip(preds, held_labels)))
    return dict(
        correct=correct,
        total=len(held_labels),
        accuracy=correct / len(held_labels),
        confusion={
            k: {
                q: int(sum(int(y) == i and int(p) == j for y, p in zip(held_labels, preds)))
                for j, q in enumerate(ARITHMETIC_KINDS)
            }
            for i, k in enumerate(ARITHMETIC_KINDS)
        },
    )


def run(source, output, decision_ms=12, blocks_per_split=20):
    if type(decision_ms) is not int or decision_ms not in (12, 36):
        raise ValueError('decision_ms must be 12 or 36')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / 'source_live_state.npz'
    snapshot.write_bytes(Path(source).read_bytes())

    session = LiveSession(output=output / 'bootstrap', resume=False)
    restore_live(session, snapshot)
    agent = copy.deepcopy(session.agent)
    agent.capture_spike_frames = False

    n_neurons = len(agent.ids)
    input_idx = np.sort(agent.input_indices.ravel())
    output_idx = np.sort(agent.output_indices.ravel())
    io_mask = np.zeros(n_neurons, dtype=bool)
    io_mask[input_idx] = True
    io_mask[output_idx] = True
    internal_idx = np.flatnonzero(~io_mask)
    assert len(input_idx) + len(output_idx) + len(internal_idx) == n_neurons

    protocol = dict(
        source=str(source),
        source_sha256=sha256_file(snapshot),
        seeds=[1701, 1702, 1703],
        blocks_per_split=blocks_per_split,
        encoding='relative_v2',
        warmup_ms=36,
        decision_ms=decision_ms,
        prefixes=['INPUT', 'CONST_1'],
        neuron_counts=dict(total=int(n_neurons), input=int(len(input_idx)), output=int(len(output_idx)), internal=int(len(internal_idx))),
        tap_sizes=[8, 32, 64, 128],
        diagnostic_only=True,
        classifier='Train-standardized ridge, alpha=1.0; all selection and scaling fitted on train split only',
        note='Disjoint internal neurons exclude all 464 input and 128 output neurons (no sensory bypass). Variance selection is label-free; ANOVA F selection is a supervised diagnostic upper bound only.',
        automatic_promotion=False,
    )
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    (output / 'source_hashes.json').write_text(
        json.dumps(
            {p: sha256_file(p) for p in (__file__, 'experiments/output_signal_study.py', 'flycore/population.py', 'worlds/example_world.py')},
            indent=2,
        ),
        encoding='utf-8',
    )

    weights = agent.readout.weights.copy()
    matrix = agent.base_matrix.data.copy()
    updates = agent.readout.updates

    per_seed = []
    for seed in protocol['seeds']:
        rng = np.random.default_rng(seed)
        data = {
            split: {
                pos: dict(labels=[], smooth_8=[], output_128=[], input_464=[], internal_spikes=[], internal_voltage=[])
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
                            checked_simulate(agent, 36)
                        checked_simulate(agent, decision_ms)
                        rates = agent.last_spike_counts / float(decision_ms)
                        scaled = agent.neural_activity * agent.feature_scale
                        smooth_8 = scaled / (1.0 + scaled)
                        bucket = data[split][pos]
                        bucket['labels'].append(ARITHMETIC_KINDS.index(kind))
                        bucket['smooth_8'].append(smooth_8.copy())
                        bucket['output_128'].append(rates[output_idx].copy())
                        bucket['input_464'].append(rates[input_idx].copy())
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
            tr_out = np.asarray(tr['output_128'], dtype=float)
            he_out = np.asarray(he['output_128'], dtype=float)
            tr_in = np.asarray(tr['input_464'], dtype=float)
            he_in = np.asarray(he['input_464'], dtype=float)

            activity_stats[str(pos)] = dict(
                active_input_neurons=int((tr_in.max(axis=0) > 0).sum()),
                active_output_neurons=int((tr_out.max(axis=0) > 0).sum()),
                active_internal_neurons=int((tr_int_s.max(axis=0) > 0).sum()),
                varying_internal_spike_neurons=int((tr_int_s.std(axis=0) > 1e-8).sum()),
                varying_internal_voltage_neurons=int((tr_int_v.std(axis=0) > 1e-6).sum()),
            )

            pos_scores = dict(
                zero=score_features(np.zeros((len(y_tr), 8)), y_tr, np.zeros((len(y_he), 8)), y_he),
                smooth_8=score_features(tr['smooth_8'], y_tr, he['smooth_8'], y_he),
                output_128=score_features(tr_out, y_tr, he_out, y_he),
                input_464=score_features(tr_in, y_tr, he_in, y_he),
            )
            for k in protocol['tap_sizes']:
                idx_var = select_top_variance(tr_int_s, k)
                pos_scores[f'internal_spike_var_{k}'] = score_features(tr_int_s[:, idx_var], y_tr, he_int_s[:, idx_var], y_he)
                idx_f = select_top_anova_f(tr_int_s, y_tr, k)
                pos_scores[f'internal_spike_f_{k}'] = score_features(tr_int_s[:, idx_f], y_tr, he_int_s[:, idx_f], y_he)
                idx_v_var = select_top_variance(tr_int_v, k)
                pos_scores[f'internal_voltage_var_{k}'] = score_features(tr_int_v[:, idx_v_var], y_tr, he_int_v[:, idx_v_var], y_he)
                idx_v_f = select_top_anova_f(tr_int_v, y_tr, k)
                pos_scores[f'internal_voltage_f_{k}'] = score_features(tr_int_v[:, idx_v_f], y_tr, he_int_v[:, idx_v_f], y_he)
            seed_positions[str(pos)] = pos_scores

        seed_record = dict(seed=seed, activity_stats=activity_stats, positions=seed_positions)
        per_seed.append(seed_record)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    pos0={k: round(v['accuracy'], 4) for k, v in seed_positions['0'].items()},
                    active_pos0=activity_stats['0'],
                )
            ),
            flush=True,
        )

    np.testing.assert_array_equal(weights, agent.readout.weights)
    np.testing.assert_array_equal(matrix, agent.base_matrix.data)
    assert updates == agent.readout.updates and sha256_file(source) == protocol['source_sha256']

    # Aggregate accuracies across seeds
    keys = list(per_seed[0]['positions']['0'].keys())
    aggregate = {}
    for pos in ('0', '1', '2'):
        aggregate[pos] = {}
        for key in keys:
            correct = sum(r['positions'][pos][key]['correct'] for r in per_seed)
            total = sum(r['positions'][pos][key]['total'] for r in per_seed)
            aggregate[pos][key] = dict(correct=correct, total=total, accuracy=correct / total)

    report = dict(
        status='completed',
        protocol=protocol,
        aggregate=aggregate,
        runs=per_seed,
        weights_unchanged=True,
        matrix_unchanged=True,
        updates_unchanged=True,
        source_unchanged=True,
    )
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

    analysis = Path('data/analysis')
    (analysis / 'connectome_signal_probe_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

    lines = [
        '# 10.000 nöronluk MaleCNS alt ağında görev sinyali taraması',
        '',
        'Salt-okunur tanısal tarama: ağırlık/connectome güncellenmedi. 3 seed (`1701, 1702, 1703`), her seedde 20 eğitim + 20 ayrık heldout blok (`240` heldout örnek/konum), `relative_v2`, 36 ms yerleşme + 12 ms karar penceresi. Bütün nöron seçimi ve ölçekleme yalnız eğitim ayrımında yapıldı.',
        '',
        '## Aktif nöron sayıları (konum 0, seed 1701)',
        '',
        f"- Girdi nöronları (464): **{per_seed[0]['activity_stats']['0']['active_input_neurons']}** ateşledi",
        f"- Çıktı nöronları (128): **{per_seed[0]['activity_stats']['0']['active_output_neurons']}** ateşledi",
        f"- İç ara nöronlar (9.408, girdi/çıktı hariç): **{per_seed[0]['activity_stats']['0']['active_internal_neurons']}** ateşledi, **{per_seed[0]['activity_stats']['0']['varying_internal_spike_neurons']}** değişen spike oranlı, **{per_seed[0]['activity_stats']['0']['varying_internal_voltage_neurons']}** değişen membran voltajlı",
        '',
        '## Heldout görev ayrımı doğruluğu (3 seed toplamı, /240)',
        '',
        '| Temsil | Konum 0 | Konum 1 | Konum 2 |',
        '|---|---:|---:|---:|',
    ]
    for key in keys:
        c0, t0, a0 = aggregate['0'][key]['correct'], aggregate['0'][key]['total'], aggregate['0'][key]['accuracy']
        c1, t1, a1 = aggregate['1'][key]['correct'], aggregate['1'][key]['total'], aggregate['1'][key]['accuracy']
        c2, t2, a2 = aggregate['2'][key]['correct'], aggregate['2'][key]['total'], aggregate['2'][key]['accuracy']
        lines.append(f'| `{key}` | {c0}/{t0} ({a0:.1%}) | {c1}/{t1} ({a1:.1%}) | {c2}/{t2} ({a2:.1%}) |')

    lines += [
        '',
        '## Yorumlama ve denetim',
        '',
        '- `internal_*` özellikleri 464 girdi ve 128 çıktı nöronunun tamamını dışlar; duyusal kestirme yoktur.',
        '- `*_var_*` seçimi tamamen **etiketsizdir** (yalnız eğitim ayrımındaki varyansa göre seçilir). `*_f_*` seçimi yalnız eğitim etiketli tanısal üst sınırdır, aktör eğitiminde kullanılmaz.',
        '- `input_464` girdi kodlamasının üst sınır kontrolüdür; `zero` şans düzeyi (%25) kontrolüdür.',
        '- Bu tanısal doğruluk kod üretim başarısı değildir; aktör eğitilmedi ve ana canlı model (200 bölüm / 200 güncelleme) değiştirilmedi.',
        '',
        'Ham kayıt: `data/runs/connectome-signal-probe/report.json`; özet: `data/analysis/connectome_signal_probe_summary.json`.',
    ]
    (analysis / 'connectome_signal_probe_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--decision-ms', type=int, choices=(12, 36), default=12)
    args = parser.parse_args()
    run(args.source or latest_path('data/runs/live-python'), args.output, args.decision_ms)
