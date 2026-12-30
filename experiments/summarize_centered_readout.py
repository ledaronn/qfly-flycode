"""Audit uncentered vs mean-centered frozen-bias readout learning study."""

import copy
import inspect
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.readout import RewardReadout
from flycore.reward_diagnostics import record_trace
from worlds.evaluator import Evaluation
from worlds.python_worker import ACTIONS, execute
from worlds.python_world import ARITHMETIC_KINDS, MIXED_SPLITS, target_for
from .summarize_window_learning import new_rate
from .window_learning_study import summary


def assess(results, task, inputs):
    valid = all(r['status'] in ('ok', 'no_output') for r in results)
    executable = all(r['status'] == 'ok' for r in results)
    passed = sum(r['status'] == 'ok' and r['output'] == target_for(task, x) for r, x in zip(results, inputs))
    fraction = passed / len(inputs)
    success = passed == len(inputs)
    status = next((r['status'] for r in results if r['status'] != 'ok'), 'ok')
    reward = 1.0 if success else -1.0 if status == 'timeout' else -0.75 if not valid else -0.1 - 0.4 * (1 - fraction)
    return Evaluation(
        valid,
        executable,
        passed,
        len(inputs),
        fraction,
        0.0,
        success,
        reward,
        status,
        sum(r['steps'] for r in results),
        tuple(results),
    )


def main():
    root = Path('data/runs/centered-readout-study')
    report = json.loads((root / 'report.json').read_text(encoding='utf-8'))
    protocol = report['protocol']
    assert report['status'] == 'completed' and not protocol['automatic_promotion']
    assert sha256_file(root / 'source_live_state.npz') == protocol['source_sha256']
    for name, value in json.loads((root / 'source_hashes.json').read_text(encoding='utf-8')).items():
        assert sha256_file(name) == value

    center = np.asarray(protocol['activity_center'], dtype=float)
    assert center.shape == (8,) and np.isfinite(center).all() and np.all(center >= 0) and np.all(center <= 1)

    with np.load(root / 'source_live_state.npz', allow_pickle=False) as archive:
        matrix = archive['matrix_data'].copy()
        source = json.loads(str(archive['metadata']))
        source_weights = archive['readout_weights'].copy()

    settings = {k: v for k, v in source['readout'].items() if k in inspect.signature(RewardReadout).parameters}
    source_policy = RewardReadout(8, 8, **settings)
    source_policy.weights[:] = source_weights
    source_policy.baseline = source['readout']['baseline']
    source_policy.updates = source['readout']['updates']
    source_policy.temperature = 2
    source_policy.entropy_bonus = 0.05
    source_policy.warmup_updates = 0
    source_policy.freeze_bias = True

    variants = protocol['variants']
    eval_settings = protocol['eval_settings']
    eval_modes = protocol['eval_modes']

    training_totals = {v: {k: dict(attempts=0, successes=0) for k in ARITHMETIC_KINDS} for v in variants}
    before_totals = {
        v: {s: {k: dict(attempts=0, successes=0) for k in ARITHMETIC_KINDS} for s in eval_settings}
        for v in variants
    }
    after_totals = {
        v: {
            s: {m: {k: dict(attempts=0, successes=0) for k in ARITHMETIC_KINDS} for m in eval_modes}
            for s in eval_settings
        }
        for v in variants
    }
    behavior = {
        v: {
            s: {m: dict(attempts=0, executable=0, constant_outputs=0, identity_on_new_tasks=0) for m in eval_modes}
            for s in eval_settings
        }
        for v in variants
    }
    sequences = {}
    initial_programs = {}
    timeouts = {v: 0 for v in variants}
    reconstruction = []
    weight_drifts = []
    train_count = eval_count = 0

    assert len(report['runs']) == len({(r['seed'], r['variant']) for r in report['runs']}) == 6

    for run in report['runs']:
        seed, variant = run['seed'], run['variant']
        folder = root / f'seed-{seed}' / variant
        assert run['initial_updates'] == source_policy.updates
        assert run['updates'] == source_policy.updates + protocol['training_per_seed']

        policy = copy.deepcopy(source_policy)
        if variant == 'centered':
            policy.center_around(center)
        expected_bias = policy.weights[:, -1].copy()

        with np.load(folder / 'endpoint.npz', allow_pickle=False) as archive:
            endpoint_weights = archive['readout'].copy()
            endpoint = json.loads(str(archive['metadata']))
            assert endpoint_weights.shape == (8, 9) and np.isfinite(endpoint_weights).all()
            np.testing.assert_array_equal(archive['matrix_data'], matrix)
            assert endpoint['episodes'] == source['agent']['episodes_completed'] + protocol['training_per_seed']
            assert endpoint['include_bias'] is True

        np.testing.assert_array_equal(endpoint_weights[:, -1], expected_bias)
        bias_drift_l2 = float(np.linalg.norm(endpoint_weights[:, -1] - expected_bias))
        neural_drift_l2 = float(np.linalg.norm(endpoint_weights[:, :-1] - source_weights[:, :-1]))
        assert bias_drift_l2 == 0.0 and neural_drift_l2 > 0.0
        weight_drifts.append(
            dict(seed=seed, variant=variant, bias_drift_l2=bias_drift_l2, neural_drift_l2=neural_drift_l2)
        )

        for setting in eval_settings:
            rows = json.loads((folder / f'before-{setting}.json').read_text(encoding='utf-8'))
            assert len(rows) == 16 and summary(rows) == run['before'][setting]
            assert all(sum(r['task'] == k for r in rows) == 4 for k in ARITHMETIC_KINDS)
            sequences[(seed, variant, f'before-{setting}')] = [(r['task'], r['examples']) for r in rows]
            initial_programs[(seed, variant, setting)] = [r['program'] for r in rows]
            eval_count += len(rows)
            for row in rows:
                task = row['task']
                assert all(y == target_for(task, x) for x, y in row['examples'])
                assert len(row['program']) in (3, 5) and row['simulation_steps'] == 36 + 12 * len(row['program'])
                assert row['metrics'] == {}
                timeouts[variant] += int(row['status'] == 'timeout' or row['hidden_status'] == 'timeout')
                inputs = list(MIXED_SPLITS['heldout'][2])
                results = execute(row['program'], inputs, 16)
                measured = assess(results, task, inputs)
                if row['hidden_status'] != 'timeout':
                    assert measured.success == row['hidden_success']
                item = before_totals[variant][setting][task]
                item['attempts'] += 1
                item['successes'] += int(row['hidden_success'])

        train_rows = [json.loads(line) for line in (folder / 'training.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(train_rows) == protocol['training_per_seed'] and summary(train_rows) == run['training']
        assert all(sum(r['task'] == k for r in train_rows) == protocol['training_per_seed'] // 4 for k in ARITHMETIC_KINDS)
        sequences[(seed, variant, 'training')] = [(r['task'], r['examples']) for r in train_rows]
        train_count += len(train_rows)
        for row in train_rows:
            task = row['task']
            assert all(y == target_for(task, x) for x, y in row['examples'])
            assert len(row['program']) in (3, 5) and row['simulation_steps'] == 36 + 12 * len(row['program'])
            timeouts[variant] += int(row['status'] == 'timeout' or row['hidden_status'] == 'timeout')
            inputs = list(MIXED_SPLITS['train'][1])
            results = row['results']
            if row['status'] != 'timeout':
                assert results == execute(row['program'], inputs, 16)
            base = assess(results, task, inputs)
            assert base.success == row['success'] and base.status == row['status']
            np.testing.assert_allclose(base.reward, row['reward'], rtol=0, atol=1e-12)
            assert row['hidden_success'] is None and row['hidden_status'] is None
            np.testing.assert_allclose(row['baseline_before'], policy.baseline, rtol=0, atol=1e-12)
            assert len(row['trace']) == len(row['program'])
            for state, token in zip(row['trace'], row['program']):
                assert ACTIONS[state['action']] == token
            policy = record_trace(policy, row['trace'])
            metrics = policy.update(row['reward'])
            for key, value in metrics.items():
                np.testing.assert_allclose(row['metrics'][key], value, rtol=0, atol=1e-10)
            np.testing.assert_array_equal(policy.weights[:, -1], expected_bias)
            item = training_totals[variant][task]
            item['attempts'] += 1
            item['successes'] += int(row['success'])

        difference = float(np.max(np.abs(policy.weights - endpoint_weights)))
        np.testing.assert_allclose(policy.weights, endpoint_weights, rtol=0, atol=1e-10)
        np.testing.assert_allclose(policy.baseline, endpoint['baseline'], rtol=0, atol=1e-12)
        assert policy.updates == endpoint['updates'] == run['updates']
        reconstruction.append(dict(seed=seed, variant=variant, endpoint_max_difference=difference))

        for setting in eval_settings:
            for mode in eval_modes:
                rows = json.loads((folder / f'after-{setting}-{mode}.json').read_text(encoding='utf-8'))
                assert len(rows) == 32 and summary(rows) == run['after'][setting][mode]
                assert all(sum(r['task'] == k for r in rows) == 8 for k in ARITHMETIC_KINDS)
                sequences[(seed, variant, f'after-{setting}-{mode}')] = [(r['task'], r['examples']) for r in rows]
                eval_count += len(rows)
                for row in rows:
                    task = row['task']
                    assert all(y == target_for(task, x) for x, y in row['examples'])
                    assert len(row['program']) in (3, 5) and row['simulation_steps'] == 36 + 12 * len(row['program'])
                    assert row['metrics'] == {}
                    timeouts[variant] += int(row['status'] == 'timeout' or row['hidden_status'] == 'timeout')
                    inputs = list(MIXED_SPLITS['heldout'][2])
                    results = execute(row['program'], inputs, 16)
                    measured = assess(results, task, inputs)
                    if row['hidden_status'] != 'timeout':
                        assert measured.success == row['hidden_success']
                    item = after_totals[variant][setting][mode][task]
                    item['attempts'] += 1
                    item['successes'] += int(row['hidden_success'])
                    b = behavior[variant][setting][mode]
                    b['attempts'] += 1
                    if measured.executable:
                        outputs = [r['output'] for r in results]
                        b['executable'] += 1
                        b['constant_outputs'] += int(len(set(outputs)) == 1)
                        b['identity_on_new_tasks'] += int(task != 'identity' and outputs == inputs)

    for seed in protocol['seeds']:
        assert sequences[(seed, 'uncentered', 'training')] == sequences[(seed, 'centered', 'training')]
        for setting in eval_settings:
            assert initial_programs[(seed, 'uncentered', setting)] == initial_programs[(seed, 'centered', setting)]
            reference = sequences[(seed, 'uncentered', f'after-{setting}-live')]
            for variant in variants:
                assert sequences[(seed, variant, f'before-{setting}')] == reference[:16]
                for mode in eval_modes:
                    assert sequences[(seed, variant, f'after-{setting}-{mode}')] == reference
        assert sequences[(seed, 'uncentered', 'after-explore-live')] == sequences[(seed, 'uncentered', 'after-greedy-live')]

    assert train_count == 768 and eval_count == 1344

    gates = {}
    for setting in eval_settings:
        cand = after_totals['centered'][setting]
        ctrl = after_totals['uncentered'][setting]
        components = dict(
            new_task_threshold=all(
                cand['live'][k]['successes'] / cand['live'][k]['attempts'] >= 0.25 for k in ARITHMETIC_KINDS[1:]
            ),
            beats_uncentered=new_rate(cand['live']) > new_rate(ctrl['live']),
            learning_gain=new_rate(cand['live']) > new_rate(before_totals['centered'][setting]),
            interventions_below_live=all(new_rate(cand['live']) > new_rate(cand[m]) for m in ('zero', 'wrong')),
            identity_retained=cand['live']['identity']['successes'] >= ctrl['live']['identity']['successes'],
            constants_not_increased=behavior['centered'][setting]['live']['constant_outputs']
            <= behavior['uncentered'][setting]['live']['constant_outputs'],
            no_timeouts=not any(timeouts.values()),
        )
        gates[setting] = dict(components=components, passed=all(components.values()))

    result = dict(
        status='audited',
        activity_center=protocol['activity_center'],
        activity_std=protocol['activity_std'],
        calibration_steps=protocol['calibration_steps'],
        before_totals=before_totals,
        training_totals=training_totals,
        after_totals=after_totals,
        behavior=behavior,
        timeouts=timeouts,
        gates=gates,
        reconstruction=reconstruction,
        weight_drifts=weight_drifts,
        training_episodes=train_count,
        evaluation_episodes=eval_count,
        automatic_promotion=False,
    )
    output = Path('data/analysis')
    (output / 'centered_readout_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')

    lines = [
        '# Merkezlenmiş (sıfır-ortalamalı) nöral readout eğitimi karşılaştırması',
        '',
        f"Üç seed, aynı 200 güncellemeli başlangıç politikası (`include_bias=True`, `freeze_bias=True`), 128 eğitim/seed; toplam 768 eğitim ve 1344 değerlendirme (explore T=2 ve greedy argmax; live/zero/wrong kontrolleri). Merkez vektörü $\\mu$ yalnız eğitim ayrımında 32 etiketsiz ön bölümde ({protocol['calibration_steps']} karar adımı) ölçüldü ve $W_\\text{{init}}\\mu$ sabit bias'a katlanarak başlangıç politikası birebir korundu.",
        '',
        '## Eğitim öncesi ve eğitim içi',
        '',
        '| Yöntem / aşama | identity | artırma | azaltma | iki kat |',
        '|---|---:|---:|---:|---:|',
    ]
    for variant in variants:
        for setting in eval_settings:
            cells = ' | '.join(
                f"{before_totals[variant][setting][k]['successes']}/{before_totals[variant][setting][k]['attempts']}"
                for k in ARITHMETIC_KINDS
            )
            lines.append(f'| {variant} / before-{setting} | {cells} |')
        cells = ' | '.join(
            f"{training_totals[variant][k]['successes']}/{training_totals[variant][k]['attempts']}"
            for k in ARITHMETIC_KINDS
        )
        lines.append(f'| {variant} / training | {cells} |')

    lines += [
        '',
        '## Eğitim sonrası (heldout gizli testler)',
        '',
        '| Yöntem / seçim / kontrol | identity | artırma | azaltma | iki kat | sabit çıktı | yeni görevde identity |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for variant in variants:
        for setting in eval_settings:
            for mode in eval_modes:
                cells = ' | '.join(
                    f"{after_totals[variant][setting][mode][k]['successes']}/{after_totals[variant][setting][mode][k]['attempts']}"
                    for k in ARITHMETIC_KINDS
                )
                b = behavior[variant][setting][mode]
                lines.append(
                    f"| {variant} / {setting} / {mode} | {cells} | {b['constant_outputs']}/96 | {b['identity_on_new_tasks']}/72 |"
                )

    lines += ['', '## Geçiş eşikleri', '']
    for setting in eval_settings:
        item = gates[setting]
        lines.append(
            f"- {setting}: {'geçti' if item['passed'] else 'geçmedi'}, "
            f"uncentered={new_rate(after_totals['uncentered'][setting]['live']):.1%}, "
            f"centered={new_rate(after_totals['centered'][setting]['live']):.1%}, "
            f"`{item['components']}`."
        )

    lines += [
        '',
        '## Kalibrasyon, ağırlık değişimi ve denetim',
        '',
        f"- Kalibre merkez `mu`: `{[round(x, 4) for x in protocol['activity_center']]}`; std: `{[round(x, 4) for x in protocol['activity_std']]}`.",
        f"- Endpoint ağırlık farkları (L2): `{weight_drifts}`.",
        f"- Timeout: `{timeouts}`.",
        '- İki koşulda da başlangıç politikası ve başlangıç `before` programları birebir aynı, bias sütunu eğitim boyunca bit-düzeyinde sabit (`bias_drift_l2 = 0.0`).',
        '- `centered` koşulunda `zero` kontrolü merkezlenmiş nöral katkıyı sıfırlar (`a = mu`, yani `W @ 0 + b\'`), böylece öğrenilen sapmaların etkisi doğrudan ölçülür.',
        '- Kod/kaynak SHA-256 hashleri, eşlenmiş görev/örnek/kontroller, worker sonuçları, değişmeyen connectome ve 768 kendi-iz güncellemesinin yeniden hesabı doğrulandı. Otomatik aktarım yok; ana canlı model (200 bölüm / 200 güncelleme) korunur.',
        '',
        'Ham kayıtlar `data/runs/centered-readout-study/`; özet `data/analysis/centered_readout_summary.json`.',
    ]
    (output / 'centered_readout_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
