"""Audit raw vs per-neuron z-standardized 128-output-voltage centered-replay study."""

import inspect
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.readout import RewardReadout
from flycore.reward_diagnostics import record_trace
from flycore.self_imitation import reinforce_success
from worlds.evaluator import Evaluation
from worlds.python_worker import ACTIONS, execute
from worlds.python_world import ARITHMETIC_KINDS, MIXED_SPLITS, target_for
from .summarize_window_learning import new_rate
from .voltage_replay_study import make_voltage_readout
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
    root = Path('data/runs/zvoltage-replay-study')
    report = json.loads((root / 'report.json').read_text(encoding='utf-8'))
    protocol = report['protocol']
    assert report['status'] == 'completed' and not protocol['automatic_promotion']
    assert sha256_file(root / 'source_live_state.npz') == protocol['source_sha256']
    for name, value in json.loads((root / 'source_hashes.json').read_text(encoding='utf-8')).items():
        assert sha256_file(name) == value

    spike_center = np.asarray(protocol['spike_center'], dtype=float)
    raw_norm_center = np.asarray(protocol['raw_norm_center'], dtype=float)
    z_center = np.asarray(protocol['z_center'], dtype=float)
    assert spike_center.shape == (8,) and raw_norm_center.shape == (128,) and z_center.shape == (128,)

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

    variants = protocol['variants']
    eval_settings = protocol['eval_settings']
    eval_modes = protocol['eval_modes']
    replay_cfg = protocol['replay']

    training_totals = {v: {k: dict(attempts=0, successes=0) for k in ARITHMETIC_KINDS} for v in variants}
    replay_totals = {v: 0 for v in variants}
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

        center = z_center if variant == 'z_voltage_replay' else raw_norm_center
        policy = make_voltage_readout(source_policy, spike_center, center)
        expected_bias = policy.weights[:, -1].copy()
        initial_neural = policy.weights[:, :-1].copy()

        with np.load(folder / 'endpoint.npz', allow_pickle=False) as archive:
            endpoint_weights = archive['readout'].copy()
            endpoint = json.loads(str(archive['metadata']))
            assert endpoint_weights.shape == (8, 129) and np.isfinite(endpoint_weights).all()
            np.testing.assert_array_equal(archive['matrix_data'], matrix)
            assert endpoint['episodes'] == source['agent']['episodes_completed'] + protocol['training_per_seed']
            assert endpoint['include_bias'] is True

        np.testing.assert_array_equal(endpoint_weights[:, -1], expected_bias)
        bias_drift_l2 = float(np.linalg.norm(endpoint_weights[:, -1] - expected_bias))
        neural_drift_l2 = float(np.linalg.norm(endpoint_weights[:, :-1] - initial_neural))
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

        bank = {}
        run_replays = 0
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
            if row['success']:
                bank[task] = dict(episode=row['episode'], trace=row['trace'])
            expected_replays = []
            if row['episode'] % replay_cfg['every_episodes'] == 0:
                for _ in range(replay_cfg['passes']):
                    for kind in ARITHMETIC_KINDS:
                        if kind in bank:
                            step_metrics = reinforce_success(
                                policy,
                                bank[kind]['trace'],
                                learning_rate=replay_cfg['learning_rate'],
                                max_step_norm=replay_cfg['max_step_norm'],
                            )
                            expected_replays.append(
                                dict(task=kind, source_episode=bank[kind]['episode'], metrics=step_metrics)
                            )
                            run_replays += 1
            assert len(row['replays']) == len(expected_replays)
            for actual_rep, exp_rep in zip(row['replays'], expected_replays):
                assert actual_rep['task'] == exp_rep['task'] and actual_rep['source_episode'] == exp_rep['source_episode']
                for key, value in exp_rep['metrics'].items():
                    np.testing.assert_allclose(actual_rep['metrics'][key], value, rtol=0, atol=1e-10)
            np.testing.assert_array_equal(policy.weights[:, -1], expected_bias)
            item = training_totals[variant][task]
            item['attempts'] += 1
            item['successes'] += int(row['success'])

        assert run_replays == run['replay_steps']
        replay_totals[variant] += run_replays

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
        assert sequences[(seed, 'raw_voltage_replay', 'training')] == sequences[(seed, 'z_voltage_replay', 'training')]
        for setting in eval_settings:
            assert initial_programs[(seed, 'raw_voltage_replay', setting)] == initial_programs[(seed, 'z_voltage_replay', setting)]
            reference = sequences[(seed, 'raw_voltage_replay', f'after-{setting}-live')]
            for variant in variants:
                assert sequences[(seed, variant, f'before-{setting}')] == reference[:16]
                for mode in eval_modes:
                    assert sequences[(seed, variant, f'after-{setting}-{mode}')] == reference
        assert sequences[(seed, 'raw_voltage_replay', 'after-explore-live')] == sequences[(seed, 'raw_voltage_replay', 'after-greedy-live')]

    assert train_count == 1152 and eval_count == 1344

    gates = {}
    for setting in eval_settings:
        cand = after_totals['z_voltage_replay'][setting]
        ctrl = after_totals['raw_voltage_replay'][setting]
        components = dict(
            new_task_threshold=all(
                cand['live'][k]['successes'] / cand['live'][k]['attempts'] >= 0.25 for k in ARITHMETIC_KINDS[1:]
            ),
            beats_raw=new_rate(cand['live']) > new_rate(ctrl['live']),
            learning_gain=new_rate(cand['live']) > new_rate(before_totals['z_voltage_replay'][setting]),
            interventions_below_live=all(new_rate(cand['live']) > new_rate(cand[m]) for m in ('zero', 'wrong')),
            identity_retained=cand['live']['identity']['successes'] >= ctrl['live']['identity']['successes'],
            constants_not_increased=behavior['z_voltage_replay'][setting]['live']['constant_outputs']
            <= behavior['raw_voltage_replay'][setting]['live']['constant_outputs'],
            no_timeouts=not any(timeouts.values()),
        )
        gates[setting] = dict(components=components, passed=all(components.values()))

    z_std = np.asarray(protocol['z_std'], dtype=float)
    raw_std = np.asarray(protocol['raw_norm_std'], dtype=float)
    result = dict(
        status='audited',
        calibration_steps=protocol['calibration_steps'],
        feature_scale_comparison=dict(
            raw_l2_std=float(np.linalg.norm(raw_std)),
            z_l2_std=float(np.linalg.norm(z_std)),
            active_neurons=int((z_std > 1e-6).sum()),
        ),
        before_totals=before_totals,
        training_totals=training_totals,
        replay_totals=replay_totals,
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
    (output / 'zvoltage_replay_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')

    lines = [
        '# Nöron başına z-skor standartlaştırılmış 128 çıktı voltajı readout karşılaştırması',
        '',
        f"Üç seed (`7, 11, 23`), kararlı `1x` MaleCNS connectome, 192 eğitim/seed (toplam 1152 eğitim ve 1344 explore/greedy değerlendirme). İki koşulda da başlangıç politikası birebir aynı (`b'` sabit bias, sıfır başlangıçlı 128 voltaj ağırlığı) ve dengeli kendi-keşif öz-pekiştirme uygulanır. Özellik L2 standart sapması: `raw_voltage`={result['feature_scale_comparison']['raw_l2_std']:.3f} → `z_voltage`={result['feature_scale_comparison']['z_l2_std']:.3f} ({result['feature_scale_comparison']['active_neurons']} aktif nöron).",
        '',
        '## Eğitim öncesi ve eğitim içi',
        '',
        '| Yöntem / aşama | identity | artırma | azaltma | iki kat | ek replay adımı |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for variant in variants:
        for setting in eval_settings:
            cells = ' | '.join(
                f"{before_totals[variant][setting][k]['successes']}/{before_totals[variant][setting][k]['attempts']}"
                for k in ARITHMETIC_KINDS
            )
            lines.append(f'| {variant} / before-{setting} | {cells} | 0 |')
        cells = ' | '.join(
            f"{training_totals[variant][k]['successes']}/{training_totals[variant][k]['attempts']}"
            for k in ARITHMETIC_KINDS
        )
        lines.append(f'| {variant} / training | {cells} | {replay_totals[variant]} |')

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
            f"raw_voltage_replay={new_rate(after_totals['raw_voltage_replay'][setting]['live']):.1%}, "
            f"z_voltage_replay={new_rate(after_totals['z_voltage_replay'][setting]['live']):.1%}, "
            f"`{item['components']}`."
        )

    lines += [
        '',
        '## Ağırlık değişimi ve denetim',
        '',
        f"- Endpoint ağırlık farkları (L2): `{weight_drifts}`.",
        f"- Timeout: `{timeouts}`.",
        '- İki koşulda da başlangıç `before` programları birebir aynı ve bias sütunu eğitim ile öz-pekiştirme boyunca bit-düzeyinde sabit kaldı (`bias_drift_l2 = 0.0`).',
        '- Kod/kaynak SHA-256 hashleri, 1152 eğitim güncellemesi ile bütün öz-pekiştirme adımlarının yeniden hesabı, değişmeyen connectome ve gizli worker sonuçları doğrulandı.',
        '- Görev adları yalnız replay bankasını dengelemek için kullanıldı; actor gözlemine veya readout girdisine verilmedi. Otomatik canlı model aktarımı yapılmadı.',
        '',
        'Ham kayıtlar `data/runs/zvoltage-replay-study/`; özet `data/analysis/zvoltage_replay_summary.json`.',
    ]
    (output / 'zvoltage_replay_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
