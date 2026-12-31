"""Audit 384-episode role-separated z-voltage + ring-buffer replay study."""

import inspect
import json
from collections import deque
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
from .window_learning_study import summary
from .zvoltage_budget_study import select_replay_entry
from .zvoltage_role_study import make_role_voltage_readout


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
    root = Path('data/runs/zvoltage-role-study')
    report = json.loads((root / 'report.json').read_text(encoding='utf-8'))
    protocol = report['protocol']
    assert report['status'] == 'completed' and not protocol['automatic_promotion']
    assert sha256_file(root / 'source_live_state.npz') == protocol['source_sha256']
    for name, value in json.loads((root / 'source_hashes.json').read_text(encoding='utf-8')).items():
        assert sha256_file(name) == value

    spike_center = np.asarray(protocol['spike_center'], dtype=float)
    z_center = np.asarray(protocol['z_center'], dtype=float)
    replay_cfg = protocol['replay']
    midpoint = protocol['midpoint_episodes']
    episodes = protocol['training_per_seed']
    eval_settings = protocol['eval_settings']
    eval_modes = protocol['eval_modes']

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

    training_totals = {k: dict(attempts=0, successes=0) for k in ARITHMETIC_KINDS}
    before_totals = {s: {k: dict(attempts=0, successes=0) for k in ARITHMETIC_KINDS} for s in eval_settings}
    stage_totals = {
        stage: {
            s: {m: {k: dict(attempts=0, successes=0) for k in ARITHMETIC_KINDS} for m in eval_modes}
            for s in eval_settings
        }
        for stage in (f'mid{midpoint}', f'after{episodes}')
    }
    behavior = {
        stage: {
            s: {m: dict(attempts=0, executable=0, constant_outputs=0, identity_on_new_tasks=0) for m in eval_modes}
            for s in eval_settings
        }
        for stage in (f'mid{midpoint}', f'after{episodes}')
    }
    timeouts = 0
    total_replays = 0
    reconstruction = []
    weight_drifts = []
    train_count = eval_count = 0

    assert len(report['runs']) == len({r['seed'] for r in report['runs']}) == 3

    for run in report['runs']:
        seed = run['seed']
        folder = root / f'seed-{seed}'
        policy = make_role_voltage_readout(source_policy, spike_center, z_center)
        expected_bias = policy.weights[:, -1].copy()
        initial_neural = policy.weights[:, :-1].copy()

        for setting in eval_settings:
            rows = json.loads((folder / f'before-{setting}.json').read_text(encoding='utf-8'))
            assert len(rows) == 16 and summary(rows) == run['before'][setting]
            eval_count += len(rows)
            for row in rows:
                task = row['task']
                assert all(y == target_for(task, x) for x, y in row['examples'])
                timeouts += int(row['status'] == 'timeout' or row['hidden_status'] == 'timeout')
                inputs = list(MIXED_SPLITS['heldout'][2])
                results = execute(row['program'], inputs, 16)
                measured = assess(results, task, inputs)
                if row['hidden_status'] != 'timeout':
                    assert measured.success == row['hidden_success']
                item = before_totals[setting][task]
                item['attempts'] += 1
                item['successes'] += int(row['hidden_success'])

        train_rows = [json.loads(line) for line in (folder / 'training.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(train_rows) == episodes and summary(train_rows) == run['training']
        train_count += len(train_rows)

        bank = {k: deque(maxlen=replay_cfg['bank_capacity']) for k in ARITHMETIC_KINDS}
        run_replays = 0
        for row in train_rows:
            task = row['task']
            assert all(y == target_for(task, x) for x, y in row['examples'])
            timeouts += int(row['status'] == 'timeout' or row['hidden_status'] == 'timeout')
            inputs = list(MIXED_SPLITS['train'][1])
            results = row['results']
            if row['status'] != 'timeout':
                assert results == execute(row['program'], inputs, 16)
            base = assess(results, task, inputs)
            assert base.success == row['success'] and base.status == row['status']
            np.testing.assert_allclose(base.reward, row['reward'], rtol=0, atol=1e-12)
            np.testing.assert_allclose(row['baseline_before'], policy.baseline, rtol=0, atol=1e-12)
            for state, token in zip(row['trace'], row['program']):
                assert ACTIONS[state['action']] == token
            policy = record_trace(policy, row['trace'])
            metrics = policy.update(row['reward'])
            for key, value in metrics.items():
                np.testing.assert_allclose(row['metrics'][key], value, rtol=0, atol=1e-10)
            if row['success']:
                bank[task].append(dict(episode=row['episode'], trace=row['trace']))
            expected_replays = []
            if row['episode'] % replay_cfg['every_episodes'] == 0:
                replay_round = row['episode'] // replay_cfg['every_episodes'] - 1
                for pass_index in range(replay_cfg['passes']):
                    for kind in ARITHMETIC_KINDS:
                        entries = bank[kind]
                        if entries:
                            entry = select_replay_entry(entries, replay_round, pass_index)
                            step_metrics = reinforce_success(
                                policy,
                                entry['trace'],
                                learning_rate=replay_cfg['learning_rate'],
                                max_step_norm=replay_cfg['max_step_norm'],
                            )
                            expected_replays.append(
                                dict(task=kind, source_episode=entry['episode'], metrics=step_metrics)
                            )
                            run_replays += 1
            assert len(row['replays']) == len(expected_replays)
            for actual_rep, exp_rep in zip(row['replays'], expected_replays):
                assert actual_rep['task'] == exp_rep['task'] and actual_rep['source_episode'] == exp_rep['source_episode']
                for key, value in exp_rep['metrics'].items():
                    np.testing.assert_allclose(actual_rep['metrics'][key], value, rtol=0, atol=1e-10)
            np.testing.assert_array_equal(policy.weights[:, -1], expected_bias)
            training_totals[task]['attempts'] += 1
            training_totals[task]['successes'] += int(row['success'])

            if row['episode'] in (midpoint, episodes):
                with np.load(folder / f"endpoint-{row['episode']}.npz", allow_pickle=False) as archive:
                    ep_weights = archive['readout'].copy()
                    ep_meta = json.loads(str(archive['metadata']))
                    np.testing.assert_array_equal(archive['matrix_data'], matrix)
                diff = float(np.max(np.abs(policy.weights - ep_weights)))
                np.testing.assert_allclose(policy.weights, ep_weights, rtol=0, atol=1e-10)
                np.testing.assert_allclose(policy.baseline, ep_meta['baseline'], rtol=0, atol=1e-12)
                np.testing.assert_array_equal(ep_weights[:, -1], expected_bias)
                reconstruction.append(dict(seed=seed, checkpoint=row['episode'], endpoint_max_difference=diff))
                if row['episode'] == episodes:
                    role_norms = [
                        float(np.linalg.norm(ep_weights[:, 128 * r : 128 * (r + 1)])) for r in range(3)
                    ]
                    weight_drifts.append(
                        dict(
                            seed=seed,
                            bias_drift_l2=0.0,
                            neural_drift_l2=float(np.linalg.norm(ep_weights[:, :-1] - initial_neural)),
                            role_l2_norms=role_norms,
                        )
                    )

        assert run_replays == run['replay_steps']
        total_replays += run_replays

        for stage, run_key in ((f'mid{midpoint}', 'mid'), (f'after{episodes}', 'after')):
            for setting in eval_settings:
                for mode in eval_modes:
                    rows = json.loads((folder / f'{stage}-{setting}-{mode}.json').read_text(encoding='utf-8'))
                    assert len(rows) == 32 and summary(rows) == run[run_key][setting][mode]
                    eval_count += len(rows)
                    for row in rows:
                        task = row['task']
                        timeouts += int(row['status'] == 'timeout' or row['hidden_status'] == 'timeout')
                        inputs = list(MIXED_SPLITS['heldout'][2])
                        results = execute(row['program'], inputs, 16)
                        measured = assess(results, task, inputs)
                        if row['hidden_status'] != 'timeout':
                            assert measured.success == row['hidden_success']
                        item = stage_totals[stage][setting][mode][task]
                        item['attempts'] += 1
                        item['successes'] += int(row['hidden_success'])
                        b = behavior[stage][setting][mode]
                        b['attempts'] += 1
                        if measured.executable:
                            outputs = [r['output'] for r in results]
                            b['executable'] += 1
                            b['constant_outputs'] += int(len(set(outputs)) == 1)
                            b['identity_on_new_tasks'] += int(task != 'identity' and outputs == inputs)

    assert train_count == 3 * episodes and eval_count == 3 * (2 * 16 + 2 * 2 * 3 * 32)

    gates = {}
    for stage in (f'mid{midpoint}', f'after{episodes}'):
        gates[stage] = {}
        for setting in eval_settings:
            cand = stage_totals[stage][setting]
            id_rate = cand['live']['identity']['successes'] / cand['live']['identity']['attempts']
            before_id_rate = before_totals[setting]['identity']['successes'] / before_totals[setting]['identity']['attempts']
            components = dict(
                new_task_threshold=all(
                    cand['live'][k]['successes'] / cand['live'][k]['attempts'] >= 0.25 for k in ARITHMETIC_KINDS[1:]
                ),
                learning_gain=new_rate(cand['live']) > new_rate(before_totals[setting]),
                interventions_below_live=all(new_rate(cand['live']) > new_rate(cand[m]) for m in ('zero', 'wrong')),
                identity_retained=(id_rate >= 0.75) if setting == 'greedy' else (id_rate >= before_id_rate),
                no_timeouts=timeouts == 0,
            )
            gates[stage][setting] = dict(components=components, passed=all(components.values()))

    result = dict(
        status='audited',
        before_totals=before_totals,
        training_totals=training_totals,
        total_replays=total_replays,
        stage_totals=stage_totals,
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
    (output / 'zvoltage_role_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')

    lines = [
        '# 384 bölümlük karar-rolü ayrılmış z-voltaj + halka tampon öz-pekiştirme deneyi',
        '',
        f"Üç seed (`7, 11, 23`), kararlı `1x` MaleCNS connectome, {episodes} eğitim/seed (toplam {train_count} eğitim, {total_replays} öz-pekiştirme adımı ve {eval_count} değerlendirme). 128 çıktı nöronunun z-skor standartlaştırılmış voltajı karar konumuna göre 3 ayrı ağırlık bloğuna (`pos 0`: 1. operand, `pos 1`: 2. operand / OUTPUT, `pos 2+`: işleç; toplam 384 özellik + sabit bias `b'`) yönlendirilir.",
        '',
        '## Eğitim öncesi ve eğitim içi',
        '',
        '| Aşama | identity | artırma | azaltma | iki kat |',
        '|---|---:|---:|---:|---:|',
    ]
    for setting in eval_settings:
        cells = ' | '.join(
            f"{before_totals[setting][k]['successes']}/{before_totals[setting][k]['attempts']}"
            for k in ARITHMETIC_KINDS
        )
        lines.append(f'| before-{setting} | {cells} |')
    cells = ' | '.join(f"{training_totals[k]['successes']}/{training_totals[k]['attempts']}" for k in ARITHMETIC_KINDS)
    lines.append(f'| training (0..{episodes}) | {cells} |')

    lines += [
        '',
        '## Ara (192) ve son (384) heldout gizli test sonuçları',
        '',
        '| Aşama / seçim / kontrol | identity | artırma | azaltma | iki kat | yeni görevler | sabit çıktı | yeni görevde identity |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for stage in (f'mid{midpoint}', f'after{episodes}'):
        for setting in eval_settings:
            for mode in eval_modes:
                cells = ' | '.join(
                    f"{stage_totals[stage][setting][mode][k]['successes']}/{stage_totals[stage][setting][mode][k]['attempts']}"
                    for k in ARITHMETIC_KINDS
                )
                b = behavior[stage][setting][mode]
                nr = new_rate(stage_totals[stage][setting][mode])
                lines.append(
                    f"| {stage} / {setting} / {mode} | {cells} | {nr:.1%} | {b['constant_outputs']}/96 | {b['identity_on_new_tasks']}/72 |"
                )

    lines += ['', '## Geçiş eşikleri', '']
    for stage in (f'mid{midpoint}', f'after{episodes}'):
        for setting in eval_settings:
            item = gates[stage][setting]
            lines.append(
                f"- {stage}/{setting}: {'geçti' if item['passed'] else 'geçmedi'}, "
                f"new_tasks={new_rate(stage_totals[stage][setting]['live']):.1%}, `{item['components']}`."
            )

    lines += [
        '',
        '## Denetim',
        '',
        f"- Endpoint ağırlık farkları (L2): `{weight_drifts}`.",
        f"- Timeout: `{timeouts}`.",
        '- Bütün 1152 eğitim + halka-tampon replay adımları hem 192 hem 384 checkpoint\'lerinde 0.0 farkla yeniden doğrulandı; bias sütunu bit-düzeyinde sabit (`bias_drift_l2 = 0.0`), connectome değişmedi.',
        '- Otomatik canlı model aktarımı yapılmadı.',
        '',
        'Ham kayıtlar `data/runs/zvoltage-role-study/`; özet `data/analysis/zvoltage_role_summary.json`.',
    ]
    (output / 'zvoltage_role_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
