"""Extended 384-episode z-standardized 128-output-voltage study with per-task ring-buffer replay."""

import argparse
import copy
import json
from collections import deque
from pathlib import Path
from types import MethodType

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import restore_live
from flycore.live_session import LiveSession
from flycore.self_imitation import reinforce_success
from flycore.training import run_episode
from worlds.python_world import ARITHMETIC_KINDS
from .discovery_reinforcement import make_world, record_decode
from .selection_evaluation_study import evaluate_selection
from .task_signal_study import warmed_simulate
from .voltage_replay_study import (
    DEFAULT_SOURCE,
    EVAL_MODES,
    EVAL_SETTINGS,
    REPLAY_EVERY,
    REPLAY_LR,
    REPLAY_MAX_STEP,
    REPLAY_PASSES,
    make_voltage_readout,
)
from .window_learning_study import summary
from .zvoltage_replay_study import calibrate_voltage_stats, make_z_voltage_readout_activity

BANK_CAPACITY = 8


def select_replay_entry(entries, replay_round, pass_index):
    """Deterministic round-robin selection over a task's own successful trajectory buffer."""
    if not entries:
        raise ValueError('replay buffer must be nonempty')
    return entries[(replay_round + pass_index) % len(entries)]


def run(source, output, episodes=384, midpoint=192):
    if type(episodes) is not int or not 8 <= episodes <= 512 or episodes % 4:
        raise ValueError('balanced budget 8..512 required')
    if type(midpoint) is not int or not 4 <= midpoint < episodes or midpoint % 4:
        raise ValueError('midpoint must be a balanced checkpoint below episodes')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / 'source_live_state.npz'
    snapshot.write_bytes(Path(source).read_bytes())

    session = LiveSession(output=output / 'bootstrap', resume=False)
    restore_live(session, snapshot)
    cal = calibrate_voltage_stats(session.agent, episodes=32)

    protocol = dict(
        source=str(source),
        source_sha256=sha256_file(snapshot),
        seeds=[7, 11, 23],
        variant='z_voltage_buffer_replay',
        training_per_seed=episodes,
        midpoint_episodes=midpoint,
        before_episodes=16,
        after_episodes=32,
        control_episodes=32,
        calibration_episodes=32,
        calibration_steps=cal['calibration_steps'],
        spike_center=cal['spike_center'].tolist(),
        voltage_mean=cal['voltage_mean'].tolist(),
        voltage_std=cal['voltage_std'].tolist(),
        z_center=cal['z_center'].tolist(),
        z_std=cal['z_std'].tolist(),
        eval_settings=list(EVAL_SETTINGS),
        eval_modes=list(EVAL_MODES),
        decision_ms=12,
        settling_ms=36,
        freeze_bias=True,
        self_imitation=True,
        replay=dict(
            every_episodes=REPLAY_EVERY,
            passes=REPLAY_PASSES,
            learning_rate=REPLAY_LR,
            max_step_norm=REPLAY_MAX_STEP,
            bank_capacity=BANK_CAPACITY,
            selection='Deterministic round-robin over up to 8 latest own successful training trajectories per task',
        ),
        automatic_promotion=False,
        shared='stable 1x MaleCNS connectome, 128 output-neuron z-standardized subthreshold voltage, zero-init neural weights, frozen mean-folded initial bias b\', relative_v2, 36ms settling + 12ms decision, expression grammar, temp=2, entropy=.05',
        labels='Task names only balance the replay bank; never passed to neural observation/readout',
        gate='Per selection setting (explore, greedy) at 384 episodes: each new task >=25%; learning gain over before; live beats zero/wrong; identity >= 75% (greedy) or >= before (explore); no timeouts',
    )
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    names = [
        __file__,
        'flycore/readout.py',
        'flycore/self_imitation.py',
        'flycore/live_checkpoint.py',
        'flycore/training.py',
        'worlds/python_world.py',
        'worlds/python_worker.py',
        'worlds/expression_world.py',
        'worlds/example_world.py',
        'worlds/example_encoding.py',
        'experiments/voltage_replay_study.py',
        'experiments/zvoltage_replay_study.py',
        'experiments/discovery_reinforcement.py',
        'experiments/selection_evaluation_study.py',
        'experiments/task_signal_study.py',
        'experiments/window_learning_study.py',
    ]
    (output / 'source_hashes.json').write_text(
        json.dumps({str(p): sha256_file(p) for p in names}, indent=2), encoding='utf-8'
    )

    runs = []
    for seed in protocol['seeds']:
        folder = output / f'seed-{seed}'
        folder.mkdir(parents=True)
        agent = copy.deepcopy(session.agent)
        agent.capture_spike_frames = False
        agent.learning_enabled = True
        agent.rng = np.random.default_rng(seed + 1000000)
        agent.simulate = MethodType(warmed_simulate, agent)
        agent.decode_action = MethodType(record_decode, agent)
        agent.readout = make_voltage_readout(agent.readout, cal['spike_center'], cal['z_center'])
        agent.readout_activity = MethodType(
            make_z_voltage_readout_activity(cal['voltage_mean'], cal['voltage_std']), agent
        )
        agent.trajectory = []
        initial_updates = agent.readout.updates
        initial_bias = agent.readout.weights[:, -1].copy()
        initial_neural = agent.readout.weights[:, :-1].copy()

        before_summary = {}
        for setting in EVAL_SETTINGS:
            before_rows = evaluate_selection(agent, seed, setting=setting, mode='live', episodes=16)
            (folder / f'before-{setting}.json').write_text(json.dumps(before_rows, allow_nan=False), encoding='utf-8')
            before_summary[setting] = summary(before_rows)

        world = make_world('expression', seed + 2000000)
        bank = {k: deque(maxlen=BANK_CAPACITY) for k in ARITHMETIC_KINDS}
        rows = []
        replay_steps = 0
        mid_summary = None
        mid_replay_steps = None

        with (folder / 'training.jsonl').open('w', encoding='utf-8') as handle:
            for episode in range(1, episodes + 1):
                agent.trajectory = []
                baseline = agent.readout.baseline
                result = run_episode(agent, world, learn=True, mask_actions=True, max_actions=16, duration_ms=12)
                trace = copy.deepcopy(agent.trajectory)
                if world.evaluation.success:
                    bank[world.active_task].append(dict(episode=episode, program=list(result.actions), trace=trace))
                replays = []
                if episode % REPLAY_EVERY == 0:
                    replay_round = episode // REPLAY_EVERY - 1
                    for pass_index in range(REPLAY_PASSES):
                        for kind in ARITHMETIC_KINDS:
                            entries = bank[kind]
                            if entries:
                                entry = select_replay_entry(entries, replay_round, pass_index)
                                step_metrics = reinforce_success(
                                    agent.readout,
                                    entry['trace'],
                                    learning_rate=REPLAY_LR,
                                    max_step_norm=REPLAY_MAX_STEP,
                                )
                                replays.append(
                                    dict(task=kind, source_episode=entry['episode'], metrics=step_metrics)
                                )
                                replay_steps += 1
                row = dict(
                    episode=episode,
                    task=world.active_task,
                    examples=world.task.examples,
                    program=list(result.actions),
                    success=world.evaluation.success,
                    reward=result.reward,
                    status=world.evaluation.status,
                    hidden_success=None,
                    hidden_status=None,
                    simulation_steps=result.simulation_steps,
                    baseline_before=baseline,
                    metrics=copy.deepcopy(agent.last_learning_metrics),
                    trace=trace,
                    results=world.evaluation.results,
                    replays=replays,
                )
                handle.write(json.dumps(row, allow_nan=False) + '\n')
                handle.flush()
                rows.append(row)
                if episode % 64 == 0:
                    counts = {k: len(bank[k]) for k in ARITHMETIC_KINDS}
                    print(f'seed={seed} episode={episode} replays={replay_steps} bank={counts}', flush=True)

                if episode == midpoint:
                    assert agent.readout.updates == initial_updates + midpoint
                    np.testing.assert_array_equal(agent.readout.weights[:, -1], initial_bias)
                    agent.save_checkpoint(folder / f'endpoint-{midpoint}.npz')
                    mid_replay_steps = replay_steps
                    mid_summary = {}
                    for setting in EVAL_SETTINGS:
                        mid_summary[setting] = {}
                        for mode in EVAL_MODES:
                            measured = evaluate_selection(agent, seed, setting=setting, mode=mode, episodes=32)
                            (folder / f'mid{midpoint}-{setting}-{mode}.json').write_text(
                                json.dumps(measured, allow_nan=False), encoding='utf-8'
                            )
                            mid_summary[setting][mode] = summary(measured)
                    print(
                        json.dumps(
                            dict(
                                seed=seed,
                                checkpoint=midpoint,
                                explore_live=mid_summary['explore']['live'],
                                greedy_live=mid_summary['greedy']['live'],
                            )
                        ),
                        flush=True,
                    )

        assert agent.readout.updates == initial_updates + episodes
        assert np.isfinite(agent.readout.weights).all()
        np.testing.assert_array_equal(agent.readout.weights[:, -1], initial_bias)
        agent.save_checkpoint(folder / f'endpoint-{episodes}.npz')

        after_summary = {}
        for setting in EVAL_SETTINGS:
            after_summary[setting] = {}
            for mode in EVAL_MODES:
                measured = evaluate_selection(agent, seed, setting=setting, mode=mode, episodes=32)
                (folder / f'after{episodes}-{setting}-{mode}.json').write_text(
                    json.dumps(measured, allow_nan=False), encoding='utf-8'
                )
                after_summary[setting][mode] = summary(measured)

        record = dict(
            seed=seed,
            initial_updates=initial_updates,
            mid_updates=initial_updates + midpoint,
            updates=agent.readout.updates,
            mid_replay_steps=mid_replay_steps,
            replay_steps=replay_steps,
            bank_counts={k: len(bank[k]) for k in ARITHMETIC_KINDS},
            bias_max_abs_diff=float(np.max(np.abs(agent.readout.weights[:, -1] - initial_bias))),
            neural_max_abs_diff=float(np.max(np.abs(agent.readout.weights[:, :-1] - initial_neural))),
            before=before_summary,
            training=summary(rows),
            mid=mid_summary,
            after=after_summary,
        )
        runs.append(record)
        (output / 'progress.json').write_text(json.dumps(runs, indent=2), encoding='utf-8')
        print(
            json.dumps(
                dict(
                    seed=seed,
                    checkpoint=episodes,
                    replay_steps=replay_steps,
                    explore_live=after_summary['explore']['live'],
                    greedy_live=after_summary['greedy']['live'],
                )
            ),
            flush=True,
        )

    (output / 'report.json').write_text(
        json.dumps(dict(status='completed', protocol=protocol, runs=runs), indent=2), encoding='utf-8'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=384)
    parser.add_argument('--midpoint', type=int, default=192)
    args = parser.parse_args()
    run(args.source, args.output, args.episodes, args.midpoint)
