"""Paired 8-channel spike vs 128-channel output-voltage centered-replay study."""

import argparse
import copy
import inspect
import json
from pathlib import Path
from types import MethodType

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import restore_live
from flycore.live_session import LiveSession
from flycore.readout import RewardReadout
from flycore.self_imitation import reinforce_success
from flycore.training import run_episode
from worlds.python_world import ARITHMETIC_KINDS
from .centered_readout_study import centered_smooth_readout_activity
from .discovery_reinforcement import make_world, record_decode
from .selection_evaluation_study import evaluate_selection
from .task_signal_study import smooth_readout_activity, warmed_simulate
from .window_learning_study import summary

EVAL_SETTINGS = ('explore', 'greedy')
EVAL_MODES = ('live', 'zero', 'wrong')
REPLAY_EVERY = 4
REPLAY_PASSES = 2
REPLAY_LR = 0.2
REPLAY_MAX_STEP = 0.1
VOLTAGE_REST = -70.0
VOLTAGE_SCALE = 20.0
DEFAULT_SOURCE = Path('data/runs/centered-replay-study/source_live_state.npz')


def normalized_output_voltage(voltage, output_indices, *, rest=VOLTAGE_REST, scale=VOLTAGE_SCALE):
    """Map 128 output neuron membrane voltages smoothly into (0, 1) preserving inhibition."""
    v = np.asarray(voltage, dtype=float)[output_indices.ravel()]
    return 1.0 / (1.0 + np.exp(-np.clip((v - rest) / scale, -20.0, 20.0)))


def centered_voltage_readout_activity(self):
    if self.zero_readout_activity:
        if self.readout.activity_center is not None:
            return self.readout.activity_center.copy()
        return np.full(self.output_indices.size, 0.5, dtype=float)
    return normalized_output_voltage(self.engine.voltage, self.output_indices)


def calibrate_spike_and_voltage_centers(source_agent, episodes=32):
    """Estimate label-free mean smooth spike and normalized voltage on train split only."""
    probe = copy.deepcopy(source_agent)
    probe.capture_spike_frames = False
    probe.learning_enabled = False
    probe.rng = np.random.default_rng(5000000)
    probe.simulate = MethodType(warmed_simulate, probe)
    probe.readout_activity = MethodType(smooth_readout_activity, probe)
    probe.readout.temperature = 2
    probe.readout.entropy_bonus = 0.05
    probe.readout.warmup_updates = 0
    spike_rows = []
    voltage_rows = []

    def capture_decode(self, mask=None, *, deterministic=False):
        spike_rows.append(self.readout_activity().copy())
        voltage_rows.append(normalized_output_voltage(self.engine.voltage, self.output_indices))
        return record_decode(self, mask, deterministic=deterministic)

    probe.decode_action = MethodType(capture_decode, probe)
    probe.trajectory = []
    world = make_world('expression', 6000000, 'train')
    for _ in range(episodes):
        probe.trajectory = []
        run_episode(probe, world, learn=False, mask_actions=True, max_actions=16, duration_ms=12)
    s_arr = np.asarray(spike_rows, dtype=float)
    v_arr = np.asarray(voltage_rows, dtype=float)
    assert s_arr.ndim == 2 and s_arr.shape[1] == 8 and v_arr.shape == (len(s_arr), 128)
    assert np.isfinite(s_arr).all() and np.isfinite(v_arr).all()
    return s_arr.mean(axis=0), v_arr.mean(axis=0), v_arr.std(axis=0), int(len(s_arr))


def make_voltage_readout(source_readout, spike_center, voltage_center):
    """Create a 128-feature centered frozen-bias readout with the same mean-folded initial bias."""
    folded_bias = source_readout.weights[:, -1] + source_readout.weights[:, :-1] @ spike_center
    params = {k: getattr(source_readout, k) for k in inspect.signature(RewardReadout).parameters if hasattr(source_readout, k)}
    params['freeze_bias'] = True
    params['activity_center'] = voltage_center
    readout = RewardReadout(len(voltage_center), len(folded_bias), **params)
    readout.weights[:, :-1] = 0.0
    readout.weights[:, -1] = folded_bias
    readout.baseline = source_readout.baseline
    readout.updates = source_readout.updates
    readout.temperature = 2
    readout.entropy_bonus = 0.05
    readout.warmup_updates = 0
    return readout


def run(source, output, episodes=192):
    if type(episodes) is not int or not 4 <= episodes <= 256 or episodes % 4:
        raise ValueError('balanced budget 4..256 required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / 'source_live_state.npz'
    snapshot.write_bytes(Path(source).read_bytes())

    session = LiveSession(output=output / 'bootstrap', resume=False)
    restore_live(session, snapshot)
    spike_center, voltage_center, voltage_std, calibration_steps = calibrate_spike_and_voltage_centers(
        session.agent, episodes=32
    )

    protocol = dict(
        source=str(source),
        source_sha256=sha256_file(snapshot),
        seeds=[7, 11, 23],
        variants=['spike_centered_replay', 'voltage_centered_replay'],
        training_per_seed=episodes,
        before_episodes=16,
        after_episodes=32,
        control_episodes=32,
        calibration_episodes=32,
        calibration_steps=calibration_steps,
        spike_center=spike_center.tolist(),
        voltage_center=voltage_center.tolist(),
        voltage_std=voltage_std.tolist(),
        voltage_transform=dict(rest=VOLTAGE_REST, scale=VOLTAGE_SCALE, formula='1 / (1 + exp(-clip((v - rest)/scale, -20, 20)))'),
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
            bank='Latest self-generated successful training trajectory per task',
        ),
        automatic_promotion=False,
        shared='stable 1x MaleCNS connectome, relative_v2, 36ms settling + 12ms decision, expression grammar, temp=2, entropy=.05, global baseline, freeze_bias=True, balanced own-discovery replay',
        intervention='voltage_centered_replay reads centered normalized subthreshold membrane voltage of the existing 128 output neurons (zero-initialized neural weights, same frozen mean-folded initial bias b\') instead of 8 pooled spike rates',
        labels='Task names only balance the replay bank; never passed to neural observation/readout',
        evaluation='Original evaluator only, exact hidden success plus constant-output/identity-shortcut diagnostics under both explore (T=2) and greedy (argmax) decoding with live/zero/wrong controls',
        gate='Per selection setting (explore, greedy): each new task >=25%; voltage_centered_replay beats spike_centered_replay and own before; live beats zero/wrong; identity retained; constant-output rate not increased; no timeouts',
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
        'experiments/centered_readout_study.py',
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
        for variant in protocol['variants']:
            folder = output / f'seed-{seed}' / variant
            folder.mkdir(parents=True)
            agent = copy.deepcopy(session.agent)
            agent.capture_spike_frames = False
            agent.learning_enabled = True
            agent.rng = np.random.default_rng(seed + 1000000)
            agent.simulate = MethodType(warmed_simulate, agent)
            agent.decode_action = MethodType(record_decode, agent)
            agent.readout.temperature = 2
            agent.readout.entropy_bonus = 0.05
            agent.readout.warmup_updates = 0
            if variant == 'voltage_centered_replay':
                agent.readout = make_voltage_readout(agent.readout, spike_center, voltage_center)
                agent.readout_activity = MethodType(centered_voltage_readout_activity, agent)
            else:
                agent.readout.freeze_bias = True
                agent.readout.center_around(spike_center)
                agent.readout_activity = MethodType(centered_smooth_readout_activity, agent)

            agent.trajectory = []
            initial_updates = agent.readout.updates
            initial_bias = agent.readout.weights[:, -1].copy()
            initial_neural = agent.readout.weights[:, :-1].copy()

            before_summary = {}
            for setting in EVAL_SETTINGS:
                before_rows = evaluate_selection(agent, seed, setting=setting, mode='live', episodes=16)
                (folder / f'before-{setting}.json').write_text(
                    json.dumps(before_rows, allow_nan=False), encoding='utf-8'
                )
                before_summary[setting] = summary(before_rows)

            world = make_world('expression', seed + 2000000)
            bank = {}
            rows = []
            replay_steps = 0
            with (folder / 'training.jsonl').open('w', encoding='utf-8') as handle:
                for episode in range(1, episodes + 1):
                    agent.trajectory = []
                    baseline = agent.readout.baseline
                    result = run_episode(agent, world, learn=True, mask_actions=True, max_actions=16, duration_ms=12)
                    trace = copy.deepcopy(agent.trajectory)
                    if world.evaluation.success:
                        bank[world.active_task] = dict(episode=episode, program=list(result.actions), trace=trace)
                    replays = []
                    if episode % REPLAY_EVERY == 0:
                        for _ in range(REPLAY_PASSES):
                            for kind in ARITHMETIC_KINDS:
                                if kind in bank:
                                    entry = bank[kind]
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
                    if episode % 48 == 0:
                        print(f'seed={seed} variant={variant} episode={episode} replays={replay_steps}', flush=True)

            assert agent.readout.updates == initial_updates + episodes
            assert np.isfinite(agent.readout.weights).all()
            np.testing.assert_array_equal(agent.readout.weights[:, -1], initial_bias)
            agent.save_checkpoint(folder / 'endpoint.npz')

            after_summary = {}
            for setting in EVAL_SETTINGS:
                after_summary[setting] = {}
                for mode in EVAL_MODES:
                    measured = evaluate_selection(agent, seed, setting=setting, mode=mode, episodes=32)
                    (folder / f'after-{setting}-{mode}.json').write_text(
                        json.dumps(measured, allow_nan=False), encoding='utf-8'
                    )
                    after_summary[setting][mode] = summary(measured)

            record = dict(
                seed=seed,
                variant=variant,
                initial_updates=initial_updates,
                updates=agent.readout.updates,
                replay_steps=replay_steps,
                discovered_tasks=sorted(bank.keys()),
                bias_max_abs_diff=float(np.max(np.abs(agent.readout.weights[:, -1] - initial_bias))),
                neural_max_abs_diff=float(np.max(np.abs(agent.readout.weights[:, :-1] - initial_neural))),
                before=before_summary,
                training=summary(rows),
                after=after_summary,
            )
            runs.append(record)
            (output / 'progress.json').write_text(json.dumps(runs, indent=2), encoding='utf-8')
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        variant=variant,
                        replay_steps=replay_steps,
                        after_explore=after_summary['explore']['live'],
                        after_greedy=after_summary['greedy']['live'],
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
    parser.add_argument('--episodes', type=int, default=192)
    args = parser.parse_args()
    run(args.source, args.output, args.episodes)
