"""Paired raw vs per-neuron z-standardized 128-output-voltage centered-replay study."""

import argparse
import copy
import json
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
from .task_signal_study import smooth_readout_activity, warmed_simulate
from .voltage_replay_study import (
    DEFAULT_SOURCE,
    EVAL_MODES,
    EVAL_SETTINGS,
    REPLAY_EVERY,
    REPLAY_LR,
    REPLAY_MAX_STEP,
    REPLAY_PASSES,
    centered_voltage_readout_activity,
    make_voltage_readout,
    normalized_output_voltage,
)
from .window_learning_study import summary


def standardized_output_voltage(voltage, output_indices, mean_v, std_v):
    """Per-neuron z-score mapped smoothly to (0, 1); silent neurons stay at 0.5."""
    v = np.asarray(voltage, dtype=float)[output_indices.ravel()]
    mean_v = np.asarray(mean_v, dtype=float)
    std_v = np.asarray(std_v, dtype=float)
    active = std_v > 1e-6
    z = np.zeros_like(v)
    z[active] = (v[active] - mean_v[active]) / std_v[active]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -6.0, 6.0)))


def make_z_voltage_readout_activity(mean_v, std_v):
    mean_v = np.asarray(mean_v, dtype=float).copy()
    std_v = np.asarray(std_v, dtype=float).copy()

    def readout_activity(self):
        if self.zero_readout_activity:
            if self.readout.activity_center is not None:
                return self.readout.activity_center.copy()
            return np.full(self.output_indices.size, 0.5, dtype=float)
        return standardized_output_voltage(self.engine.voltage, self.output_indices, mean_v, std_v)

    return readout_activity


def calibrate_voltage_stats(source_agent, episodes=32):
    """Estimate label-free spike mean, raw voltage stats, and z-voltage stats on train split."""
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
    raw_v_rows = []
    norm_v_rows = []

    def capture_decode(self, mask=None, *, deterministic=False):
        spike_rows.append(self.readout_activity().copy())
        raw_v_rows.append(self.engine.voltage[self.output_indices.ravel()].copy())
        norm_v_rows.append(normalized_output_voltage(self.engine.voltage, self.output_indices))
        return record_decode(self, mask, deterministic=deterministic)

    probe.decode_action = MethodType(capture_decode, probe)
    probe.trajectory = []
    world = make_world('expression', 6000000, 'train')
    for _ in range(episodes):
        probe.trajectory = []
        run_episode(probe, world, learn=False, mask_actions=True, max_actions=16, duration_ms=12)

    s_arr = np.asarray(spike_rows, dtype=float)
    raw_arr = np.asarray(raw_v_rows, dtype=float)
    norm_arr = np.asarray(norm_v_rows, dtype=float)
    mean_v = raw_arr.mean(axis=0)
    std_v = raw_arr.std(axis=0)
    z_arr = np.asarray(
        [standardized_output_voltage(v, np.arange(len(v)), mean_v, std_v) for v in raw_arr],
        dtype=float,
    )
    assert s_arr.shape[1] == 8 and raw_arr.shape[1] == 128 and z_arr.shape == raw_arr.shape
    return dict(
        spike_center=s_arr.mean(axis=0),
        raw_norm_center=norm_arr.mean(axis=0),
        raw_norm_std=norm_arr.std(axis=0),
        voltage_mean=mean_v,
        voltage_std=std_v,
        z_center=z_arr.mean(axis=0),
        z_std=z_arr.std(axis=0),
        calibration_steps=int(len(s_arr)),
    )


def run(source, output, episodes=192):
    if type(episodes) is not int or not 4 <= episodes <= 256 or episodes % 4:
        raise ValueError('balanced budget 4..256 required')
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
        variants=['raw_voltage_replay', 'z_voltage_replay'],
        training_per_seed=episodes,
        before_episodes=16,
        after_episodes=32,
        control_episodes=32,
        calibration_episodes=32,
        calibration_steps=cal['calibration_steps'],
        spike_center=cal['spike_center'].tolist(),
        raw_norm_center=cal['raw_norm_center'].tolist(),
        raw_norm_std=cal['raw_norm_std'].tolist(),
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
            bank='Latest self-generated successful training trajectory per task',
        ),
        automatic_promotion=False,
        shared='stable 1x MaleCNS connectome, 128 output-neuron subthreshold voltage, zero-init neural weights, same frozen mean-folded bias b\', relative_v2, 36ms settling + 12ms decision, expression grammar, temp=2, entropy=.05, balanced own-discovery replay',
        intervention='z_voltage_replay standardizes each active output neuron by train-calibrated (mean_v, std_v) via sigmoid(clip((v - mean_v)/std_v, -6, 6)) so subthreshold voltage deviations match the O(1) scale of the frozen bias',
        labels='Task names only balance the replay bank; never passed to neural observation/readout',
        evaluation='Original evaluator only, exact hidden success plus constant-output/identity-shortcut diagnostics under both explore (T=2) and greedy (argmax) decoding with live/zero/wrong controls',
        gate='Per selection setting (explore, greedy): each new task >=25%; z_voltage_replay beats raw_voltage_replay and own before; live beats zero/wrong; identity retained; constant-output rate not increased; no timeouts',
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
            if variant == 'z_voltage_replay':
                agent.readout = make_voltage_readout(agent.readout, cal['spike_center'], cal['z_center'])
                agent.readout_activity = MethodType(
                    make_z_voltage_readout_activity(cal['voltage_mean'], cal['voltage_std']), agent
                )
            else:
                agent.readout = make_voltage_readout(agent.readout, cal['spike_center'], cal['raw_norm_center'])
                agent.readout_activity = MethodType(centered_voltage_readout_activity, agent)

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
