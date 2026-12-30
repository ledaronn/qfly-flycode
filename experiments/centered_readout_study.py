"""Paired uncentered vs mean-centered frozen-bias readout learning study."""

import argparse
import copy
import json
from pathlib import Path
from types import MethodType

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import latest_path, restore_live
from flycore.live_session import LiveSession
from flycore.training import run_episode
from .discovery_reinforcement import make_world, record_decode
from .selection_evaluation_study import evaluate_selection
from .task_signal_study import smooth_readout_activity, warmed_simulate
from .window_learning_study import summary

EVAL_SETTINGS = ('explore', 'greedy')
EVAL_MODES = ('live', 'zero', 'wrong')


def centered_smooth_readout_activity(self):
    if self.zero_readout_activity:
        if self.readout.activity_center is not None:
            return self.readout.activity_center.copy()
        return np.zeros(len(self.actions))
    scaled = self.neural_activity * self.feature_scale
    return scaled / (1 + scaled)


def calibrate_activity_center(source_agent, episodes=32):
    """Estimate label-free mean smooth neural activity on train split only."""
    probe = copy.deepcopy(source_agent)
    probe.capture_spike_frames = False
    probe.learning_enabled = False
    probe.rng = np.random.default_rng(5000000)
    probe.simulate = MethodType(warmed_simulate, probe)
    probe.readout_activity = MethodType(smooth_readout_activity, probe)
    probe.decode_action = MethodType(record_decode, probe)
    probe.readout.temperature = 2
    probe.readout.entropy_bonus = 0.05
    probe.readout.warmup_updates = 0
    probe.trajectory = []
    world = make_world('expression', 6000000, 'train')
    activities = []
    for _ in range(episodes):
        probe.trajectory = []
        run_episode(probe, world, learn=False, mask_actions=True, max_actions=16, duration_ms=12)
        activities.extend(state['activity'] for state in probe.trajectory)
    arr = np.asarray(activities, dtype=float)
    assert arr.ndim == 2 and arr.shape[1] == 8 and len(arr) >= episodes and np.isfinite(arr).all()
    return arr.mean(axis=0), arr.std(axis=0), int(len(arr))


def run(source, output, episodes=128):
    if type(episodes) is not int or not 4 <= episodes <= 128 or episodes % 4:
        raise ValueError('balanced budget 4..128 required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / 'source_live_state.npz'
    snapshot.write_bytes(Path(source).read_bytes())

    session = LiveSession(output=output / 'bootstrap', resume=False)
    restore_live(session, snapshot)
    center, center_std, calibration_steps = calibrate_activity_center(session.agent, episodes=32)

    protocol = dict(
        source=str(source),
        source_sha256=sha256_file(snapshot),
        seeds=[7, 11, 23],
        variants=['uncentered', 'centered'],
        training_per_seed=episodes,
        before_episodes=16,
        after_episodes=32,
        control_episodes=32,
        calibration_episodes=32,
        calibration_steps=calibration_steps,
        activity_center=center.tolist(),
        activity_std=center_std.tolist(),
        eval_settings=list(EVAL_SETTINGS),
        eval_modes=list(EVAL_MODES),
        features=8,
        decision_ms=12,
        settling_ms=36,
        freeze_bias=True,
        self_imitation=False,
        automatic_promotion=False,
        shared='same initial policy (include_bias=True, freeze_bias=True), relative_v2, smooth eight neural rates, expression grammar, temp=2, entropy=.05, global baseline, original PythonEvaluator',
        intervention='centered subtracts train-calibrated mean neural activity mu from activity and folds W_init @ mu into the frozen bias so initial policy is identical while neural gradients respond only to deviations (a - mu)',
        evaluation='Original evaluator only, exact hidden success plus constant-output/identity-shortcut diagnostics under both explore (T=2) and greedy (argmax) decoding with live/zero/wrong controls (zero control sets centered neural contribution to 0)',
        gate='Per selection setting (explore, greedy): each new task >=25%; centered beats uncentered and own before; live beats zero/wrong; identity retained; constant-output rate not increased; no timeouts',
    )
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    names = [
        __file__,
        'flycore/readout.py',
        'flycore/live_checkpoint.py',
        'flycore/training.py',
        'worlds/python_world.py',
        'worlds/python_worker.py',
        'worlds/expression_world.py',
        'worlds/example_world.py',
        'worlds/example_encoding.py',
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
            agent.readout_activity = MethodType(centered_smooth_readout_activity, agent)
            agent.decode_action = MethodType(record_decode, agent)
            agent.readout.temperature = 2
            agent.readout.entropy_bonus = 0.05
            agent.readout.warmup_updates = 0
            agent.readout.freeze_bias = True
            if variant == 'centered':
                agent.readout.center_around(center)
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
            rows = []
            with (folder / 'training.jsonl').open('w', encoding='utf-8') as handle:
                for episode in range(1, episodes + 1):
                    agent.trajectory = []
                    baseline = agent.readout.baseline
                    result = run_episode(agent, world, learn=True, mask_actions=True, max_actions=16, duration_ms=12)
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
                        trace=copy.deepcopy(agent.trajectory),
                        results=world.evaluation.results,
                    )
                    handle.write(json.dumps(row, allow_nan=False) + '\n')
                    handle.flush()
                    rows.append(row)
                    if episode % 32 == 0:
                        print(f'seed={seed} variant={variant} episode={episode}', flush=True)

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
                        neural_diff=record['neural_max_abs_diff'],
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
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=128)
    args = parser.parse_args()
    run(args.source or latest_path('data/runs/live-python'), args.output, args.episodes)
