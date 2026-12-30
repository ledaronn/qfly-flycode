"""Frozen Stage 1/2 endpoints: task transfer and activity-preserving interventions."""

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
from types import MethodType

import numpy as np
import yaml

from flycore.connectome_data import sha256_file
from flycore.population import PopulationCore
from flycore.training import run_episode
from worlds.curriculum import Task, curriculum_task
from worlds.population_world import PopulationCodeWorld
from .calibrate_connectome import load_candidate

PANELS = {1: ("reference", "new_examples", "distant_examples", "transfer_zero"),
          2: ("reference", "new_examples", "distant_examples", "mixed_same_cue")}
MODES = ("live", "zero", "channel_permutation", "position_replay")


def cases(kind, inputs):
    return tuple((int(x), int(x) if kind == "identity" else 1 if kind == "constant_one" else 0) for x in inputs)


def make_tasks(stage, panel, episodes, seed):
    if stage not in PANELS or panel not in PANELS[stage] or type(episodes) is not int or episodes <= 0:
        raise ValueError("invalid task panel or budget")
    rng = np.random.default_rng(seed)
    kinds = ["constant_one" if stage == 1 else "identity"] * episodes
    if panel == "transfer_zero":
        kinds = ["constant_zero"] * episodes
    elif panel == "mixed_same_cue":
        kinds = ["identity", "constant_one", "constant_zero"] * (episodes // 3) + ["identity", "constant_one", "constant_zero"][:episodes % 3]
        rng.shuffle(kinds)
    original = curriculum_task(stage)
    tasks = []
    for kind in kinds:
        if panel == "reference":
            xs, tests, hidden = ([x for x, _ in pairs] for pairs in (original.examples, original.tests, original.hidden_tests))
        elif panel == "distant_examples":
            xs = rng.choice([-100, -80, -50, 50, 80, 100], size=3, replace=False)
            tests, hidden = [-128, -64, 64, 128, 256], [-1024, -257, 257, 511, 1024]
        else:
            xs = rng.choice([-8, -6, -5, 4, 5, 6, 8, 10, 12], size=3, replace=False)
            tests, hidden = [-9, -7, 13, 17, 23], [-16, -12, 15, 19, 31]
        tasks.append(Task(stage, f"{panel}/{kind}", cases(kind, xs), cases(kind, tests), cases(kind, hidden)))
    return tasks


class ActivityControl:
    """Intervention RNG is separate from action selection; no training labels."""

    def __init__(self, mode, seed, bank=None, bank_positions=None):
        if mode not in MODES:
            raise ValueError("unknown activity intervention")
        self.mode, self.rng = mode, np.random.default_rng(seed)
        self.shift = int(self.rng.integers(1, 8))
        self.bank = np.asarray(bank, dtype=float) if bank is not None else None
        self.bank_positions = np.asarray(bank_positions) if bank_positions is not None else None
        if mode == "position_replay":
            if (self.bank is None or self.bank.ndim != 2 or self.bank.shape[1] != 8 or not len(self.bank)
                    or not np.isfinite(self.bank).all() or np.any(self.bank < 0) or np.any(self.bank > 1)
                    or self.bank_positions is None or self.bank_positions.shape != (len(self.bank),)
                    or self.bank_positions.dtype.kind not in "iu" or np.any(self.bank_positions < 0)):
                raise ValueError("replay requires normalized vectors and positions")
        self.orders, self.cursors = {}, {}
        self.live, self.used, self.positions, self.source_indices, self.effects = [], [], [], [], []
        self.fallback_count = 0
        self.voltage_min, self.voltage_max = float("inf"), float("-inf")

    def transform(self, values, position):
        values = np.asarray(values, dtype=float)
        if values.shape != (8,) or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
            raise ValueError("invalid live activity")
        source = -1
        if self.mode == "live":
            used = values.copy()
        elif self.mode == "zero":
            used = np.zeros(8)
        elif self.mode == "channel_permutation":
            used = np.roll(values, self.shift)
        else:
            candidates = np.flatnonzero(self.bank_positions == position)
            if not len(candidates):
                candidates = np.arange(len(self.bank)); self.fallback_count += 1
            if position not in self.orders or self.cursors[position] >= len(self.orders[position]):
                self.orders[position] = self.rng.permutation(candidates)
                self.cursors[position] = 0
            source = int(self.orders[position][self.cursors[position]])
            self.cursors[position] += 1
            used = self.bank[source].copy()
        self.live.append(values.copy()); self.used.append(used.copy())
        self.positions.append(position); self.source_indices.append(source)
        return used


def controlled_decode(self, action_mask=None, *, deterministic=False):
    if not self.last_finite or self.last_voltage_min < -200 or self.last_voltage_max > 0:
        raise RuntimeError("evaluation failed the frozen numerical safety gate")
    self.activity_control.voltage_min = min(self.activity_control.voltage_min, self.last_voltage_min)
    self.activity_control.voltage_max = max(self.activity_control.voltage_max, self.last_voltage_max)
    live = PopulationCore.readout_activity(self)
    used = self.activity_control.transform(live, self.readout.decisions)
    _, p = self.readout.distribution(live, action_mask)
    _, q = self.readout.distribution(used, action_mask)
    self.activity_control.effects.append(float(np.abs(p-q).sum()/2))
    return self.actions[self.readout.select(used, self.rng, mask=action_mask, deterministic=deterministic)]


def signature(hidden):
    if not hidden.executable:
        return "invalid"
    outputs = [r["output"] for r in hidden.results]
    if all(y == 0 for y in outputs):
        return "constant_zero"
    if all(y == 1 for y in outputs):
        return "constant_one"
    return "other"


def evaluate_tasks(template, tasks, *, seed, control, folder, duration_ms):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
    agent = copy.deepcopy(template)
    agent.rng = np.random.default_rng(seed)
    agent.activity_control = control
    agent.decode_action = MethodType(controlled_decode, agent)
    world = PopulationCodeWorld(tasks[0].stage, max_tokens=8)
    before = agent.readout.weights.copy(), agent.base_matrix.data.copy(), agent.readout.updates
    records = []
    with (folder / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for task in tasks:
            world.task = task
            result = run_episode(agent, world, learn=False, duration_ms=duration_ms, max_actions=8, mask_actions=True)
            hidden = world.evaluator.evaluate(world.program, task, hidden=True)
            kind = signature(hidden)
            if hidden.executable and all(r["output"] == x for r, (x, _) in zip(hidden.results, task.hidden_tests)):
                kind = "identity"
            row = dict(task=task.name, actions=list(result.actions), success=world.evaluation.success,
                       validity=world.evaluation.valid, hidden_success=hidden.success,
                       hidden_accuracy=hidden.pass_fraction, program_kind=kind, steps=result.steps)
            records.append(row); stream.write(json.dumps(row) + "\n")
    if (not np.array_equal(before[0], agent.readout.weights)
            or not np.array_equal(before[1], agent.base_matrix.data) or before[2] != agent.readout.updates):
        raise RuntimeError("evaluation changed learned parameters")
    live, used = np.asarray(control.live), np.asarray(control.used)
    np.savez_compressed(folder / "activity.npz", live=live, used=used, positions=control.positions,
                        source_indices=control.source_indices)
    by_kind = {}
    for kind in sorted({r["task"].split("/")[-1] for r in records}):
        rows = [r for r in records if r["task"].endswith("/"+kind)]
        by_kind[kind] = dict(episodes=len(rows), success=float(np.mean([r["success"] for r in rows])),
                            program_counts={name: sum(r["program_kind"] == name for r in rows)
                                            for name in ("identity", "constant_one", "constant_zero", "other", "invalid")})
    summary = dict(episodes=len(records), success_rate=float(np.mean([r["success"] for r in records])),
                   hidden_success_rate=float(np.mean([r["hidden_success"] for r in records])),
                   hidden_test_accuracy=float(np.mean([r["hidden_accuracy"] for r in records])),
                   validity_rate=float(np.mean([r["validity"] for r in records])), by_kind=by_kind,
                   decisions=len(used), activity_mean=used.mean(axis=0).tolist(),
                   live_activity_mean=live.mean(axis=0).tolist(),
                   active_fraction=(used > 0).mean(axis=0).tolist(),
                   mean_policy_tv=float(np.mean(control.effects)), mode=control.mode,
                   channel_shift=control.shift if control.mode == "channel_permutation" else None,
                   max_window_sorted_difference=float(np.abs(np.sort(live, axis=1)-np.sort(used, axis=1)).max()),
                   replay_fallback_windows=control.fallback_count, weights_unchanged=True)
    summary.update(voltage_min=control.voltage_min, voltage_max=control.voltage_max, numerically_safe=True)
    if control.mode == "position_replay":
        summary["replay_bank_mean"] = control.bank.mean(axis=0).tolist()
        summary["replay_used_vs_bank_mean_l1"] = float(np.abs(used.mean(axis=0)-control.bank.mean(axis=0)).sum())
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, control


def load_endpoint(config, circuit, populations, nt, endpoint, seed):
    agent = PopulationCore(circuit, populations, nt, signs=config["transmitter_signs"],
                           transform=config["transform"], scale=config["scale"],
                           input_current=config["input_current"], seed=seed,
                           feature_scale=config.get("feature_scale"), readout_config=config.get("readout_config"))
    with np.load(endpoint, allow_pickle=False) as stored:
        meta = json.loads(str(stored["metadata"]))
        if (not np.array_equal(agent.base_matrix.indices, stored["matrix_indices"])
                or not np.array_equal(agent.base_matrix.indptr, stored["matrix_indptr"])
                or meta["feature_scale"] != agent.feature_scale.tolist()
                or meta["include_bias"] != agent.readout.include_bias):
            raise ValueError("endpoint does not match configuration")
        agent.base_matrix.data[:] = stored["matrix_data"]
        agent.readout.weights[:] = stored["readout"]
    agent.learning_enabled = False
    return agent


def run_study(pilot, output, *, episodes=100):
    if type(episodes) is not int or not 0 < episodes <= 100:
        raise ValueError("study episode budget must be 1..100")
    pilot, output = Path(pilot), Path(output)
    config = yaml.safe_load((pilot / "config.yaml").read_text(encoding="utf-8"))
    if json.loads((pilot / "report.json").read_text(encoding="utf-8"))["status"] != "completed":
        raise ValueError("requires completed source pilot")
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(training=False, stages=[1, 2], panels=PANELS, conditions=MODES, seeds=[7, 11, 23],
                    episodes_per_panel=episodes, bank_episodes_per_panel=episodes,
                    source_pilot=str(pilot), config_sha256=sha256_file(pilot / "config.yaml"),
                    feedback="Causal previous-episode feedback retained within each condition; independent initial world.",
                    replay="Separate evaluation-only rollout bank from the frozen trained endpoint, same position vectors shuffled without replacement per cycle; actual closed-loop marginal match measured, not assumed.",
                    permutation="One nonidentity cyclic channel permutation per seed/panel; exactly preserves each decision's feature multiset, not per-channel rates.",
                    transfer="constant_zero and mixed_same_cue were not trained; report separately from novel inputs of known functions.",
                    interpretation="No new training, no Stage 3, no threshold selection or hyperparameter tuning on results.")
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    sources = [__file__, "flycore/population.py", "flycore/readout.py", "flycore/training.py", "worlds/population_world.py", "worlds/code_world.py", "worlds/evaluator.py"]
    (output / "source_hashes.json").write_text(json.dumps({str(p):sha256_file(p) for p in sources}, indent=2), encoding="utf-8")
    circuit, populations, nt = load_candidate(config["candidate_folder"])
    runs, hashes = [], {}
    for seed in protocol["seeds"]:
        for stage in protocol["stages"]:
            endpoint = pilot / f"seed-{seed}" / "original" / f"stage-{stage}" / "endpoint.npz"
            hashes[str(endpoint)] = sha256_file(endpoint)
            template = load_endpoint(config, circuit, populations, nt, endpoint, seed)
            for index, panel in enumerate(PANELS[stage]):
                folder = output / f"seed-{seed}" / f"stage-{stage}" / panel
                folder.mkdir(parents=True)
                schedule_seed = 4100000 + stage*100 + index
                tasks = make_tasks(stage, panel, episodes, schedule_seed)
                bank_tasks = make_tasks(stage, panel, episodes, schedule_seed + 1000000)
                (folder / "tasks.json").write_text(json.dumps(dict(evaluation=[asdict(t) for t in tasks], bank=[asdict(t) for t in bank_tasks]), indent=2), encoding="utf-8")
                args = dict(duration_ms=config["duration_ms"])
                _, bank_control = evaluate_tasks(template, bank_tasks, seed=seed+4000000,
                                                 control=ActivityControl("live", seed), folder=folder/"bank", **args)
                for mode in MODES:
                    control = ActivityControl(mode, seed+5000000+stage*100+index,
                                              bank_control.used, bank_control.positions)
                    result, _ = evaluate_tasks(template, tasks, seed=seed+6000000, control=control,
                                               folder=folder/mode, **args)
                    runs.append(dict(seed=seed, stage=stage, panel=panel, endpoint_sha256=hashes[str(endpoint)], **result))
                print(f"seed={seed} stage={stage} {panel}: "+", ".join(f"{r['mode']}={r['success_rate']:.3f}" for r in runs[-4:]), flush=True)
    if any(sha256_file(p) != h for p,h in hashes.items()):
        raise RuntimeError("source endpoint changed during evaluation")
    (output / "endpoint_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    result = dict(status="completed", training_episodes=0, bank_episodes=24*episodes,
                  evaluation_episodes=96*episodes, runs=runs, increment_recommended=False)
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("data/runs/readout-dependence/scaled_bias"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/generalization-controls"))
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    run_study(args.pilot, args.output, episodes=args.episodes)


if __name__ == "__main__":
    main()
