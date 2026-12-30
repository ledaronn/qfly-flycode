"""Repeated-seed before/after policy evaluation, with matched training budgets."""

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import yaml

from flycore import FlyCore
from flycore.baselines import baseline_graph
from flycore.subgraph import build_subgraph, load_subgraph_spec
from flycore.training import train
from worlds import CodeWorld
from worlds.evaluator import ProgramEvaluator, RewardConfig
from .evaluation import evaluate_policy


def benchmark(config, *, stages, seeds, episodes, eval_episodes, output,
              conditions=("original", "frozen", "uniform"), graph=None, input_neurons=None,
              action_neurons=None, graph_source="synthetic_demo", projection=None):
    """Without ``graph`` every run builds the synthetic demo graph; with one, all runs share it."""
    if type(episodes) is not int or episodes <= 0 or type(eval_episodes) is not int or eval_episodes <= 0:
        raise ValueError("training and evaluation episode counts must be positive")
    if not stages or len(set(stages)) != len(stages) or any(s not in range(4) for s in stages):
        raise ValueError("stages must be distinct values from 0 through 3")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    allowed = {"original", "frozen", "uniform", "shuffled", "random"}
    if not conditions or len(set(conditions)) != len(conditions) or not set(conditions) <= allowed:
        raise ValueError("invalid or duplicate benchmark conditions")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    if projection is not None:
        (output / "graph_projection.json").write_text(json.dumps(projection, indent=2), encoding="utf-8")
    runs = []
    for stage in stages:
        for seed in seeds:
            run_config = copy.deepcopy(config)
            settings = run_config.setdefault("world", {})
            settings["curriculum_stage"] = stage
            max_tokens = settings.get("max_tokens", 12)
            world = CodeWorld(stage, max_tokens=max_tokens, evaluator=ProgramEvaluator(
                reward=RewardConfig(**run_config.get("reward", {})), max_program_length=max_tokens,
                max_steps=settings.get("max_steps", 64), max_stack=settings.get("max_stack", 32),
                max_integer_bits=settings.get("max_integer_bits", 256),
            ))
            template = FlyCore(run_config, graph=graph, observation_size=world.observation_size,
                               actions=world.actions, input_neurons=input_neurons,
                               action_neurons=action_neurons, seed=seed)
            duration = run_config.get("training", {}).get("duration_ms", 20.0)
            mask = run_config.get("training", {}).get("mask_actions", False)
            batch_size = run_config.get("training", {}).get("batch_size", 1)
            for condition in conditions:
                agent_config = copy.deepcopy(run_config)
                if condition == "uniform":
                    agent_config.setdefault("decoder", {})["mode"] = "uniform"
                graph_kind = condition if condition in ("shuffled", "random") else "original"
                agent = FlyCore(agent_config, graph=baseline_graph(template.graph, graph_kind, seed=seed),
                                observation_size=world.observation_size, actions=world.actions,
                                input_neurons=template.input_ids, action_neurons=template.action_ids, seed=seed)
                if condition in ("frozen", "uniform"):
                    agent.learning_enabled = False
                folder = output / f"stage-{stage}" / f"seed-{seed}" / condition
                evaluation_args = dict(seed=seed + 1000000, duration_ms=duration, mask_actions=mask)
                before = evaluate_policy(agent, world, eval_episodes, **evaluation_args)
                records = train(agent, world, episodes, duration_ms=duration, mask_actions=mask,
                                max_actions=max_tokens, telemetry_path=folder / "metrics.jsonl",
                                batch_size=batch_size)
                after = evaluate_policy(agent, world, eval_episodes, **evaluation_args)
                success_episodes = [r["episode"] for r in records if r["success"]]
                record = dict(stage=stage, seed=seed, condition=condition, graph_source=graph_source,
                              training_episodes=episodes, syntax_mask=mask,
                              batch_size=batch_size,
                              optimizer_steps=(sum(r.get("optimizer_step_applied", True) for r in records)
                                               if agent.readout is not None and agent.learning_enabled else 0),
                              first_training_success=success_episodes[0] if success_episodes else None,
                              training_success_rate=len(success_episodes) / episodes,
                              before=before, after=after,
                              success_rate_gain=after["success_rate"] - before["success_rate"])
                agent.save_checkpoint(folder / "last.npz")
                (folder / "config.yaml").write_text(yaml.safe_dump(agent_config), encoding="utf-8")
                (folder / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
                runs.append(record)
                print(f"stage={stage} seed={seed} {condition}: "
                      f"{before['success_rate']:.3f} -> {after['success_rate']:.3f}", flush=True)
    report = summarize_runs(runs, stages=stages, seeds=seeds, conditions=conditions,
                            episodes=episodes, eval_episodes=eval_episodes)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def summarize_runs(runs, *, stages, seeds, conditions, episodes, eval_episodes):
    """Aggregate complete matched runs, including runs recovered after interruption."""
    expected = {(stage, seed, condition) for stage in stages for seed in seeds for condition in conditions}
    actual = [(r["stage"], r["seed"], r["condition"]) for r in runs]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("report requires every requested condition exactly once")
    if any(r["training_episodes"] != episodes or r["before"]["episodes"] != eval_episodes
           or r["after"]["episodes"] != eval_episodes for r in runs):
        raise ValueError("report episode budgets do not match")
    aggregate = []
    for stage in stages:
        for condition in conditions:
            subset = [r for r in runs if r["stage"] == stage and r["condition"] == condition]
            rates = [r["after"]["success_rate"] for r in subset]
            aggregate.append(dict(stage=stage, condition=condition, seeds=list(seeds),
                                  mean_success_before=float(np.mean([r["before"]["success_rate"] for r in subset])),
                                  mean_success_after=float(np.mean(rates)),
                                  std_success_after=float(np.std(rates)),
                                  min_success_after=min(rates), max_success_after=max(rates),
                                  mean_hidden_accuracy_after=float(np.mean([
                                      r["after"]["hidden_test_accuracy"] for r in subset]))))
    return dict(training_episodes=episodes, evaluation_episodes=eval_episodes, runs=runs, aggregate=aggregate)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/readout.yaml")
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3], choices=range(4))
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 23])
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--conditions", nargs="+", default=["original", "frozen", "uniform"],
                        choices=["original", "frozen", "uniform", "shuffled", "random"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--subgraph", type=Path,
                        help="YAML subgraph config projecting a connectome archive (see flycore/subgraph.py)")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    output = args.output or Path("data/runs") / datetime.now().strftime("learning-%Y%m%d-%H%M%S-%f")
    graph_args = {}
    if args.subgraph:
        spec = load_subgraph_spec(args.subgraph)
        graph, projection = build_subgraph(spec)
        graph_args = dict(graph=graph, input_neurons=spec["input_neurons"], action_neurons=spec["action_neurons"],
                          graph_source=str(spec["archive"]), projection=projection)
    return benchmark(config, stages=args.stages, seeds=args.seeds, episodes=args.episodes,
                     eval_episodes=args.eval_episodes, output=output, conditions=args.conditions, **graph_args)


if __name__ == "__main__":
    main()
