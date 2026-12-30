"""Run with: python -m experiments.train_flylang --stage 2 --episodes 100 --seed 7."""

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path

import yaml

from flycore import FlyCore
from flycore.baselines import baseline_graph
from flycore.connectome import load_connectome_csv
from flycore.subgraph import build_subgraph, load_subgraph_spec
from flycore.training import train
from worlds import CodeWorld
from worlds.evaluator import ProgramEvaluator, RewardConfig
from .evaluation import evaluate_policy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/default.yaml")
    parser.add_argument("--stage", type=int, choices=range(4))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=0,
                        help="Sample policy before/after training on isolated copies (0 disables)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--compare-baselines", action="store_true")
    parser.add_argument("--connectome", type=Path, help="CSV graph with src,dst,weight,sign columns")
    parser.add_argument("--subgraph", type=Path,
                        help="YAML subgraph config projecting a connectome archive (see flycore/subgraph.py)")
    parser.add_argument("--input-neurons", help="Comma-separated positive then negative channel neuron IDs")
    parser.add_argument("--action-neurons", help="Comma-separated neuron IDs in FlyLang ACTIONS order")
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.eval_episodes < 0:
        parser.error("--eval-episodes must be nonnegative")
    if args.resume and args.compare_baselines:
        parser.error("--resume cannot be used with --compare-baselines")
    if (args.input_neurons or args.action_neurons) and not args.connectome:
        parser.error("neuron mappings require --connectome")
    if args.subgraph and (args.connectome or args.input_neurons or args.action_neurons):
        parser.error("--subgraph declares its own graph and neuron mappings; do not combine with --connectome")
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    config = copy.deepcopy(config)
    world_config = config.setdefault("world", {})
    if args.stage is not None:
        world_config["curriculum_stage"] = args.stage
    stage = world_config.get("curriculum_stage", 0)
    max_tokens = world_config.get("max_tokens", 12)
    evaluator = ProgramEvaluator(
        reward=RewardConfig(**config.get("reward", {})),
        max_steps=world_config.get("max_steps", 64), max_program_length=max_tokens,
        max_stack=world_config.get("max_stack", 32),
        max_integer_bits=world_config.get("max_integer_bits", 256),
    )
    world = CodeWorld(stage, max_tokens=max_tokens, evaluator=evaluator)
    graph = load_connectome_csv(args.connectome) if args.connectome else None
    input_ids = [int(i) for i in args.input_neurons.split(",")] if args.input_neurons else None
    action_ids = [int(i) for i in args.action_neurons.split(",")] if args.action_neurons else None
    graph_source, projection = str(args.connectome) if args.connectome else "synthetic_demo", None
    if args.subgraph:
        spec = load_subgraph_spec(args.subgraph)
        graph, projection = build_subgraph(spec)
        input_ids, action_ids = spec["input_neurons"], spec["action_neurons"]
        graph_source = str(spec["archive"])
    template = FlyCore(config, graph=graph, observation_size=world.observation_size,
                       actions=world.actions, input_neurons=input_ids, action_neurons=action_ids, seed=args.seed)
    output = args.output or Path("data/runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    kinds = ("original", "shuffled", "random", "frozen") if args.compare_baselines else ("original",)
    if projection is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / "graph_projection.json").write_text(json.dumps(projection, indent=2), encoding="utf-8")
    summaries = {}
    for kind in kinds:
        folder = output / kind
        if (folder / "metrics.jsonl").exists() and not args.resume:
            raise FileExistsError(f"run already exists: {folder}; choose another --output")
        candidate = baseline_graph(template.graph, "original" if kind == "frozen" else kind, seed=args.seed)
        agent = FlyCore(config, graph=candidate, observation_size=world.observation_size,
                        actions=world.actions, input_neurons=template.input_ids,
                        action_neurons=template.action_ids, seed=args.seed)
        if args.resume:
            agent.load_checkpoint(args.resume)
        if kind == "frozen":
            agent.learning_enabled = False
        training_settings = config.get("training", {})
        duration = training_settings.get("duration_ms", 20.0)
        mask = training_settings.get("mask_actions", False)
        evaluation_args = dict(seed=args.seed + 1000000, duration_ms=duration, mask_actions=mask)
        before = evaluate_policy(agent, world, args.eval_episodes, **evaluation_args) if args.eval_episodes else None
        records = train(agent, world, args.episodes,
                        duration_ms=duration, mask_actions=mask,
                        telemetry_path=folder / "metrics.jsonl", max_actions=max_tokens,
                        batch_size=training_settings.get("batch_size", 1))
        best = max(records, key=lambda r: r["reward"])
        hidden = evaluator.evaluate(best["actions"], world.task, hidden=True)
        summary = dict(
            baseline=kind, graph_source=graph_source, graph_projection=projection,
            seed=args.seed, stage=stage, episodes_this_run=len(records),
            episodes_completed=agent.episodes_completed,
            mean_reward=sum(r["reward"] for r in records) / len(records),
            success_rate=sum(r["success"] for r in records) / len(records),
            validity_rate=sum(r["valid"] for r in records) / len(records),
            best_program=best["actions"], best_reward=best["reward"],
            best_program_hidden_accuracy=hidden.pass_fraction,
        )
        if args.eval_episodes:
            summary["policy_before"] = before
            summary["policy_after"] = evaluate_policy(agent, world, args.eval_episodes, **evaluation_args)
        agent.save_checkpoint(folder / "last.npz")
        (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        summaries[kind] = summary
    print(json.dumps(summaries, indent=2))
    return summaries


if __name__ == "__main__":
    main()
