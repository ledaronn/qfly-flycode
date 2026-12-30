"""Replay one identical sampled episode with and without a policy-change bound."""

import argparse
import copy
import json
from pathlib import Path

import yaml

from flycore import FlyCore
from flycore.training import run_episode, train
from worlds import CodeWorld
from worlds.evaluator import ProgramEvaluator, RewardConfig
from .evaluation import evaluate_policy


def probe(config, *, seed, completed_episodes, max_policy_kl, eval_episodes, output):
    if config.get("decoder", {}).get("mode") != "policy" or config.get("readout", {}).get("max_policy_kl") is not None:
        raise ValueError("probe requires an unconstrained policy readout as the starting configuration")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    settings = config["world"]
    world = CodeWorld(settings["curriculum_stage"], max_tokens=settings["max_tokens"], evaluator=ProgramEvaluator(
        reward=RewardConfig(**config.get("reward", {})), max_program_length=settings["max_tokens"],
        max_steps=settings["max_steps"], max_stack=settings["max_stack"],
        max_integer_bits=settings["max_integer_bits"]))
    template = FlyCore(config, observation_size=world.observation_size, actions=world.actions, seed=seed)
    agent = FlyCore(config, graph=template.graph, observation_size=world.observation_size,
                    actions=world.actions, seed=seed)
    run_options = dict(duration_ms=config["training"]["duration_ms"],
                       mask_actions=config["training"]["mask_actions"], max_actions=world.max_tokens)
    train(agent, world, completed_episodes, **run_options)
    evaluation_options = {key: value for key, value in run_options.items() if key != "max_actions"}
    evaluation_options["seed"] = seed + 1000000
    before = evaluate_policy(agent, world, eval_episodes, **evaluation_options)
    agent.save_checkpoint(output / "before.npz")
    results = {}
    sampled = []
    for name, limit in (("baseline", None), ("constrained", max_policy_kl)):
        candidate = copy.deepcopy(agent)
        candidate.readout.max_policy_kl = limit
        if limit is not None:
            candidate.config["readout"]["max_policy_kl"] = limit
        result = run_episode(candidate, world, **run_options)
        sampled.append((result.actions, result.reward))
        results[name] = dict(program=result.actions, reward=result.reward,
                             learning_metrics=candidate.last_learning_metrics,
                             after=evaluate_policy(candidate, world, eval_episodes, **evaluation_options))
        candidate.save_checkpoint(output / f"{name}.npz")
        (output / f"{name}.yaml").write_text(yaml.safe_dump(candidate.config), encoding="utf-8")
    if sampled[0] != sampled[1]:
        raise RuntimeError("probe trajectories differ before the update")
    report = dict(seed=seed, completed_episodes=completed_episodes, evaluation_episodes=eval_episodes,
                  max_policy_kl=max_policy_kl, before=before, results=results)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/increment.yaml")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--completed-episodes", type=int, default=2999)
    parser.add_argument("--max-policy-kl", type=float, default=0.01)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return probe(yaml.safe_load(args.config.read_text(encoding="utf-8")), seed=args.seed,
                 completed_episodes=args.completed_episodes, max_policy_kl=args.max_policy_kl,
                 eval_episodes=args.eval_episodes, output=args.output)


if __name__ == "__main__":
    main()
