"""Matched-budget increment comparison with reward/optimizer ablations."""

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path

import yaml

from .benchmark_learning import benchmark


def experiment_variants(baseline, candidate):
    """Only reward/readout settings may differ; graph, inputs and budgets match."""
    baseline, candidate = copy.deepcopy(baseline), copy.deepcopy(candidate)
    for config in (baseline, candidate):
        config.setdefault("world", {})["curriculum_stage"] = 3
        if config.get("decoder", {}).get("mode") != "policy":
            raise ValueError("increment comparison requires policy decoders")
    common = lambda config: {k: v for k, v in config.items() if k not in ("reward", "readout")}
    if common(baseline) != common(candidate):
        raise ValueError("candidate may differ only in reward/readout settings")
    shaping = copy.deepcopy(baseline)
    shaping["reward"] = copy.deepcopy(candidate.get("reward", {}))
    optimizer = copy.deepcopy(baseline)
    optimizer["readout"] = copy.deepcopy(candidate.get("readout", {}))
    return dict(baseline=baseline, shaping_only=shaping, optimizer_only=optimizer, combined=candidate)


def compare(baseline, candidate, *, seeds, episodes, eval_episodes, output):
    variants = experiment_variants(baseline, candidate)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    comparison = dict(seeds=list(seeds), training_episodes=episodes, evaluation_episodes=eval_episodes,
                      variants={})
    for name, config in variants.items():
        print(f"variant={name}", flush=True)
        conditions = ("original", "frozen", "uniform") if name == "combined" else ("original",)
        report = benchmark(config, stages=[3], seeds=seeds, episodes=episodes,
                           eval_episodes=eval_episodes, output=output / name, conditions=conditions)
        comparison["variants"][name] = report["aggregate"]
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    configs = Path(__file__).resolve().parents[1] / "configs"
    parser.add_argument("--baseline-config", type=Path, default=configs / "readout.yaml")
    parser.add_argument("--candidate-config", type=Path, default=configs / "increment.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 23])
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    baseline = yaml.safe_load(args.baseline_config.read_text(encoding="utf-8")) or {}
    candidate = yaml.safe_load(args.candidate_config.read_text(encoding="utf-8")) or {}
    output = args.output or Path("data/runs") / datetime.now().strftime("increment-%Y%m%d-%H%M%S-%f")
    return compare(baseline, candidate, seeds=args.seeds, episodes=args.episodes,
                   eval_episodes=args.eval_episodes, output=output)


if __name__ == "__main__":
    main()
