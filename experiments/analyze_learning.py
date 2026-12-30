"""Describe discovery and consolidation from complete benchmark trajectories.

Training windows describe a changing policy. They are not evaluations of a
single checkpoint, and a lucky correct program is not evidence of mastery.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path


def analyze_trajectory(records, *, final_success_rate, window=100, threshold=0.8):
    if type(window) is not int or window <= 0 or not 0 < threshold <= 1:
        raise ValueError("invalid window or threshold")
    if not math.isfinite(final_success_rate) or not 0 <= final_success_rate <= 1:
        raise ValueError("invalid final success rate")
    if len(records) < window:
        raise ValueError("trajectory is shorter than the full window")
    if any(type(r.get("episode")) is not int or r["episode"] != i
           or type(r.get("success")) is not bool for i, r in enumerate(records, 1)):
        raise ValueError("trajectory must contain ordered episodes 1..N and boolean success")
    successes = [r["success"] for r in records]
    hits = [i for i, hit in enumerate(successes, 1) if hit]
    count = sum(successes[:window])
    rates = [count / window]
    for i in range(window, len(successes)):
        count += successes[i] - successes[i - window]
        rates.append(count / window)
    first_threshold = next((i + window for i, rate in enumerate(rates) if rate >= threshold), None)
    failure_streak = longest_failure = 0
    if hits:
        for hit in successes[hits[0]:]:
            failure_streak = 0 if hit else failure_streak + 1
            longest_failure = max(longest_failure, failure_streak)
    if not hits:
        category = "never_discovered"
    elif first_threshold is None:
        category = "discovered_below_window_threshold"
    elif final_success_rate < threshold:
        category = "reached_window_threshold_but_weak_final_policy"
    else:
        category = "reached_window_threshold_and_strong_final_policy"
    return dict(episodes=len(records), success_count=len(hits),
                first_success=hits[0] if hits else None, last_success=hits[-1] if hits else None,
                best_window_success_rate=max(rates), last_window_success_rate=rates[-1],
                first_threshold_window_end=first_threshold,
                longest_failure_streak_after_discovery=longest_failure if hits else None,
                final_policy_success_rate=final_success_rate, category=category)


def analyze_benchmarks(roots, *, window=100, threshold=0.8):
    runs = []
    seen = set()
    for root in map(Path, roots):
        report = json.loads((root / "report.json").read_text(encoding="utf-8"))
        for run in report["runs"]:
            key = (str(root.resolve()), run["stage"], run["seed"], run["condition"])
            if key in seen:
                raise ValueError("duplicate run in analysis")
            seen.add(key)
            path = root / f"stage-{run['stage']}" / f"seed-{run['seed']}" / run["condition"] / "metrics.jsonl"
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if len(records) != run["training_episodes"] or len(records) != report["training_episodes"]:
                raise ValueError(f"incomplete trajectory: {path}")
            result = analyze_trajectory(records, final_success_rate=run["after"]["success_rate"],
                                        window=window, threshold=threshold)
            if result["first_success"] != run["first_training_success"] or not math.isclose(
                    result["success_count"] / len(records), run["training_success_rate"]):
                raise ValueError(f"trajectory disagrees with summary: {path}")
            runs.append(dict(experiment=root.name, stage=run["stage"], seed=run["seed"],
                             condition=run["condition"], graph_source=run["graph_source"],
                             metrics_path=path.as_posix(), **result))
    return dict(window=window, threshold=threshold,
                interpretation="Descriptive training windows; weak final policy alone does not prove forgetting.",
                category_counts=dict(Counter(r["category"] for r in runs)), runs=runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = analyze_benchmarks(args.roots, window=args.window, threshold=args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps(report["category_counts"], indent=2))
    return report


if __name__ == "__main__":
    main()
