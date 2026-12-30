import copy

import pytest

from experiments.compare_increment import compare, experiment_variants
from experiments.benchmark_learning import summarize_runs


def settings():
    baseline = {"decoder": {"mode": "policy"}, "readout": {"entropy_bonus": 0.01},
                "plasticity": {"learning_rate": 0}, "training": {"duration_ms": 4, "mask_actions": True},
                "world": {"curriculum_stage": 2, "max_tokens": 5}}
    candidate = copy.deepcopy(baseline)
    candidate["world"]["curriculum_stage"] = 3
    candidate["reward"] = {"per_test_fraction": 0.15, "output_proximity": 0.7}
    candidate["readout"] = {"entropy_bonus": 0.03, "warmup_updates": 1, "warmup_entropy_bonus": 0.1}
    return baseline, candidate


def test_ablations_change_only_intended_components_without_mutating_sources():
    baseline, candidate = settings()
    before = copy.deepcopy((baseline, candidate))
    variants = experiment_variants(baseline, candidate)
    assert variants["shaping_only"]["readout"] == baseline["readout"]
    assert variants["shaping_only"]["reward"] == candidate["reward"]
    assert "reward" not in variants["optimizer_only"]
    assert variants["optimizer_only"]["readout"] == candidate["readout"]
    assert all(c["world"]["curriculum_stage"] == 3 for c in variants.values())
    variants["combined"]["readout"]["entropy_bonus"] = 99
    assert (baseline, candidate) == before


def test_comparison_rejects_unmatched_simulation_budgets():
    baseline, candidate = settings()
    candidate["training"]["duration_ms"] = 8
    with pytest.raises(ValueError, match="only"):
        experiment_variants(baseline, candidate)


def test_comparison_saves_all_ablations_and_controls(tmp_path, capsys):
    baseline, candidate = settings()
    report = compare(baseline, candidate, seeds=[5], episodes=2, eval_episodes=2,
                     output=tmp_path / "comparison")
    assert set(report["variants"]) == {"baseline", "shaping_only", "optimizer_only", "combined"}
    assert len(report["variants"]["combined"]) == 3
    for variant in report["variants"]:
        assert (tmp_path / "comparison" / variant / "report.json").is_file()
    assert (tmp_path / "comparison" / "comparison.json").is_file()


@pytest.mark.parametrize("problem", ["missing", "duplicate", "wrong_seed", "training_budget", "evaluation_budget"])
def test_aggregation_rejects_incomplete_or_mismatched_measurements(problem):
    record = dict(stage=3, seed=7, condition="original", training_episodes=3000,
                  before=dict(episodes=100, success_rate=0),
                  after=dict(episodes=100, success_rate=0.5, hidden_test_accuracy=0.5))
    records = [record]
    if problem == "missing":
        records = []
    elif problem == "duplicate":
        records.append(copy.deepcopy(record))
    elif problem == "wrong_seed":
        record["seed"] = 11
    elif problem == "training_budget":
        record["training_episodes"] = 1000
    else:
        record["after"]["episodes"] = 50
    with pytest.raises(ValueError):
        summarize_runs(records, stages=[3], seeds=[7], conditions=["original"],
                       episodes=3000, eval_episodes=100)
