import json

import pytest

from experiments.analyze_learning import analyze_benchmarks, analyze_trajectory


def trajectory(hits):
    return [dict(episode=i, success=bool(hit)) for i, hit in enumerate(hits, 1)]


def test_discovery_is_not_consolidation_or_forgetting():
    result = analyze_trajectory(trajectory([0, 1, 0, 0, 0, 0, 0]), final_success_rate=0, window=3)
    assert result["category"] == "discovered_below_window_threshold"
    assert result["first_success"] == result["last_success"] == 2
    assert result["longest_failure_streak_after_discovery"] == 5
    assert result["best_window_success_rate"] == pytest.approx(1 / 3)
    assert result["last_window_success_rate"] == 0
    assert result["first_threshold_window_end"] is None


def test_window_and_final_checkpoint_are_separate_measurements():
    records = trajectory([0, 1, 1, 1, 0, 0, 0])
    result = analyze_trajectory(records, final_success_rate=0.2, window=3)
    assert result["first_threshold_window_end"] == 4
    assert result["category"] == "reached_window_threshold_but_weak_final_policy"
    strong = analyze_trajectory(records, final_success_rate=0.9, window=3)
    assert strong["category"] == "reached_window_threshold_and_strong_final_policy"
    never = analyze_trajectory(trajectory([0] * 3), final_success_rate=0, window=3)
    assert never["category"] == "never_discovered"
    assert never["first_success"] is None
    assert never["longest_failure_streak_after_discovery"] is None


@pytest.mark.parametrize("records", [trajectory([0]), trajectory([0, 1])[::-1],
                                     [dict(episode=1, success=1), dict(episode=2, success=False)]])
def test_rejects_incomplete_or_malformed_trajectories(records):
    with pytest.raises(ValueError):
        analyze_trajectory(records, final_success_rate=0, window=2)


def test_report_must_match_trajectory_and_not_duplicate_runs(tmp_path):
    folder = tmp_path / "stage-3/seed-7/original"
    folder.mkdir(parents=True)
    (folder / "metrics.jsonl").write_text("\n".join(map(json.dumps, trajectory([0, 1, 0]))))
    run = dict(stage=3, seed=7, condition="original", training_episodes=3,
               first_training_success=2, training_success_rate=1/3,
               graph_source="synthetic_demo", after=dict(success_rate=0))
    path = tmp_path / "report.json"
    path.write_text(json.dumps(dict(training_episodes=3, runs=[run])))
    assert len(analyze_benchmarks([tmp_path], window=3)["runs"]) == 1
    with pytest.raises(ValueError, match="duplicate"):
        analyze_benchmarks([tmp_path, tmp_path], window=3)
    run["first_training_success"] = 1
    path.write_text(json.dumps(dict(training_episodes=3, runs=[run])))
    with pytest.raises(ValueError, match="disagrees"):
        analyze_benchmarks([tmp_path], window=3)
