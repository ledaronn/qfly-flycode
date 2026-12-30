import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix
import yaml

from experiments.calibrate_connectome import finalize_calibration, probe, stability_validation
from experiments.real_connectome_pilot import preflight_allowed, run_pilot
from flycore.flylang import FlyLangVM
from flycore.population import PopulationCore
from flycore.readout import RewardReadout
from experiments.diagnose_readout import feature_effect


def agent():
    ids = np.arange(80, dtype=np.int64)
    populations = dict(observation_size=8,
                       input_populations={f"channel-{i}": [2*i, 2*i+1] for i in range(16)},
                       output_populations={token: [32+2*i, 33+2*i] for i, token in enumerate(FlyLangVM.ACTIONS)})
    source = np.arange(32)
    target = 32 + (source % 16)
    circuit = dict(neuron_ids=ids, source=source, target=target, synapses=np.full(len(source), 500))
    return PopulationCore(circuit, populations, ["acetylcholine"] * len(ids), signs={"acetylcholine": 1}, scale=1, input_current=500)


def test_probe_rates_and_silence_are_consistent_and_do_not_learn():
    candidate = agent()
    before = candidate.base_matrix.data.copy()
    result = probe(candidate, np.ones(8), on_ticks=60, off_ticks=30)
    assert len(result["spike_count_over_time"]) == 90
    assert result["fraction_firing"] + result["silent_fraction"] == pytest.approx(1)
    assert result["noninput_fraction_firing"] > 0
    assert result["active_output_populations"] == 8
    assert result["off_tail_mean_spikes_per_tick"] == 0
    assert result["mean_firing_rate_hz"] >= result["median_firing_rate_hz"] >= 0
    np.testing.assert_array_equal(candidate.base_matrix.data, before)
    assert candidate.readout.updates == candidate.episodes_completed == 0
    assert not candidate.readout.weights.any()


def test_silent_or_cut_graph_cannot_pass_propagation():
    candidate = agent()
    candidate.base_matrix.data.fill(0)
    result = probe(candidate, np.ones(8))
    assert result["fraction_firing"] > 0
    assert result["noninput_fraction_firing"] == 0
    assert not result["propagates_to_output"]
    silent = probe(candidate, np.zeros(8))
    assert silent["silent_fraction"] == 1
    assert silent["mean_firing_rate_hz"] == 0


def test_pilot_gate_skips_all_training_without_loading_graph(tmp_path):
    config = dict(training_enabled=False, seeds=[7, 11, 23])
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps(dict(training_approved=False)))
    result = run_pilot(config_path, calibration_path, tmp_path / "pilot")
    assert result["status"] == "skipped_stability_gate"
    assert result["training_episodes"] == 0
    assert not list((tmp_path / "pilot").rglob("metrics.jsonl"))


def test_pilot_rejects_post_calibration_parameter_changes(tmp_path):
    config = dict(training_enabled=True, candidate="A", policy="conservative", transform="linear", scale=2)
    calibration = dict(training_approved=True, recommendation=dict(config, scale=1))
    cp, rp = tmp_path / "config.yaml", tmp_path / "report.json"
    cp.write_text(yaml.safe_dump(config)); rp.write_text(json.dumps(calibration))
    with pytest.raises(ValueError, match="differ"):
        run_pilot(cp, rp, tmp_path / "pilot")


@pytest.mark.parametrize("condition,expected", [("original", False), ("frozen", False), ("shuffled", True)])
def test_negative_control_may_lose_selectivity_but_must_remain_numerically_safe(condition, expected):
    assert preflight_allowed(dict(numerically_safe=True, responsive=False), condition) == expected
    assert not preflight_allowed(dict(numerically_safe=False, responsive=True), condition)


def test_calibration_tries_next_screened_candidate_when_top_candidate_fails(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import experiments.calibrate_connectome as module
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    metric = dict(safe_dynamics=True, active_output_populations=8, noninput_fraction_firing=0.1,
                  off_tail_mean_spikes_per_tick=0.0, fraction_firing=0.1, mean_firing_rate_hz=1,
                  median_firing_rate_hz=0, silent_fraction=0.9, saturated_fraction=0, voltage_min=-70)
    rows = [dict(candidate=name, policy="conservative", transform="log", scale=1, passes_screen=True,
                 levels={level: dict(metric) for level in ("low", "medium", "high")}) for name in ("A", "B")]
    monkeypatch.setattr(module, "load_candidate", lambda folder: (folder.name, {}, []))
    monkeypatch.setattr(module, "PopulationCore", lambda circuit, *args, **kwargs: SimpleNamespace(name=circuit))
    monkeypatch.setattr(module, "stability_validation", lambda candidate: dict(passed=candidate.name == "B",
                        repeatable=True, distinct_input_response_l2=1 if candidate.name == "B" else 0))
    monkeypatch.setattr(module, "probe", lambda *args, **kwargs: dict(metric))
    result = finalize_calibration(rows, {}, tmp_path, tmp_path / "calibration.json")
    assert result["recommendation"]["candidate"] == "B"
    assert result["training_approved"]
    assert [item["stability"]["passed"] for item in result["validation_attempts"]] == [False, True]


def test_feature_intervention_preserves_bias_and_mask_and_does_not_train():
    readout = RewardReadout(2, 3)
    readout.weights[:, -1] = [1, 2, 100]
    before = readout.weights.copy()
    effect = feature_effect(readout, np.array([0.2, 0.8]), np.array([True, True, False]))
    assert effect["total_variation"] == 0
    assert not effect["greedy_changed"]
    np.testing.assert_array_equal(readout.weights, before)
    assert readout.updates == 0


def test_feature_intervention_detects_activity_dependent_decisions():
    readout = RewardReadout(2, 2)
    readout.weights[1, 0] = 10
    effect = feature_effect(readout, np.array([1.0, 0]), np.array([True, True]))
    assert effect["total_variation"] > 0.49
    assert effect["greedy_changed"]
