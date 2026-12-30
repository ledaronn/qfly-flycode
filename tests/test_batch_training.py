import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from flycore import FlyCore
from flycore.readout import RewardReadout
from flycore.training import EpisodeResult, train
from worlds import CodeWorld
from experiments.benchmark_learning import benchmark


def make_agent():
    world = CodeWorld(3, max_tokens=8)
    config = dict(decoder=dict(mode="policy"), plasticity=dict(learning_rate=0),
                  readout=dict(warmup_updates=9, warmup_entropy_bonus=0.1, entropy_bonus=0.03))
    return FlyCore(config, observation_size=world.observation_size, actions=world.actions, seed=7), world


def test_batch_averages_reward_weighted_gradients_before_clipping(monkeypatch):
    readout = RewardReadout(1, 2, entropy_bonus=0, baseline_rate=0.5, max_gradient_norm=3)
    readout.baseline = 0.25
    agent = SimpleNamespace(readout=readout, rule=SimpleNamespace(learning_rate=0), learning_enabled=True)
    episodes = iter([(1, 1.25, 20), (2, -0.75, 16)])

    def collect(*args, **kwargs):
        number, reward, trace = next(episodes)
        assert not readout.weights.any()  # All rollouts use the same policy.
        assert readout.baseline == 0.25
        readout.reset()
        readout.eligibility[0, 0] = trace
        readout.decisions = 1
        return EpisodeResult(number, ("A",), reward, 1, 1, 1)

    monkeypatch.setattr("flycore.batch_training.run_episode", collect)
    records = train(agent, SimpleNamespace(), 2, batch_size=2)
    # mean(+1*20, -1*16) = 2; clipping separately would incorrectly yield 0.
    assert readout.weights[0, 0] == pytest.approx(0.2)
    assert readout.baseline == pytest.approx(0)
    assert readout.updates == 2
    assert [r["optimizer_step_applied"] for r in records] == [False, True]
    assert records[-1]["batch_gradient_norm"] == 2


def test_checkpoint_continuation_at_batch_boundary_and_episode_warmup(tmp_path):
    agent, world = make_agent()
    uninterrupted = copy.deepcopy(agent)
    kwargs = dict(batch_size=4, duration_ms=4, mask_actions=True)
    expected = train(uninterrupted, copy.deepcopy(world), 16, **kwargs)
    first = train(agent, world, 8, **kwargs)
    agent.save_checkpoint(tmp_path / "batch.npz")
    restored, restored_world = make_agent()
    restored.load_checkpoint(tmp_path / "batch.npz")
    tail = train(restored, restored_world, 8, telemetry_path=tmp_path / "metrics.jsonl", **kwargs)
    assert first + tail == expected
    assert [r["entropy_bonus"] for r in expected] == [0.1] * 9 + [0.03] * 7
    np.testing.assert_array_equal(restored.readout.weights, uninterrupted.readout.weights)
    np.testing.assert_array_equal(restored.weights, make_agent()[0].weights)
    assert restored.readout.baseline == uninterrupted.readout.baseline
    assert restored.readout.updates == restored.episodes_completed == 16
    assert sum(r["optimizer_step_applied"] for r in expected) == 4
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 8
    assert json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[-1])["optimizer_step_applied"]


def test_partial_batch_of_one_matches_the_standard_update():
    agent, world = make_agent()
    reference = copy.deepcopy(agent)
    kwargs = dict(duration_ms=4, mask_actions=True)
    records = train(agent, world, 5, batch_size=4, **kwargs)
    train(reference, copy.deepcopy(world), 4, batch_size=4, **kwargs)
    train(reference, copy.deepcopy(world), 1, **kwargs)
    np.testing.assert_array_equal(agent.readout.weights, reference.readout.weights)
    assert agent.readout.baseline == reference.readout.baseline
    assert [r["batch_size"] for r in records] == [4, 4, 4, 4, 1]
    assert sum(r["optimizer_step_applied"] for r in records) == 2


@pytest.mark.parametrize("kind", ["graph_learning", "constrained", "spikes"])
def test_batch_rejects_unsupported_learning_before_mutation(kind):
    agent, world = make_agent()
    if kind == "graph_learning":
        agent.rule.learning_rate = 0.1
    elif kind == "constrained":
        agent.readout.max_policy_kl = 0.01
    else:
        agent.readout = None
    with pytest.raises(ValueError, match="requires"):
        train(agent, world, 4, batch_size=4)
    assert agent.episodes_completed == 0


def test_frozen_controls_do_not_learn_with_batch_option():
    agent, world = make_agent()
    agent.learning_enabled = False
    reference = copy.deepcopy(agent)
    records = train(agent, world, 4, batch_size=4)
    assert records == train(reference, copy.deepcopy(world), 4)
    assert agent.readout.updates == 0
    assert not agent.readout.weights.any()


def test_benchmark_records_actual_optimizer_budget_and_controls(tmp_path):
    agent, _ = make_agent()
    config = copy.deepcopy(agent.config)
    config["training"] = dict(batch_size=2, duration_ms=4, mask_actions=True)
    config["world"] = dict(max_tokens=8)
    report = benchmark(config, stages=[3], seeds=[7], episodes=3, eval_episodes=2,
                       output=tmp_path / "benchmark")
    assert [r["optimizer_steps"] for r in report["runs"]] == [2, 0, 0]
    assert all(r["batch_size"] == 2 and r["training_episodes"] == 3 for r in report["runs"])
    assert all(r["after"]["episodes"] == 2 for r in report["runs"])
