import copy
import json

import numpy as np
import pytest

from experiments.benchmark_learning import benchmark
from experiments.evaluation import evaluate_policy
from flycore import FlyCore
from flycore.readout import RewardReadout
from flycore.training import run_episode, train
from worlds import CodeWorld


def policy_agent(world, seed=7):
    config = {"decoder": {"mode": "policy"}, "plasticity": {"learning_rate": 0.0},
              "readout": {"learning_rate": 0.1, "entropy_bonus": 0.01}}
    return FlyCore(config, observation_size=world.observation_size, actions=world.actions, seed=seed)


def test_policy_and_entropy_gradients_match_finite_differences():
    policy = RewardReadout(2, 3, temperature=0.7)
    policy.weights[:] = [[0.1, 0.3, -0.2], [-0.2, 0.1, 0.4], [0.7, 0.2, 0.1]]
    activity, mask = np.array([0.2, 0.8]), np.array([True, False, True])
    selected = policy.select(activity, np.random.default_rng(3), mask=mask)
    gradient, entropy_gradient = np.zeros_like(policy.weights), np.zeros_like(policy.weights)

    def objectives():
        _, p = policy.distribution(activity, mask)
        return np.log(p[selected]), -sum(p[p > 0] * np.log(p[p > 0]))

    for index in np.ndindex(policy.weights.shape):
        previous = policy.weights[index]
        policy.weights[index] = previous + 1e-6
        plus = objectives()
        policy.weights[index] = previous - 1e-6
        minus = objectives()
        policy.weights[index] = previous
        gradient[index] = (plus[0] - minus[0]) / 2e-6
        entropy_gradient[index] = (plus[1] - minus[1]) / 2e-6
    np.testing.assert_allclose(policy.eligibility, gradient, atol=1e-8)
    np.testing.assert_allclose(policy.entropy_gradient, entropy_gradient, atol=1e-8)
    assert not policy.eligibility[1].any()


@pytest.mark.parametrize("reward,direction", [(1, 1), (-1, -1)])
def test_reward_credits_selected_action_and_consumes_trace(reward, direction):
    policy = RewardReadout(2, 3, entropy_bonus=0)
    activity = [1.0, 0.5]
    selected = policy.select(activity, np.random.default_rng(5))
    before = policy.distribution(activity)[1][selected]
    metrics = policy.update(reward)
    after = policy.distribution(activity)[1][selected]
    assert direction * (after - before) > 0
    assert metrics["advantage"] == reward
    assert policy.updates == 1 and policy.decisions == 0
    with pytest.raises(RuntimeError):
        policy.update(reward)


def test_running_baseline_uses_whole_episode_return_once():
    world = CodeWorld(stage=2, max_tokens=6)
    agent = policy_agent(world)
    records = train(agent, world, 10, mask_actions=True, duration_ms=4)
    baseline = 0.0
    for record in records:
        assert record["advantage"] == pytest.approx(record["reward"] - baseline)
        baseline += 0.05 * (record["reward"] - baseline)
    assert agent.readout.updates == 10
    assert agent.readout.baseline == pytest.approx(baseline)
    assert agent.last_learning_metrics["policy_entropy"] >= 0


def test_mask_depends_only_on_stack_syntax_and_still_allows_stop():
    worlds = [CodeWorld(stage=s) for s in range(4)]
    for world in worlds:
        assert world.action_mask().tolist() == [True, True, True, False, False, False, False, True]
        world.step("INPUT")
        assert world.action_mask().tolist() == [True, True, True, False, False, False, True, True]
        world.step("CONST_1")
        assert world.action_mask().all()
    for world in worlds[1:]:
        np.testing.assert_array_equal(world.action_mask(), worlds[0].action_mask())


@pytest.mark.parametrize("mode", ["spikes", "policy", "uniform"])
def test_all_decoders_respect_mask(mode):
    world = CodeWorld()
    agent = FlyCore({"decoder": {"mode": mode}}, observation_size=world.observation_size,
                    actions=world.actions)
    only_stop = np.array([False] * 7 + [True])
    for _ in range(5):
        assert agent.decode_action(only_stop) == "STOP"
    with pytest.raises(ValueError):
        agent.decode_action(np.zeros(8, dtype=bool))


def test_evaluation_isolated_from_training_state_and_reproducible():
    world = CodeWorld(stage=2, max_tokens=6)
    agent = policy_agent(world)
    train(agent, world, 8, mask_actions=True, duration_ms=4)
    untouched = copy.deepcopy(agent)
    program = list(world.program)
    first = evaluate_policy(agent, world, 5, seed=100, duration_ms=4, mask_actions=True)
    assert first == evaluate_policy(agent, world, 5, seed=100, duration_ms=4, mask_actions=True)
    assert world.program == program
    assert agent.rng.bit_generator.state == untouched.rng.bit_generator.state
    assert agent.readout.updates == untouched.readout.updates
    assert agent.readout.baseline == untouched.readout.baseline
    assert agent.episodes_completed == untouched.episodes_completed
    np.testing.assert_array_equal(agent.readout.weights, untouched.readout.weights)
    np.testing.assert_array_equal(agent.weights, untouched.weights)
    assert train(agent, world, 5, duration_ms=4, mask_actions=True) == train(
        untouched, world, 5, duration_ms=4, mask_actions=True)


def test_frozen_controller_never_updates_policy_or_graph():
    world = CodeWorld(stage=1, max_tokens=5)
    agent = policy_agent(world)
    agent.learning_enabled = False
    weights, readout = agent.weights.copy(), agent.readout.weights.copy()
    train(agent, world, 10, duration_ms=4, mask_actions=True)
    np.testing.assert_array_equal(weights, agent.weights)
    np.testing.assert_array_equal(readout, agent.readout.weights)
    assert agent.readout.updates == 0 and agent.readout.baseline == 0


def test_readout_checkpoint_resumes_pending_credit_and_rng(tmp_path):
    world = CodeWorld(stage=2, max_tokens=6)
    agent = policy_agent(world)
    train(agent, world, 5, duration_ms=4, mask_actions=True)
    agent.reset()
    world.reset()
    agent.inject_observation(world.observe())
    agent.simulate(4)
    agent.decode_action(world.action_mask())
    path = tmp_path / "policy.npz"
    agent.save_checkpoint(path)
    restored = policy_agent(world)
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(agent.neural_activity, restored.neural_activity)
    np.testing.assert_array_equal(agent.readout.eligibility, restored.readout.eligibility)
    assert agent.decode_action() == restored.decode_action()
    agent.finish_episode(0.4)
    restored.finish_episode(0.4)
    np.testing.assert_array_equal(agent.readout.weights, restored.readout.weights)
    assert train(agent, world, 8, duration_ms=4, mask_actions=True) == train(
        restored, world, 8, duration_ms=4, mask_actions=True)


def test_checkpoint_accepts_legacy_spike_format(tmp_path):
    agent = FlyCore(seed=7)
    path = tmp_path / "legacy.npz"
    agent.save_checkpoint(path)
    with np.load(path, allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files if key != "neural_activity"}
    metadata = json.loads(str(payload["metadata"]))
    metadata["version"] = 1
    metadata.pop("last_learning_metrics")
    payload["metadata"] = json.dumps(metadata)
    np.savez(path, **payload)
    restored = FlyCore(seed=8)
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(agent.weights, restored.weights)
    assert restored.rng.bit_generator.state == agent.rng.bit_generator.state


def test_benchmark_records_every_seed_and_control(tmp_path, capsys):
    config = {"decoder": {"mode": "policy"}, "plasticity": {"learning_rate": 0},
              "world": {"max_tokens": 4}, "training": {"duration_ms": 4, "mask_actions": True}}
    report = benchmark(config, stages=[1], seeds=[5, 6], episodes=2, eval_episodes=2,
                       output=tmp_path / "benchmark")
    assert len(report["runs"]) == 6
    assert len(report["aggregate"]) == 3
    for record in report["runs"]:
        assert record["training_episodes"] == 2
        assert record["after"]["episodes"] == 2
        if record["condition"] in ("frozen", "uniform"):
            assert record["before"] == record["after"]


def test_training_rejects_greedy_credit_updates():
    world = CodeWorld()
    with pytest.raises(ValueError, match="evaluation-only"):
        run_episode(policy_agent(world), world, deterministic=True)


def test_readout_decisions_depend_on_simulated_neural_activity():
    agent = FlyCore({"decoder": {"mode": "policy"}}, observation_size=1, actions=("A", "B"))
    # Bias favors A; a spike in the positive sensory channel favors B.
    agent.readout.weights[0, -1] = 0.5
    agent.readout.weights[1, agent.input_indices[0]] = 1.0
    agent.inject_observation([0.0])
    agent.simulate(4)
    assert agent.decode_action(deterministic=True) == "A"
    agent.inject_observation([1.0])
    agent.simulate(4)
    assert agent.decode_action(deterministic=True) == "B"


def test_entropy_warmup_switches_on_completed_updates_and_survives_reset():
    policy = RewardReadout(2, 3, warmup_updates=2, warmup_entropy_bonus=0.1, entropy_bonus=0.03)
    rng = np.random.default_rng(12)
    for expected in (0.1, 0.1, 0.03, 0.03):
        policy.reset()
        assert policy.effective_entropy_bonus == expected
        policy.select([0.5, 1.0], rng)
        assert policy.update(0.5)["entropy_bonus"] == expected
    assert policy.updates == 4


def test_checkpoint_continuation_crosses_entropy_warmup_boundary(tmp_path):
    world = CodeWorld(stage=3, max_tokens=5)
    config = {"decoder": {"mode": "policy"}, "plasticity": {"learning_rate": 0},
              "readout": {"warmup_updates": 3, "warmup_entropy_bonus": 0.1, "entropy_bonus": 0.03}}
    kwargs = dict(config=config, observation_size=world.observation_size, actions=world.actions, seed=4)
    agent = FlyCore(**kwargs)
    train(agent, world, 2, duration_ms=4, mask_actions=True)
    path = tmp_path / "scheduled.npz"
    agent.save_checkpoint(path)
    restored = FlyCore(**kwargs)
    restored.load_checkpoint(path)
    left = train(agent, world, 3, duration_ms=4, mask_actions=True)
    right = train(restored, world, 3, duration_ms=4, mask_actions=True)
    assert left == right
    assert [r["entropy_bonus"] for r in left] == [0.1, 0.03, 0.03]
    np.testing.assert_array_equal(agent.readout.weights, restored.readout.weights)


@pytest.mark.parametrize("settings", [
    {"warmup_updates": -1}, {"warmup_updates": 1.5}, {"warmup_updates": True},
    {"warmup_entropy_bonus": -0.1}, {"warmup_entropy_bonus": float("nan")},
])
def test_invalid_warmup_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        RewardReadout(2, 3, **settings)
