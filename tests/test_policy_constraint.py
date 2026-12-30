import copy
import json

import numpy as np
import pytest

from flycore import FlyCore
from flycore.readout import RewardReadout
from flycore.training import train
from worlds import CodeWorld


@pytest.mark.parametrize("reward", [1.0, -1.0])
def test_constraint_bounds_distribution_change_in_every_visited_state(reward):
    policy = RewardReadout(3, 4, learning_rate=2, entropy_bonus=0, max_policy_kl=0.01)
    states = [([1, 0.5, 0.3], [True, True, False, True]),
              ([0.2, 1, 0.7], [False, True, True, True])]
    before = []
    for activity, mask in states:
        policy.select(activity, np.random.default_rng(7), mask=np.array(mask))
        before.append(policy.distribution(activity, np.array(mask))[1])
    metrics = policy.update(reward)
    assert 0 < metrics["update_scale"] < 1
    divergences = []
    for (activity, mask), old in zip(states, before):
        new = policy.distribution(activity, np.array(mask))[1]
        allowed = np.array(mask)
        divergence = float(np.sum(old[allowed] * np.log(old[allowed] / new[allowed])))
        assert 0 <= divergence <= 0.01 + 1e-12
        assert not new[~allowed].any()
        divergences.append(divergence)
    assert metrics["max_policy_kl"] == pytest.approx(max(divergences))
    assert policy.decisions == 0 and len(policy.state_features) == 0


def test_loose_constraint_preserves_unconstrained_update():
    ordinary = RewardReadout(2, 3, learning_rate=0.01)
    constrained = RewardReadout(2, 3, learning_rate=0.01, max_policy_kl=1)
    for agent in (ordinary, constrained):
        agent.select([1, 0.5], np.random.default_rng(9))
        agent.update(0.2)
    np.testing.assert_array_equal(ordinary.weights, constrained.weights)


def test_rejected_line_search_leaves_weights_unchanged():
    policy = RewardReadout(2, 2, learning_rate=100, temperature=1e-8,
                          entropy_bonus=0, max_policy_kl=1e-12)
    policy.select([1, 0.5], np.random.default_rng(3))
    before = policy.weights.copy()
    metrics = policy.update(1)
    assert metrics["update_scale"] == 0
    assert metrics["weight_step_norm"] == 0 and metrics["max_policy_kl"] == 0
    np.testing.assert_array_equal(before, policy.weights)


def test_checkpoint_restores_pending_constraint_history_and_training(tmp_path):
    world = CodeWorld(stage=3, max_tokens=5)
    config = {"decoder": {"mode": "policy"},
              "readout": {"max_policy_kl": 0.01, "policy_kl_min_baseline": 0.8},
              "plasticity": {"learning_rate": 0}}
    kwargs = dict(config=config, observation_size=world.observation_size, actions=world.actions, seed=7)
    agent = FlyCore(**kwargs)
    train(agent, world, 5, duration_ms=4, mask_actions=True)
    world.reset()
    agent.reset()
    agent.readout.baseline = 0.9
    agent.inject_observation(world.observe())
    agent.simulate(4)
    agent.decode_action(world.action_mask())
    path = tmp_path / "constrained.npz"
    agent.save_checkpoint(path)
    restored = FlyCore(**kwargs)
    restored.load_checkpoint(path)
    assert restored.readout.policy_constraint_active
    for key in ("state_features", "old_probabilities", "action_masks"):
        np.testing.assert_array_equal(getattr(agent.readout, key), getattr(restored.readout, key))
    agent.finish_episode(-1)
    restored.finish_episode(-1)
    np.testing.assert_array_equal(agent.readout.weights, restored.readout.weights)
    assert train(agent, world, 5, duration_ms=4, mask_actions=True) == train(
        restored, world, 5, duration_ms=4, mask_actions=True)


def test_checkpoint_rejects_corrupt_constraint_history_without_mutation(tmp_path):
    agent = FlyCore({"decoder": {"mode": "policy"}, "readout": {"max_policy_kl": 0.01}})
    agent.decode_action()
    path = tmp_path / "bad.npz"
    agent.save_checkpoint(path)
    with np.load(path, allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files}
    payload["readout_old_probabilities"][0, 0] = -0.1
    np.savez(path, **payload)
    before = copy.deepcopy(agent)
    with pytest.raises(ValueError, match="history"):
        agent.load_checkpoint(path)
    np.testing.assert_array_equal(agent.readout.weights, before.readout.weights)
    assert agent.rng.bit_generator.state == before.rng.bit_generator.state


def test_legacy_v2_readout_checkpoint_still_loads(tmp_path):
    agent = FlyCore({"decoder": {"mode": "policy"}})
    agent.decode_action()
    path = tmp_path / "v2.npz"
    agent.save_checkpoint(path)
    with np.load(path, allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files
                   if key not in ("readout_state_features", "readout_old_probabilities", "readout_action_masks")}
    meta = json.loads(str(payload["metadata"]))
    meta["version"] = 2
    payload["metadata"] = json.dumps(meta)
    np.savez(path, **payload)
    restored = FlyCore({"decoder": {"mode": "policy"}})
    restored.load_checkpoint(path)
    agent.finish_episode(1)
    restored.finish_episode(1)
    np.testing.assert_array_equal(agent.readout.weights, restored.readout.weights)


@pytest.mark.parametrize("limit", [0, -0.1, float("nan"), float("inf")])
def test_invalid_policy_bounds_rejected(limit):
    with pytest.raises(ValueError):
        RewardReadout(2, 3, max_policy_kl=limit)


def test_reward_guard_uses_pre_update_baseline_and_releases_below_threshold():
    policy = RewardReadout(2, 3, learning_rate=1, baseline_rate=0.5, max_policy_kl=0.01,
                          policy_kl_min_baseline=0.8)
    policy.baseline = 0.7
    for reward, expected in [(1.0, False), (0.0, True), (1.0, False)]:
        policy.select([1, 0.4], np.random.default_rng(4))
        metrics = policy.update(reward)
        assert metrics["policy_constraint_active"] is expected
        if expected:
            assert metrics["max_policy_kl"] <= 0.01
        else:
            assert metrics["update_scale"] == 1
            assert "max_policy_kl" not in metrics


@pytest.mark.parametrize("settings", [{"policy_kl_min_baseline": 0.8},
                                      {"max_policy_kl": 0.01, "policy_kl_min_baseline": float("nan")}])
def test_invalid_guard_settings_rejected(settings):
    with pytest.raises(ValueError):
        RewardReadout(2, 3, **settings)
