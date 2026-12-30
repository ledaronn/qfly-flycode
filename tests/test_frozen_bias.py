import copy

import numpy as np
import pytest

from flycore.readout import RewardReadout
from flycore.reward_diagnostics import record_trace


def test_freeze_bias_validation():
    with pytest.raises(ValueError):
        RewardReadout(2, 3, freeze_bias=1)
    with pytest.raises(ValueError):
        RewardReadout(2, 3, freeze_bias="yes")


def test_freeze_bias_preserves_initial_policy_and_freezes_bias_column():
    trainable = RewardReadout(2, 3, learning_rate=0.2, entropy_bonus=0.05, temperature=2.0)
    trainable.weights[:] = np.array([[0.3, -0.2, 1.5], [-0.1, 0.4, -0.7], [0.2, 0.1, 0.25]])
    frozen = copy.deepcopy(trainable)
    frozen.freeze_bias = True

    activity = np.array([0.4, 0.8])
    mask = np.array([True, True, False])
    np.testing.assert_array_equal(trainable.distribution(activity, mask)[1], frozen.distribution(activity, mask)[1])

    initial_bias = frozen.weights[:, -1].copy()
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    action_a = trainable.select(activity, rng_a, mask=mask)
    action_b = frozen.select(activity, rng_b, mask=mask)
    assert action_a == action_b

    metrics_a = trainable.update(1.0)
    metrics_b = frozen.update(1.0)
    assert not np.array_equal(trainable.weights[:, -1], initial_bias)
    np.testing.assert_array_equal(frozen.weights[:, -1], initial_bias)
    assert not np.array_equal(frozen.weights[:, :-1], np.array([[0.3, -0.2], [-0.1, 0.4], [0.2, 0.1]]))
    assert frozen.updates == 1 and metrics_b["advantage"] == metrics_a["advantage"]
    assert metrics_b["gradient_norm"] < metrics_a["gradient_norm"]


def test_freeze_bias_with_clipping_kl_and_trace_replay():
    policy = RewardReadout(
        2,
        3,
        learning_rate=2.0,
        entropy_bonus=0.05,
        temperature=2.0,
        max_gradient_norm=0.2,
        max_policy_kl=0.01,
        freeze_bias=True,
    )
    policy.weights[:] = np.array([[0.1, 0.2, 2.0], [-0.3, 0.5, -1.0], [0.4, -0.1, 0.5]])
    initial_bias = policy.weights[:, -1].copy()
    replay_source = copy.deepcopy(policy)

    rng = np.random.default_rng(42)
    trace = []
    for activity in ([0.2, 0.9], [0.7, 0.1]):
        mask = np.array([True, True, True])
        action = policy.select(activity, rng, mask=mask)
        trace.append(dict(activity=list(activity), mask=mask.tolist(), action=action))
    metrics = policy.update(1.0)

    np.testing.assert_array_equal(policy.weights[:, -1], initial_bias)
    assert metrics["max_policy_kl"] <= 0.01 + 1e-12
    assert metrics["weight_step_norm"] > 0

    replayed = record_trace(replay_source, trace)
    replay_metrics = replayed.update(1.0)
    np.testing.assert_allclose(replayed.weights, policy.weights, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(replayed.weights[:, -1], initial_bias)
    for key, value in metrics.items():
        np.testing.assert_allclose(replay_metrics[key], value, rtol=0, atol=1e-12)
