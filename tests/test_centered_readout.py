import copy

import numpy as np
import pytest

from flycore.readout import RewardReadout
from flycore.reward_diagnostics import record_trace


def test_activity_center_validation():
    with pytest.raises(ValueError):
        RewardReadout(2, 3, activity_center=[0.5])
    with pytest.raises(ValueError):
        RewardReadout(2, 3, activity_center=[-0.1, 0.5])
    with pytest.raises(ValueError):
        RewardReadout(2, 3, activity_center=[0.5, 1.2])
    policy = RewardReadout(2, 3, include_bias=False)
    with pytest.raises(ValueError):
        policy.center_around([0.2, 0.4])


def test_center_around_preserves_initial_policy_and_zeroes_mean_gradient():
    uncentered = RewardReadout(2, 3, learning_rate=0.2, entropy_bonus=0.05, temperature=2.0, freeze_bias=True)
    uncentered.weights[:] = np.array([[0.3, -0.2, 1.5], [-0.1, 0.4, -0.7], [0.2, 0.1, 0.25]])
    center = np.array([0.4, 0.6])
    centered = copy.deepcopy(uncentered)
    centered.center_around(center)

    mask = np.array([True, True, False])
    for activity in ([0.0, 0.0], [0.4, 0.6], [0.9, 0.1]):
        p_un = uncentered.distribution(activity, mask)[1]
        p_ce = centered.distribution(activity, mask)[1]
        np.testing.assert_allclose(p_un, p_ce, rtol=0, atol=1e-12)

    # At activity == center, centered neural feature is 0, so frozen-bias update produces zero weight change.
    initial_weights = centered.weights.copy()
    centered.select(center, np.random.default_rng(7), mask=mask)
    metrics = centered.update(1.0)
    np.testing.assert_array_equal(centered.weights, initial_weights)
    assert metrics["weight_step_norm"] == 0.0


def test_centered_frozen_bias_updates_on_deviations_and_replays_cleanly():
    policy = RewardReadout(2, 3, learning_rate=0.5, entropy_bonus=0.05, temperature=2.0, freeze_bias=True)
    policy.weights[:] = np.array([[0.1, -0.3, 0.8], [-0.2, 0.4, -0.5], [0.3, 0.2, 0.1]])
    policy.center_around([0.4, 0.5])
    initial_bias = policy.weights[:, -1].copy()
    replay_source = copy.deepcopy(policy)

    rng = np.random.default_rng(19)
    trace = []
    for activity in ([0.8, 0.2], [0.1, 0.9]):
        mask = np.array([True, True, True])
        action = policy.select(activity, rng, mask=mask)
        trace.append(dict(activity=list(activity), mask=mask.tolist(), action=action))
    metrics = policy.update(1.0)

    np.testing.assert_array_equal(policy.weights[:, -1], initial_bias)
    assert metrics["weight_step_norm"] > 0.0

    replayed = record_trace(replay_source, trace)
    replay_metrics = replayed.update(1.0)
    np.testing.assert_allclose(replayed.weights, policy.weights, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(replayed.weights[:, -1], initial_bias)
    for key, value in metrics.items():
        np.testing.assert_allclose(replay_metrics[key], value, rtol=0, atol=1e-12)
