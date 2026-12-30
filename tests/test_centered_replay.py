import copy

import numpy as np

from flycore.readout import RewardReadout
from flycore.self_imitation import reinforce_success


def test_reinforce_success_respects_freeze_bias_and_activity_center():
    policy = RewardReadout(2, 3, temperature=2.0, freeze_bias=True)
    policy.weights[:] = np.array([[0.2, -0.1, 0.9], [-0.3, 0.4, -0.4], [0.1, 0.2, 0.0]])
    policy.center_around([0.4, 0.5])
    initial_bias = policy.weights[:, -1].copy()
    initial_neural = policy.weights[:, :-1].copy()

    # Trace at exact center -> zero centered neural feature -> zero step when bias is frozen.
    center_trace = [dict(activity=[0.4, 0.5], mask=[True, True, True], action=1)]
    metrics_zero = reinforce_success(policy, center_trace, learning_rate=0.2, max_step_norm=0.1)
    np.testing.assert_array_equal(policy.weights[:, -1], initial_bias)
    np.testing.assert_array_equal(policy.weights[:, :-1], initial_neural)
    assert metrics_zero["weight_step_norm"] == 0.0

    # Trace away from center -> updates only neural weights, keeps bias frozen, increases logp.
    dev_trace = [
        dict(activity=[0.8, 0.1], mask=[True, True, True], action=1),
        dict(activity=[0.1, 0.9], mask=[True, True, False], action=0),
    ]
    replay_copy = copy.deepcopy(policy)
    metrics = reinforce_success(policy, dev_trace, learning_rate=0.2, max_step_norm=0.1)
    np.testing.assert_array_equal(policy.weights[:, -1], initial_bias)
    assert not np.array_equal(policy.weights[:, :-1], initial_neural)
    assert metrics["after_log_probability"] > metrics["before_log_probability"]
    assert 0.0 < metrics["weight_step_norm"] <= 0.1 + 1e-12

    # Replay is deterministic.
    metrics_copy = reinforce_success(replay_copy, dev_trace, learning_rate=0.2, max_step_norm=0.1)
    np.testing.assert_allclose(replay_copy.weights, policy.weights, rtol=0, atol=1e-12)
    assert metrics_copy == metrics
