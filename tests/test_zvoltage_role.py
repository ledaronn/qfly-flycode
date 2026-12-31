import numpy as np

from flycore.readout import RewardReadout
from flycore.self_imitation import reinforce_success
from experiments.zvoltage_role_study import make_role_voltage_readout, role_voltage_features


def test_role_voltage_features_and_isolated_role_updates():
    z_center = np.full(128, 0.5)
    z_dev = np.full(128, 0.8)

    f0 = role_voltage_features(z_dev, z_center, 0)
    f1 = role_voltage_features(z_dev, z_center, 1)
    f2 = role_voltage_features(z_dev, z_center, 4)
    f_zero = role_voltage_features(z_dev, z_center, 1, zero_neural=True)
    assert f0.shape == (384,)
    np.testing.assert_array_equal(f0[:128], z_dev)
    np.testing.assert_array_equal(f0[128:], np.tile(z_center, 2))
    np.testing.assert_array_equal(f1[128:256], z_dev)
    np.testing.assert_array_equal(f2[256:], z_dev)
    np.testing.assert_array_equal(f_zero, np.tile(z_center, 3))

    src = RewardReadout(8, 8, temperature=2.0, entropy_bonus=0.05)
    src.weights[:, -1] = np.linspace(-0.2, 0.2, 8)
    ro = make_role_voltage_readout(src, np.full(8, 0.3), z_center)
    assert ro.weights.shape == (8, 385) and ro.freeze_bias is True
    init_bias = ro.weights[:, -1].copy()

    # Step only in role 1 -> roles 0 and 2 must receive EXACT zero gradient in both PG and self-imitation.
    ro.select(f1, np.random.default_rng(7), mask=np.ones(8, dtype=bool))
    ro.update(1.0)
    np.testing.assert_array_equal(ro.weights[:, :128], 0.0)
    assert np.linalg.norm(ro.weights[:, 128:256]) > 0.0
    np.testing.assert_array_equal(ro.weights[:, 256:384], 0.0)
    np.testing.assert_array_equal(ro.weights[:, -1], init_bias)

    reinforce_success(ro, [dict(activity=f2.tolist(), mask=[True] * 8, action=3)], learning_rate=0.2, max_step_norm=0.1)
    np.testing.assert_array_equal(ro.weights[:, :128], 0.0)
    assert np.linalg.norm(ro.weights[:, 256:384]) > 0.0
    np.testing.assert_array_equal(ro.weights[:, -1], init_bias)
