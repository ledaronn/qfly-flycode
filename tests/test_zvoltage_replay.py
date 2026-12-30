import numpy as np

from experiments.zvoltage_replay_study import standardized_output_voltage


def test_standardized_output_voltage_scales_active_and_keeps_silent_at_half():
    voltage = np.array([-70.0, -68.0, -72.0, -70.0])
    indices = np.array([[0, 1], [2, 3]])
    mean_v = np.array([-70.0, -70.0, -70.0, -70.0])
    std_v = np.array([0.0, 2.0, 2.0, 1e-9])
    out = standardized_output_voltage(voltage, indices, mean_v, std_v)
    assert out.shape == (4,) and np.all((out > 0.0) & (out < 1.0))
    np.testing.assert_allclose(out[0], 0.5, atol=1e-12)
    np.testing.assert_allclose(out[3], 0.5, atol=1e-12)
    np.testing.assert_allclose(out[1], 1.0 / (1.0 + np.exp(-1.0)), atol=1e-12)
    np.testing.assert_allclose(out[2], 1.0 / (1.0 + np.exp(1.0)), atol=1e-12)
