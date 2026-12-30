import numpy as np

from experiments.gain_voltage_probe import pooled_output_voltage


def test_pooled_output_voltage_averages_each_action_pool():
    voltage = np.array([-70.0, -60.0, -55.0, -65.0, -50.0, -70.0])
    output_indices = np.array([[0, 1], [2, 3], [4, 5]])
    pooled = pooled_output_voltage(voltage, output_indices)
    np.testing.assert_allclose(pooled, [-65.0, -60.0, -60.0])
