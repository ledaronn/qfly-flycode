import numpy as np

from flycore.readout import RewardReadout
from experiments.voltage_replay_study import make_voltage_readout, normalized_output_voltage


def test_normalized_output_voltage_maps_smoothly_preserving_inhibition():
    voltage = np.array([-90.0, -70.0, -50.0, -65.0])
    indices = np.array([[0, 1], [2, 3]])
    norm = normalized_output_voltage(voltage, indices)
    assert norm.shape == (4,) and np.all((norm > 0.0) & (norm < 1.0))
    assert norm[0] < norm[1] < norm[3] < norm[2]
    np.testing.assert_allclose(norm[1], 0.5, atol=1e-12)


def test_make_voltage_readout_preserves_mean_folded_bias_and_freezes_it():
    src = RewardReadout(8, 8, temperature=2.0, entropy_bonus=0.05)
    src.weights[:, :-1] = 0.1
    src.weights[:, -1] = np.linspace(-0.4, 0.4, 8)
    src.baseline = 0.25
    src.updates = 200
    spike_center = np.full(8, 0.3)
    voltage_center = np.full(128, 0.5)

    v_ro = make_voltage_readout(src, spike_center, voltage_center)
    assert v_ro.weights.shape == (8, 129)
    assert v_ro.freeze_bias is True and v_ro.updates == 200 and v_ro.baseline == 0.25
    np.testing.assert_array_equal(v_ro.weights[:, :-1], np.zeros((8, 128)))
    np.testing.assert_allclose(v_ro.weights[:, -1], src.weights[:, -1] + src.weights[:, :-1] @ spike_center, atol=1e-12)
