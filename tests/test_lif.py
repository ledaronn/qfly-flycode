import numpy as np

from flycore.neural import LIFNeuron, LIFNetwork


def test_lif_neuron_spikes_when_input_exceeds_threshold():
    neuron = LIFNeuron(v_rest=-70.0, v_threshold=-50.0, v_reset=-65.0, tau_m=20.0)

    neuron.current = 400.0
    neuron.step(dt=1.0)

    assert neuron.spike is True
    assert neuron.voltage == neuron.v_reset


def test_lif_network_updates_and_tracks_activity():
    net = LIFNetwork([
        LIFNeuron(v_rest=-70.0, v_threshold=-50.0, v_reset=-65.0, tau_m=20.0),
        LIFNeuron(v_rest=-70.0, v_threshold=-50.0, v_reset=-65.0, tau_m=20.0),
    ])

    net.inputs = np.array([10.0, 20.0])
    net.step(dt=1.0)

    assert net.activity.shape == (2,)
    assert net.activity.dtype == bool
