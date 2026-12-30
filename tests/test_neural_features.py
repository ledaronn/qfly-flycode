from types import SimpleNamespace

import numpy as np
import pytest

from experiments.output_signal_study import ridge_probe
from flycore.neural_features import grouped_spike_rates


def test_grouped_rates_preserve_measured_population_mean_and_neuron_order():
    core = SimpleNamespace(output_indices=np.array([[0,1,2,3],[4,5,6,7]]),
                           last_spike_counts=np.array([0,1,2,3,3,2,1,0]),
                           last_spike_trace=[0]*12,engine=SimpleNamespace(refractory_steps=2))
    original = core.last_spike_counts.copy()
    individual = grouped_spike_rates(core,4).reshape(2,4)
    np.testing.assert_allclose(individual[0],[0,.25,.5,.75])
    np.testing.assert_allclose(individual.mean(axis=1),grouped_spike_rates(core))
    np.testing.assert_allclose(grouped_spike_rates(core,2).reshape(2,2).mean(axis=1),grouped_spike_rates(core))
    np.testing.assert_array_equal(original,core.last_spike_counts)
    for bad in (0,3,True):
        with pytest.raises(ValueError):grouped_spike_rates(core,bad)
    core.last_spike_trace=[]
    with pytest.raises(ValueError):grouped_spike_rates(core)


def test_diagnostic_probe_uses_train_scaling_and_separates_unseen_inputs():
    train = np.array([[0,1],[0,2],[1,1],[1,2],[2,1],[2,2],[3,1],[3,2]])
    labels = np.repeat(np.arange(4),2)
    # Four one-hot neural signatures with an irrelevant changing input channel.
    train = np.c_[np.eye(4)[labels],train[:,1]]
    held = np.c_[np.eye(4),np.full(4,20)]
    np.testing.assert_array_equal(ridge_probe(train,labels,held),np.arange(4))
    np.testing.assert_array_equal(ridge_probe(np.zeros((8,3)),labels,np.zeros((4,3))),np.zeros(4))
    with pytest.raises(ValueError):ridge_probe(train,labels,held,alpha=0)
