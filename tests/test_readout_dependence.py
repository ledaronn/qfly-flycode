import copy
import json

import numpy as np
import pytest

from experiments.readout_dependence import fit_feature_scale
from experiments.constant_activity_control import set_constant_features
from flycore.flylang import FlyLangVM
from flycore.population import PopulationCore
from flycore.readout import RewardReadout


def make_core(**kwargs):
    ids = np.arange(20)
    circuit = dict(neuron_ids=ids, source=np.repeat([0, 1], 16),
                   target=np.tile(np.arange(4, 20), 2), synapses=np.full(32, 500))
    populations = dict(observation_size=1,
                       input_populations={"positive:x": [0, 1], "negative:x": [2, 3]},
                       output_populations={token: [4+2*i, 5+2*i] for i, token in enumerate(FlyLangVM.ACTIONS)})
    return PopulationCore(circuit, populations, ["acetylcholine"]*20,
                          signs={"acetylcholine": 1}, scale=1, input_current=500, **kwargs)


def test_bias_disabled_cannot_learn_an_intercept_even_with_entropy_and_kl():
    readout = RewardReadout(8, 8, include_bias=False, max_policy_kl=0.01)
    rng = np.random.default_rng(9)
    for _ in range(8):
        readout.select(np.linspace(0, 1, 8), rng)
    readout.update(1)
    assert readout.weights[:, :-1].any()
    assert not readout.weights[:, -1].any()
    # Even a loaded nonzero bias column cannot become an implicit intercept.
    readout.weights[:, -1] = np.arange(8)*100
    mask = np.array([True, False]*4)
    _, p = readout.distribution(np.zeros(8), mask)
    np.testing.assert_array_equal(p[mask], np.full(4, 0.25))
    assert not p[~mask].any()


def test_scaled_activity_preserves_zero_and_cannot_bypass_a_cut_connectome():
    agent = make_core(feature_scale=[64]*8)
    cut = copy.deepcopy(agent)
    cut.base_matrix.data.fill(0)
    for core in (agent, cut):
        core.inject_observation([1]); core.simulate(24)
    assert agent.readout_activity().any()
    assert cut.spikes > 0
    assert not cut.readout_activity().any()
    assert np.max(agent.readout_activity()) <= 1


def test_scaling_and_zero_intervention_leave_lif_dynamics_unchanged():
    first, second = make_core(), make_core(feature_scale=[32]*8)
    second.zero_readout_activity = True
    for _ in range(3):
        for core in (first, second):
            core.inject_observation([1]); core.simulate(12)
        np.testing.assert_array_equal(first.engine.voltage, second.engine.voltage)
        np.testing.assert_array_equal(first.last_spike_counts, second.last_spike_counts)
        np.testing.assert_array_equal(first.neural_activity, second.neural_activity)
        assert not second.readout_activity().any()


def test_scale_fit_keeps_dead_channels_zero_and_limits_gain_without_labels():
    samples = np.zeros((100, 8))
    samples[:, 0] = 1/32
    samples[0, 1] = 1/1024
    fitted = fit_feature_scale(samples)
    assert fitted["feature_scale"] == [32, 64, 1, 1, 1, 1, 1, 1]
    assert fitted["dead_channels"] == list(range(2, 8))
    assert fitted == fit_feature_scale(samples)
    assert not np.clip(samples*fitted["feature_scale"], 0, 1)[:, 2:].any()


@pytest.mark.parametrize("scale", [[1]*7, [np.nan]*8, [0]*8, [-1]*8])
def test_invalid_feature_scales_are_rejected(scale):
    with pytest.raises(ValueError, match="feature_scale"):
        make_core(feature_scale=scale)


def test_population_endpoint_records_policy_encoding(tmp_path):
    agent = make_core(feature_scale=[16]*8, readout_config={"include_bias": False})
    agent.save_checkpoint(tmp_path / "endpoint.npz")
    with np.load(tmp_path / "endpoint.npz", allow_pickle=False) as stored:
        metadata = json.loads(str(stored["metadata"]))
    assert metadata["feature_scale"] == [16]*8
    assert metadata["include_bias"] is False
    assert metadata["zero_readout_activity"] is False


def test_constant_control_is_independent_of_live_activity_and_deepcopy_safe():
    original = make_core()
    set_constant_features(original, np.full(8, 0.25))
    copied = copy.deepcopy(original)
    copied._fixed_feature_vector[:] = 0.5
    for core in (original, copied):
        core.inject_observation([1]); core.simulate(24)
    np.testing.assert_array_equal(original.readout_activity(), np.full(8, 0.25))
    np.testing.assert_array_equal(copied.readout_activity(), np.full(8, 0.5))
    np.testing.assert_array_equal(original.engine.voltage, copied.engine.voltage)
    assert not original.readout.weights.any() and not copied.readout.weights.any()
