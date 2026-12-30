import copy

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from experiments.inspect_connectome import degrees
from experiments.select_connectome import (POLICIES, choose_populations, component_summary,
                                           connected_growth, topology_csr)
from flycore.connectome_data import ConnectomeArchive
from flycore import FlyCore
from flycore.flylang import FlyLangVM
from flycore.neural import LIFNeuron
from flycore.population import PopulationCore, PopulationLIF, transform_counts
from worlds.population_world import PopulationCodeWorld


def example(condition="original"):
    ids = np.arange(20, dtype=np.int64) + 100
    circuit = dict(neuron_ids=ids, source=np.repeat([0, 1], 16),
                   target=np.tile(np.arange(4, 20), 2), synapses=np.full(32, 500))
    populations = dict(observation_size=1, input_populations={"positive:x": ids[:2].tolist(), "negative:x": ids[2:4].tolist()},
                       output_populations={token: ids[4 + 2*i:6 + 2*i].tolist() for i, token in enumerate(FlyLangVM.ACTIONS)})
    return PopulationCore(circuit, populations, ["acetylcholine"] * 20, signs={"acetylcholine": 1},
                           scale=1, input_current=500, condition=condition), circuit, populations


def test_vector_engine_matches_scalar_neurons_and_one_tick_delay():
    matrix = np.array([[0, -80, 40], [200, 0, 0], [0, 50, 0]], dtype=float)
    vector = PopulationLIF(csr_matrix(matrix), scale=0.7)
    neurons = [LIFNeuron(refractory_steps=2) for _ in range(3)]
    previous = np.zeros(3, dtype=bool)
    rng = np.random.default_rng(7)
    for _ in range(150):
        external = rng.uniform(0, 800, 3)
        currents = matrix @ previous * 0.7 + external
        for neuron, current in zip(neurons, currents):
            neuron.current = current; neuron.step()
        previous = np.array([neuron.spike for neuron in neurons])
        np.testing.assert_array_equal(vector.step(external), previous)
        np.testing.assert_allclose(vector.voltage, [neuron.voltage for neuron in neurons], rtol=0, atol=1e-12)


def test_readout_has_no_sensory_bypass_and_depends_on_real_connections():
    wired, _, _ = example()
    cut = copy.deepcopy(wired)
    cut.base_matrix.data.fill(0)
    for agent in (wired, cut):
        agent.inject_observation([1])
        agent.simulate(24)
    assert wired.neural_activity.sum() > 0
    assert cut.spikes > 0  # Sensory cells still fire.
    assert not cut.neural_activity.any()  # Readout cannot see them.
    assert wired.readout.weights.shape == (8, 9)


@pytest.mark.parametrize("condition", sorted(PopulationCore.CONDITIONS))
def test_diagnostic_conditions_are_repeatable_and_learning_is_separate(condition):
    first, _, _ = example(condition)
    second, _, _ = example(condition)
    for agent in (first, second):
        agent.inject_observation([1]); agent.simulate(24)
        agent.decode_action()
        before = agent.base_matrix.data.copy()
        agent.apply_reward(1)
        if condition == "internal_plasticity":
            assert np.any(agent.base_matrix.data != before)
        else:
            np.testing.assert_array_equal(agent.base_matrix.data, before)
        agent.finish_episode(1)
        if condition in ("frozen", "frozen_readout"):
            assert not agent.readout.weights.any()
        else:
            assert agent.readout.weights.any()
    np.testing.assert_array_equal(first.readout.weights, second.readout.weights)
    np.testing.assert_array_equal(first.base_matrix.data, second.base_matrix.data)
    if condition == "frozen_activity":
        np.testing.assert_array_equal(first.neural_activity, np.full(8, 0.05))


def test_topology_builder_handles_unsorted_archive_without_losing_edges(archive_folder):
    archive = ConnectomeArchive(archive_folder)
    graph = topology_csr(archive, degrees(archive)["out_degree"])
    assert graph.nnz == 4
    assert graph.toarray().tolist() == [[0, 1, 0, 0], [1, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0]]


@pytest.mark.parametrize("mode", ["core", "pathway", "random"])
def test_connected_samples_stay_connected_and_repeatable(mode):
    n = 30
    src = np.arange(n - 1); dst = src + 1
    graph = csr_matrix((np.ones(n - 1), (src, dst)), shape=(n, n))
    groups = np.arange(n) % 3
    kwargs = dict(seed=17, mode=mode, groups=groups)
    picked = connected_growth(graph, graph.T.tocsr(), np.ones(n, dtype=bool), np.arange(n), 12, **kwargs)
    repeated = connected_growth(graph, graph.T.tocsr(), np.ones(n, dtype=bool), np.arange(n), 12, **kwargs)
    np.testing.assert_array_equal(picked, repeated)
    assert len(picked) == 12 and component_summary(graph[picked][:, picked])["weak"]["count"] == 1


def test_population_ids_are_disjoint_repeatable_and_never_singletons():
    n = 800
    ids = np.arange(n, dtype=np.int64) + 2**53 + 1
    src, dst = np.arange(n), (np.arange(n) + 1) % n
    classes = ["cb_sensory"] * 550 + ["descending_neuron"] * 250
    kwargs = dict(seed=7)
    first = choose_populations(ids, src, dst, classes, ["acetylcholine"] * n, **kwargs)
    assert first == choose_populations(ids, src, dst, classes, ["acetylcholine"] * n, **kwargs)
    inputs = list(first["input_populations"].values()); outputs = list(first["output_populations"].values())
    assert all(len(v) == 8 for v in inputs) and all(len(v) == 16 for v in outputs)
    flat = sum(inputs + outputs, [])
    assert len(flat) == len(set(flat)) and min(flat) > 2**53


def test_raw_synapse_counts_are_immutable_across_transforms_and_sign_policies():
    counts = np.array([1, 4, 2591], dtype=np.uint64)
    expected = counts.copy()
    np.testing.assert_array_equal(transform_counts(counts, "linear"), counts)
    np.testing.assert_array_equal(transform_counts(counts, "sqrt"), np.sqrt(counts))
    np.testing.assert_array_equal(transform_counts(counts, "log"), np.log1p(counts))
    np.testing.assert_array_equal(counts, expected)
    assert "glutamate" not in POLICIES["conservative"]
    assert POLICIES["glutamate_inhibitory"]["glutamate"] == -1
    assert set(POLICIES["unsigned_control"].values()) == {1}
    assert all("unclear" not in mapping for mapping in POLICIES.values())


def test_feedback_channels_are_causal_previous_program_results():
    world = PopulationCodeWorld(1, max_tokens=8)
    assert world.observation_size == 29
    np.testing.assert_array_equal(world.observe()[-2:], [0, 0])
    world.step("STOP")
    reward = world.reward()
    np.testing.assert_array_equal(world.observe()[-2:], [0, 0])
    world.reset()
    np.testing.assert_array_equal(world.observe()[-2:], [1, reward])


def test_population_config_cannot_silently_fall_back_to_synthetic_legacy_graph():
    with pytest.raises(ValueError, match="population configs"):
        FlyCore({"engine": "population", "training_enabled": False})
