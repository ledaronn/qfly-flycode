from collections import Counter
import json

import numpy as np
import pytest

from flycore import FlyCore
from flycore.baselines import baseline_graph
from flycore.connectome import ConnectomeGraph
from flycore.io import InputEncoder
from flycore.training import run_episode, train
from worlds import CodeWorld


def wired_agent(world, program):
    """A known neural circuit for integration verification, not a learned policy."""
    sensory_count = 2 * world.observation_size
    edges = [(11 + position, sensory_count + world.actions.index(token), 4.0, 1)
             for position, token in enumerate(program)]
    graph = ConnectomeGraph(edges, neuron_ids=range(sensory_count + len(world.actions)))
    return FlyCore({"decoder": {"epsilon": 0.0}, "plasticity": {"learning_rate": 0.1}},
                   graph=graph, observation_size=world.observation_size, actions=world.actions)


@pytest.mark.parametrize("stage,program", [
    (1, ("CONST_1", "OUTPUT", "STOP")),
    (2, ("INPUT", "OUTPUT", "STOP")),
    (3, ("INPUT", "CONST_1", "ADD", "OUTPUT", "STOP")),
])
def test_full_neural_world_reward_loop(stage, program):
    world = CodeWorld(stage=stage, max_tokens=len(program))
    agent = wired_agent(world, program)
    before = agent.weights.copy()
    result = run_episode(agent, world)
    assert result.actions == program
    assert world.evaluation.success and result.reward == 1
    assert result.spikes > 0
    assert result.simulation_steps == len(program) * 20
    assert np.all(agent.weights > before)
    agent.reset()
    assert np.all(agent.weights > before)
    assert not agent.eligibility.any()
    assert not agent.network.activity.any()


def test_frozen_run_zero_reward_mask_and_clipping():
    world = CodeWorld(stage=2, max_tokens=3)
    agent = wired_agent(world, ("INPUT", "OUTPUT", "STOP"))
    before = agent.weights.copy()
    run_episode(agent, world, learn=False)
    np.testing.assert_array_equal(agent.weights, before)
    agent.apply_reward(0)
    np.testing.assert_array_equal(agent.weights, before)
    agent.learning_mask[0] = False
    agent.apply_reward(-1000)
    assert agent.weights[0] == before[0]
    assert np.all(agent.weights[1:] == agent.min_weight)
    agent.apply_reward(1000)
    assert np.all(agent.weights[1:] == agent.max_weight)


def test_synaptic_sign_and_one_tick_delay():
    def make(sign):
        return FlyCore(graph=ConnectomeGraph([(10, 30, -4.0, sign)], neuron_ids=[10, 20, 30]),
                       observation_size=1, actions=("A",), input_neurons=[10, 20], action_neurons=[30])
    excitatory, inhibitory = make(1), make(-1)
    for agent in (excitatory, inhibitory):
        agent.inject_observation([1.0])
        assert agent.simulate(1)[0] == 0
    assert excitatory.simulate(1)[0] == 1
    assert inhibitory.simulate(1)[0] == 0
    assert inhibitory.network.neurons[-1].voltage < -70


def test_seed_reproducibility_and_telemetry(tmp_path):
    def run(seed, path):
        world = CodeWorld(stage=2, max_tokens=5)
        agent = FlyCore(observation_size=world.observation_size, actions=world.actions, seed=seed)
        return train(agent, world, 8, telemetry_path=path), agent.weights
    first, weights = run(12, tmp_path / "first.jsonl")
    second, repeated_weights = run(12, tmp_path / "second.jsonl")
    assert first == second
    np.testing.assert_array_equal(weights, repeated_weights)
    logged = [json.loads(line) for line in (tmp_path / "first.jsonl").read_text().splitlines()]
    assert len(logged) == 8
    assert logged[-1]["episode"] == 8
    assert {"reward", "valid", "pass_fraction", "steps", "vm_steps", "simulation_steps"} <= logged[0].keys()


def test_checkpoint_restores_full_controller_and_exact_training_continuation(tmp_path):
    world = CodeWorld(stage=2, max_tokens=5)
    kwargs = dict(observation_size=world.observation_size, actions=world.actions, seed=10)
    agent = FlyCore(**kwargs)
    train(agent, world, 3)
    path = tmp_path / "state.npz"
    agent.save_checkpoint(path)
    restored = FlyCore(**kwargs)
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(restored.eligibility, agent.eligibility)
    np.testing.assert_array_equal(restored.network.activity, agent.network.activity)
    assert restored.rng.bit_generator.state == agent.rng.bit_generator.state
    agent.simulate(4)
    restored.simulate(4)
    assert restored.decode_action() == agent.decode_action()
    np.testing.assert_array_equal(restored.scores, agent.scores)
    assert train(agent, world, 5) == train(restored, world, 5)
    np.testing.assert_array_equal(restored.weights, agent.weights)


def test_checkpoint_rejects_mismatch_without_mutation(tmp_path):
    agent = FlyCore(seed=2)
    path = tmp_path / "state.npz"
    agent.save_checkpoint(path)
    other = FlyCore(config={"decoder": {"epsilon": 0.5}}, seed=2)
    before = other.weights.copy()
    with pytest.raises(ValueError, match="configuration"):
        other.load_checkpoint(path)
    np.testing.assert_array_equal(other.weights, before)


def test_checkpoint_rejects_corrupt_weights_without_partial_update(tmp_path):
    agent = FlyCore(seed=3)
    path = tmp_path / "state.npz"
    agent.save_checkpoint(path)
    with np.load(path, allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files}
    payload["weights"][0] = float("nan")
    np.savez(path, **payload)
    before = agent.weights.copy()
    with pytest.raises(ValueError, match="weights"):
        agent.load_checkpoint(path)
    np.testing.assert_array_equal(agent.weights, before)


def test_graph_baselines_keep_counts_weights_and_shuffle_degrees():
    graph = ConnectomeGraph([(1, 2, 1.0, 1), (1, 3, 2.0, -1), (2, 3, 0.5, 1)], neuron_ids=[4])
    for kind in ("original", "shuffled", "random"):
        candidate = baseline_graph(graph, kind, seed=8)
        assert candidate.neuron_ids == graph.neuron_ids
        assert candidate.num_edges == graph.num_edges
        assert [edge[2:] for edge in candidate.edges] == [edge[2:] for edge in graph.edges]
        assert candidate.edges == baseline_graph(graph, kind, seed=8).edges
        if kind == "shuffled":
            for column in (0, 1):
                assert Counter(e[column] for e in candidate.edges) == Counter(e[column] for e in graph.edges)


def test_observation_sign_and_configuration_validation():
    assert not np.array_equal(InputEncoder.encode_observation([-0.5], 1),
                              InputEncoder.encode_observation([0.5], 1))
    agent = FlyCore()
    for observation in ([0], [float("nan")] * 8, [2.0] * 8):
        with pytest.raises(ValueError):
            agent.inject_observation(observation)
    for duration in (0, -1, 0.5, float("inf"), 10001):
        with pytest.raises(ValueError):
            agent.simulate(duration)
    with pytest.raises(ValueError):
        FlyCore({"neural": {"dt_ms": 0}})


def test_loop_guard_rejects_nonterminating_world():
    world = CodeWorld(max_tokens=5)
    agent = wired_agent(world, ("INPUT",) * 5)
    with pytest.raises(RuntimeError, match="max_actions"):
        run_episode(agent, world, max_actions=2)


def test_cli_baselines_and_resume(tmp_path, capsys):
    from experiments.train_flylang import main

    output = tmp_path / "comparison"
    summaries = main(["--stage", "1", "--episodes", "2", "--seed", "3",
                      "--compare-baselines", "--output", str(output)])
    assert set(summaries) == {"original", "shuffled", "random", "frozen"}
    for kind in summaries:
        assert (output / kind / "last.npz").is_file()
        assert summaries[kind]["episodes_completed"] == 2
    resumed = main(["--stage", "1", "--episodes", "1", "--seed", "3",
                    "--resume", str(output / "original" / "last.npz"),
                    "--output", str(tmp_path / "resumed")])
    assert resumed["original"]["episodes_completed"] == 3
