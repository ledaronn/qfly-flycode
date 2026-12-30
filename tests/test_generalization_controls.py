import json

import numpy as np
import pytest

from experiments.generalization_controls import ActivityControl, evaluate_tasks, make_tasks
from flycore.flylang import FlyLangVM
from flycore.population import PopulationCore
from worlds.curriculum import curriculum_task
from worlds.population_world import PopulationCodeWorld


@pytest.mark.parametrize("stage", [1, 2])
def test_generalization_numbers_are_disjoint_and_tasks_repeatable(stage):
    old = curriculum_task(stage)
    known = {x for pairs in (old.examples, old.tests, old.hidden_tests) for x, _ in pairs}
    tasks = make_tasks(stage, "new_examples", 10, 7)
    assert tasks == make_tasks(stage, "new_examples", 10, 7)
    for task in tasks:
        examples, tests, hidden = ({x for x, _ in pairs} for pairs in (task.examples, task.tests, task.hidden_tests))
        assert not (examples | tests | hidden) & known
        assert not examples & tests and not examples & hidden and not tests & hidden
        assert len(task.examples) == 3
        assert all(y == (1 if stage == 1 else x) for x, y in task.hidden_tests)


def test_mixed_tasks_cannot_be_identified_from_stage_cue_or_action_mask():
    tasks = make_tasks(2, "mixed_same_cue", 99, 7)
    counts = {kind: sum(t.name.endswith('/'+kind) for t in tasks) for kind in ("identity", "constant_one", "constant_zero")}
    assert set(counts.values()) == {33}
    world = PopulationCodeWorld(2, max_tokens=8)
    first_mask = world.action_mask()
    for task in tasks:
        world.task = task
        np.testing.assert_array_equal(world.observe()[1:5], [0, 0, 1, 0])
        np.testing.assert_array_equal(world.action_mask(), first_mask)
        # Hidden cases are separate from the encoded three example pairs.
        assert not {x for x, _ in task.examples} & {x for x, _ in task.hidden_tests}


def test_channel_permutation_preserves_each_window_activity_multiset():
    control = ActivityControl("channel_permutation", 7)
    values = np.arange(8)/8
    used = control.transform(values, 0)
    assert not np.array_equal(used, values)
    np.testing.assert_array_equal(np.sort(used), np.sort(values))
    assert used.sum() == values.sum()
    np.testing.assert_array_equal(values, np.arange(8)/8)


def test_replay_preserves_whole_vectors_and_position_with_independent_cycles():
    bank = np.arange(32).reshape(4, 8)/32
    positions = [0, 0, 1, 1]
    control = ActivityControl("position_replay", 7, bank, positions)
    repeated = ActivityControl("position_replay", 7, bank, positions)
    for pos in [0, 1, 0, 1, 0, 1, 0, 1]:
        out = control.transform(np.zeros(8), pos)
        np.testing.assert_array_equal(out, repeated.transform(np.ones(8), pos))
        source = control.source_indices[-1]
        assert positions[source] == pos
        np.testing.assert_array_equal(out, bank[source])
    assert set(control.source_indices[:4]) == set(range(4))
    assert set(control.source_indices[4:]) == set(range(4))
    assert control.fallback_count == 0


def test_missing_bank_position_is_explicitly_counted():
    control = ActivityControl("position_replay", 9, np.ones((2, 8)), [0, 0])
    np.testing.assert_array_equal(control.transform(np.zeros(8), 7), np.ones(8))
    assert control.fallback_count == 1


def test_invalid_replay_bank_cannot_silently_become_zero_activity():
    with pytest.raises(ValueError, match="replay requires"):
        ActivityControl("position_replay", 7, np.empty((0, 8)), [])


def test_complete_evaluation_is_repeatable_frozen_and_records_actual_interventions(tmp_path):
    ids = np.arange(132)
    circuit = dict(neuron_ids=ids, source=np.arange(116), target=116+np.arange(116)%16,
                   synapses=np.full(116, 300))
    populations = dict(observation_size=29,
                       input_populations={str(i): [2*i, 2*i+1] for i in range(58)},
                       output_populations={t: [116+2*i, 117+2*i] for i,t in enumerate(FlyLangVM.ACTIONS)})
    core = PopulationCore(circuit, populations, ["acetylcholine"]*132, signs={"acetylcholine":1},
                          scale=1, input_current=500)
    core.readout.weights[:] = np.random.default_rng(9).normal(0, 0.1, core.readout.weights.shape)
    weights, matrix = core.readout.weights.copy(), core.base_matrix.data.copy()
    rng_before = json.dumps(core.rng.bit_generator.state)
    tasks = make_tasks(2, "mixed_same_cue", 6, 9)
    a, _ = evaluate_tasks(core, tasks, seed=17, control=ActivityControl("zero", 8),
                          folder=tmp_path/"a", duration_ms=12)
    b, _ = evaluate_tasks(core, tasks, seed=17, control=ActivityControl("zero", 8),
                          folder=tmp_path/"b", duration_ms=12)
    assert a == b and a["episodes"] == 6 and a["weights_unchanged"]
    assert a["numerically_safe"] and core.readout.updates == 0
    np.testing.assert_array_equal(weights, core.readout.weights)
    np.testing.assert_array_equal(matrix, core.base_matrix.data)
    assert rng_before == json.dumps(core.rng.bit_generator.state)
    with np.load(tmp_path/"a"/"activity.npz") as stored:
        assert not stored["used"].any()
        assert len(stored["positions"]) == a["decisions"]
    assert (tmp_path/"a"/"episodes.jsonl").read_text() == (tmp_path/"b"/"episodes.jsonl").read_text()
