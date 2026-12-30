import json

import numpy as np
import pytest
import yaml

from flycore import FlyCore
from flycore.connectome import ConnectomeGraph
from flycore.connectome_data import EDGE_DTYPE, ConnectomeArchive, map_ids
from flycore.subgraph import build_subgraph, load_neuron_ids, load_subgraph_spec
from tests.conftest import EXPECTED_EDGES

SIGNS = dict(acetylcholine=1, gaba=-1, glutamate=-1)


def test_map_ids_is_exact_and_never_returns_out_of_range_indices():
    ids = np.array([10, 20, 40, 60], dtype=np.int64)
    indices, valid = map_ids(ids, np.array([20, 5, 60, 70, 41, 10]))
    assert valid.tolist() == [True, False, True, False, False, True]
    assert indices[valid].tolist() == [1, 3, 0]


def test_archive_opens_and_reads_edges_through_memmap(archive_folder):
    archive = ConnectomeArchive(archive_folder, verify=True)
    assert archive.neuron_ids.tolist() == [10, 20, 40, 60]
    assert archive.num_edges == 4 and archive.edges.dtype == EDGE_DTYPE
    assert isinstance(archive.edges, np.memmap)
    rows = [tuple(map(int, row)) for batch in archive.iter_edges(batch_size=3) for row in batch]
    assert rows == EXPECTED_EDGES
    with pytest.raises(ValueError, match="batch size"):
        list(archive.iter_edges(batch_size=0))


def test_archive_rejects_corrupt_or_inconsistent_files(archive_folder, tmp_path):
    with (archive_folder / "edges.bin").open("ab") as handle:
        handle.write(b"\0")
    with pytest.raises(ValueError, match="edge size"):
        ConnectomeArchive(archive_folder)
    with (archive_folder / "edges.bin").open("r+b") as handle:
        handle.truncate(4 * EDGE_DTYPE.itemsize)
        handle.seek(0)
        handle.write(b"\xff" * 4)  # source index far beyond the neuron count
    ConnectomeArchive(archive_folder)  # size still matches; only verify=True inspects content
    with pytest.raises(ValueError, match="checksum mismatch"):
        ConnectomeArchive(archive_folder, verify=True)
    meta = json.loads((archive_folder / "graph_meta.json").read_text(encoding="utf-8"))
    meta["format_version"] = 2
    (archive_folder / "graph_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="archive version"):
        ConnectomeArchive(archive_folder)


def test_subgraph_applies_declared_signs_and_scale_with_global_ids(archive_folder):
    archive = ConnectomeArchive(archive_folder)
    graph, projection = archive.simulation_subgraph([20, 10], transmitter_signs=SIGNS, weight_scale=0.5)
    assert isinstance(graph, ConnectomeGraph)
    assert graph.neuron_ids == [10, 20]
    assert sorted(graph.edges) == [(10, 20, 2.5, 1), (20, 10, 1.5, -1)]
    assert projection["selected_neurons"] == 2 and projection["retained_edges"] == 2
    assert projection["retained_synapse_count"] == 8 and projection["excluded_unknown_sign_edges"] == 0
    assert projection["weight_scale"] == 0.5 and projection["transmitter_signs"] == SIGNS


def test_subgraph_rejects_local_indices_and_unknown_global_ids(archive_folder):
    archive = ConnectomeArchive(archive_folder)
    for selection in ([0, 1], [10, 10], [10, 11], [], list(range(20))):
        with pytest.raises(ValueError):
            archive.simulation_subgraph(selection, transmitter_signs=SIGNS, weight_scale=1.0, max_neurons=10)
    with pytest.raises(ValueError, match="scale"):
        archive.simulation_subgraph([10], transmitter_signs=SIGNS, weight_scale=0.0)
    with pytest.raises(ValueError, match="signs"):
        archive.simulation_subgraph([10], transmitter_signs=dict(gaba=0), weight_scale=1.0)


def test_unknown_transmitter_is_rejected_or_explicitly_excluded(archive_folder):
    archive = ConnectomeArchive(archive_folder)
    # Neuron 40 has no transmitter record, so its self edge has an unknown sign.
    with pytest.raises(ValueError, match="unknown transmitter"):
        archive.simulation_subgraph([20, 40], transmitter_signs=SIGNS, weight_scale=1.0)
    graph, projection = archive.simulation_subgraph([20, 40], transmitter_signs=SIGNS, weight_scale=1.0,
                                                    unknown="exclude")
    assert graph.edges == [(20, 40, 6.0, -1)]
    assert graph.neuron_ids == [20, 40]
    assert projection["excluded_unknown_sign_edges"] == 1 and projection["unknown_policy"] == "exclude"
    # "unclear" is unknown unless the config maps it, but only outgoing edges need a sign:
    # neuron 60 (unclear) has no edges, so rejecting is not triggered by its label alone.
    graph, projection = archive.simulation_subgraph([10, 20, 60], transmitter_signs=SIGNS, weight_scale=1.0)
    assert 60 in graph.neuron_ids and graph.num_edges == 2 and projection["excluded_unknown_sign_edges"] == 0
    with pytest.raises(ValueError, match="unknown transmitter"):
        archive.simulation_subgraph([10, 20, 40, 60], transmitter_signs=SIGNS, weight_scale=1.0)


def write_spec(path, archive_folder, **overrides):
    spec = dict(archive=str(archive_folder), neurons=dict(ids=[10, 20, 40, 60]), transmitter_signs=dict(SIGNS),
                unknown_transmitters="exclude", weight_scale=0.5, input_neurons=[10, 60], action_neurons=[20, 40])
    spec.update(overrides)
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return path


def test_subgraph_config_builds_graph_and_provenance(archive_folder, tmp_path):
    spec = load_subgraph_spec(write_spec(tmp_path / "sub.yaml", archive_folder))
    graph, projection = build_subgraph(spec, verify_archive=True)
    assert graph.neuron_ids == [10, 20, 40, 60]
    assert sorted(graph.edges) == [(10, 20, 2.5, 1), (20, 10, 1.5, -1), (20, 40, 3.0, -1)]
    assert projection["input_neurons"] == [10, 60] and projection["action_neurons"] == [20, 40]
    assert projection["subgraph_config"].endswith("sub.yaml") and projection["excluded_unknown_sign_edges"] == 1
    agent = FlyCore({}, graph=graph, observation_size=1, actions=("a", "b"),
                    input_neurons=spec["input_neurons"], action_neurons=spec["action_neurons"], seed=1)
    assert agent.input_ids == [10, 60] and agent.action_ids == [20, 40]
    assert agent.weights.tolist() == [abs(w) for _, _, w, _ in graph.edges]
    assert agent.signs.tolist() == [s for _, _, _, s in graph.edges]


def test_subgraph_config_resolves_relative_paths_and_ids_files(archive_folder, tmp_path):
    folder = tmp_path / "configs"
    folder.mkdir()
    np.save(folder / "ids.npy", np.array([10, 20], dtype=np.int64))
    (folder / "ids.json").write_text("[10, 20]", encoding="utf-8")
    (folder / "ids.txt").write_text("10\n20\n", encoding="utf-8")
    for name in ("ids.npy", "ids.json", "ids.txt"):
        assert load_neuron_ids(name, folder) == [10, 20]
        spec = load_subgraph_spec(write_spec(folder / "sub.yaml", archive_folder, neurons=dict(ids_file=name),
                                             input_neurons=[10], action_neurons=[20]))
        assert spec["neuron_ids"] == [10, 20]
    relative = write_spec(folder / "rel.yaml", "../processed", neurons=dict(ids=[10, 20]),
                          input_neurons=[10], action_neurons=[20])
    assert load_subgraph_spec(relative)["archive"] == archive_folder.resolve()


@pytest.mark.parametrize("override,message", [
    (dict(neurons=dict(ids=[0, 1]), input_neurons=[0], action_neurons=[1]), "distinct archive IDs"),
    (dict(neurons=dict(ids=[10, 20], ids_file="x.json")), "exactly one"),
    (dict(neurons=dict(ids=[10, 10])), "unique"),
    (dict(neurons=dict(ids=["10"])), "integers"),
    (dict(transmitter_signs=dict(gaba=0)), "-1 or 1"),
    (dict(transmitter_signs={}), "-1 or 1"),
    (dict(unknown_transmitters="guess"), "reject or exclude"),
    (dict(weight_scale=-1), "positive"),
    (dict(weight_scale=True), "positive"),
    (dict(input_neurons=[10, 20]), "distinct members"),
    (dict(action_neurons=[999]), "distinct members"),
    (dict(extra=1), "unknown"),
])
def test_subgraph_config_rejects_invalid_declarations(archive_folder, tmp_path, override, message):
    path = write_spec(tmp_path / "bad.yaml", archive_folder, **override)
    with pytest.raises(ValueError, match=message):
        build_subgraph(load_subgraph_spec(path))


def test_subgraph_config_requires_every_assumption_to_be_declared(archive_folder, tmp_path):
    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(dict(archive=str(archive_folder), neurons=dict(ids=[10]))), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_subgraph_spec(path)
