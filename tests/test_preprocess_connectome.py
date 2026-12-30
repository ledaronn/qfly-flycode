import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from experiments.preprocess_connectome import preprocess
from flycore.connectome_data import EDGE_DTYPE, sha256_file
from tests.conftest import EXPECTED_EDGES, RAW_FILES, write_raw_dataset


def read_edges(folder):
    return np.fromfile(folder / "edges.bin", dtype=EDGE_DTYPE)


def test_only_traced_neurons_are_selected_and_sorted(archive_folder):
    ids = np.load(archive_folder / "neuron_ids.npy")
    assert ids.dtype == np.int64 and ids.tolist() == [10, 20, 40, 60]
    neurons = pq.read_table(archive_folder / "neurons.parquet").to_pydict()
    assert neurons["bodyId"] == [10, 20, 40, 60]
    assert set(neurons["status"]) == {"Traced"}
    assert "ignored" not in neurons
    meta = json.loads((archive_folder / "graph_meta.json").read_text(encoding="utf-8"))
    assert meta["population_filter"] == dict(status="Traced")
    assert meta["annotation_status_counts"] == {"Traced": 4, "Orphan": 1, "None": 1}


def test_edges_use_local_indices_and_exact_dtype(archive_folder):
    edges = read_edges(archive_folder)
    assert edges.dtype == EDGE_DTYPE and EDGE_DTYPE.itemsize == 16
    assert [tuple(map(int, row)) for row in edges] == EXPECTED_EDGES
    assert (archive_folder / "edges.bin").stat().st_size == len(EXPECTED_EDGES) * 16
    # Local indices, never global body IDs: every endpoint is below the neuron count.
    assert edges["source"].max() < 4 and edges["target"].max() < 4
    meta = json.loads((archive_folder / "graph_meta.json").read_text(encoding="utf-8"))
    assert [tuple(item) for item in meta["edge_dtype"]] == EDGE_DTYPE.descr
    assert "0-based positions" in meta["edge_index_interpretation"]


def test_transmitters_are_matched_by_body_id_and_missing_records_counted(archive_folder):
    neurons = pq.read_table(archive_folder / "neurons.parquet").to_pydict()
    assert neurons["consensus_nt"] == ["acetylcholine", "gaba", None, "unclear"]
    assert neurons["predicted_nt_confidence"] == [0.9, 0.8, None, 0.3]
    meta = json.loads((archive_folder / "graph_meta.json").read_text(encoding="utf-8"))
    assert meta["neurons_missing_nt_record"] == 1
    assert meta["consensus_nt_counts"] == {"acetylcholine": 1, "gaba": 1, "None": 1, "unclear": 1}


def test_graph_meta_counts_are_exact(archive_folder):
    meta = json.loads((archive_folder / "graph_meta.json").read_text(encoding="utf-8"))
    assert meta["format_version"] == 1 and meta["dataset"] == "MaleCNS" and meta["version"] == "1.0"
    assert meta["num_neurons"] == 4 and meta["num_edges"] == 4
    assert meta["raw_connection_rows"] == 7 and meta["excluded_connection_rows"] == 3
    assert meta["raw_synapse_count"] == 28 and meta["retained_synapse_count"] == 15
    assert meta["self_edges"] == 1 and meta["isolated_neurons"] == 1
    assert meta["license"] == "CC-BY-4.0" and [f["role"] for f in meta["source_files"]] == list(RAW_FILES)
    for name in ("edges.bin", "neuron_ids.npy", "neurons.parquet"):
        assert meta["sha256"][name] == sha256_file(archive_folder / name)
    assert "no scaling" in meta["weight_interpretation"]


def test_preprocess_is_deterministic(raw_dataset, tmp_path):
    first = preprocess(raw_dataset, tmp_path / "one")
    second = preprocess(raw_dataset, tmp_path / "two")
    assert first == second
    assert (tmp_path / "one/edges.bin").read_bytes() == (tmp_path / "two/edges.bin").read_bytes()
    assert (tmp_path / "one/neuron_ids.npy").read_bytes() == (tmp_path / "two/neuron_ids.npy").read_bytes()
    assert pq.read_table(tmp_path / "one/neurons.parquet").equals(pq.read_table(tmp_path / "two/neurons.parquet"))


def test_status_filter_is_configurable(raw_dataset, tmp_path):
    meta = preprocess(raw_dataset, tmp_path / "orphan", status="Orphan")
    assert meta["num_neurons"] == 1 and meta["num_edges"] == 0 and meta["isolated_neurons"] == 1
    assert np.load(tmp_path / "orphan/neuron_ids.npy").tolist() == [30]
    with pytest.raises(ValueError, match="nonempty"):
        preprocess(raw_dataset, tmp_path / "none", status="Missing")


def test_preprocess_refuses_existing_output_and_leaves_no_partial_archive(raw_dataset, tmp_path):
    output = tmp_path / "out"
    preprocess(raw_dataset, output)
    with pytest.raises(FileExistsError):
        preprocess(raw_dataset, output)
    assert not (tmp_path / "out.part").exists()


def test_preprocess_rejects_modified_raw_file(raw_dataset, tmp_path):
    path = raw_dataset / RAW_FILES["connections"]
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="size mismatch"):
        preprocess(raw_dataset, tmp_path / "out")
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.part").exists()


def test_preprocess_rejects_wrong_dataset_receipt(raw_dataset, tmp_path):
    receipt = json.loads((raw_dataset / "manifest.json").read_text(encoding="utf-8"))
    receipt["version"] = "2.0"
    (raw_dataset / "manifest.json").write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="MaleCNS v1.0"):
        preprocess(raw_dataset, tmp_path / "out")


def test_preprocess_rejects_duplicate_transmitter_records(tmp_path):
    transmitters = dict(body=[10, 10], consensus_nt=["gaba", "gaba"], predicted_nt_confidence=[0.5, 0.5], other=[1, 1])
    raw = write_raw_dataset(tmp_path / "raw", transmitters=transmitters)
    with pytest.raises(ValueError, match="duplicate neurotransmitter"):
        preprocess(raw, tmp_path / "out")


def test_preprocess_rejects_nonpositive_weights(tmp_path):
    connections = dict(body_pre=[10, 20], body_post=[20, 10], weight=[0, 3])
    raw = write_raw_dataset(tmp_path / "raw", connections=connections)
    with pytest.raises(ValueError, match="invalid weight"):
        preprocess(raw, tmp_path / "out")


def test_failed_preprocess_removes_its_staging_folder(tmp_path):
    connections = dict(body_pre=[10, 20], body_post=[20, 10], weight=[5, -3])
    raw = write_raw_dataset(tmp_path / "raw", connections=connections)
    with pytest.raises(ValueError, match="invalid weight"):
        preprocess(raw, tmp_path / "out")
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.part").exists()
