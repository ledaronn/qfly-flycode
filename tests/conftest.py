"""Shared fixtures: a tiny fake MaleCNS raw dataset with a valid download receipt."""

import json

import pyarrow as pa
import pyarrow.feather as feather
import pytest

from experiments.download_connectome import file_checksums

RAW_FILES = dict(
    annotations="body-annotations-male-cns-v1.0-minconf-0.5.feather",
    neurotransmitters="body-neurotransmitters-male-cns-v1.0.feather",
    connections="connectome-weights-male-cns-v1.0-minconf-0.5.feather",
)

# Traced: 10, 20, 40, 60 (60 has no edges). 30 is Orphan, 50 has no status.
ANNOTATIONS = dict(
    bodyId=[10, 20, 30, 40, 50, 60],
    status=["Traced", "Traced", "Orphan", "Traced", None, "Traced"],
    type=["A", "B", "C", "D", None, "F"],
    instance=["A_L", "B_R", "C_L", "D_R", None, "F_M"],
    superclass=["cb_intrinsic", "cb_intrinsic", "ol_intrinsic", "descending_neuron", None, "cb_sensory"],
    somaSide=["L", "R", "L", "R", None, "M"],
    ignored=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
)
# 40 has no transmitter record; 99 is not annotated at all.
TRANSMITTERS = dict(
    body=[10, 20, 30, 60, 99],
    consensus_nt=["acetylcholine", "gaba", "glutamate", "unclear", "gaba"],
    predicted_nt_confidence=[0.9, 0.8, 0.7, 0.3, 0.5],
    other=[1, 2, 3, 4, 5],
)
CONNECTIONS = dict(
    body_pre=[10, 20, 10, 30, 40, 50, 20],
    body_post=[20, 10, 30, 40, 40, 10, 40],
    weight=[5, 3, 7, 2, 1, 4, 6],
)
# Retained (both endpoints Traced): (10,20,5) (20,10,3) (40,40,1) (20,40,6)
EXPECTED_EDGES = [(0, 1, 5), (1, 0, 3), (2, 2, 1), (1, 2, 6)]


def write_raw_dataset(folder, *, annotations=ANNOTATIONS, transmitters=TRANSMITTERS,
                      connections=CONNECTIONS, chunksize=2):
    folder.mkdir(parents=True, exist_ok=True)
    tables = dict(annotations=annotations, neurotransmitters=transmitters, connections=connections)
    files = []
    for role, name in RAW_FILES.items():
        feather.write_feather(pa.table(tables[role]), str(folder / name), chunksize=chunksize)
        hashes = file_checksums(folder / name)
        files.append(dict(role=role, name=name, url="https://storage.googleapis.com/fake/" + name,
                          generation="1", **hashes))
    receipt = dict(dataset="MaleCNS", version="1.0", source_page="https://example.test/download/",
                   license="CC-BY-4.0", attribution="test", files=files, verified_at="2026-09-21T00:00:00+00:00")
    (folder / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return folder


@pytest.fixture
def raw_dataset(tmp_path):
    return write_raw_dataset(tmp_path / "raw")


@pytest.fixture
def archive_folder(raw_dataset, tmp_path):
    from experiments.preprocess_connectome import preprocess
    output = tmp_path / "processed"
    preprocess(raw_dataset, output)
    return output
