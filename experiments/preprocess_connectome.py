"""Stream MaleCNS tables into an exact-count graph of explicitly selected neurons.

The archive keeps raw integer synapse counts and global body IDs. No sign,
scale or population choice is made here; those are simulation assumptions
declared later in a subgraph config (see ``flycore/subgraph.py``).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from flycore.connectome_data import EDGE_DTYPE, map_ids, sha256_file
from .download_connectome import validate_file

ARCHIVE_FILES = ("edges.bin", "neuron_ids.npy", "neurons.parquet")
NEURON_COLUMNS = ["bodyId", "status", "type", "instance", "superclass", "somaSide"]


def batches(path):
    """Yield record batches from a Feather/IPC file without loading it whole."""
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_file(source)
        for index in range(reader.num_record_batches):
            yield reader.get_batch(index)


def integers(batch, name, *, positive=False):
    column = batch.column(name)
    if not pa.types.is_integer(column.type) or column.null_count:
        raise ValueError(f"{name} must contain nonnull integers")
    values = column.to_numpy(zero_copy_only=False)
    if np.any(values < (1 if positive else 0)):
        raise ValueError(f"invalid {name}")
    return values


def verified_receipt(raw):
    """Load manifest.json and prove every raw file still matches the download receipt."""
    receipt = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    if receipt.get("dataset") != "MaleCNS" or receipt.get("version") != "1.0":
        raise ValueError("expected MaleCNS v1.0 manifest")
    files = {spec["role"]: spec for spec in receipt["files"]}
    for role in ("annotations", "neurotransmitters", "connections"):
        if role not in files:
            raise ValueError(f"manifest receipt lacks the {role} file")
        spec = files[role]
        if Path(spec["name"]).name != spec["name"]:
            raise ValueError("invalid source filename")
        actual = validate_file(raw / spec["name"], spec)
        if actual["sha256"] != spec.get("sha256"):
            raise ValueError(f"raw file differs from download receipt: {spec['name']}")
    return receipt, files


def select_neurons(annotation_path, status):
    annotations = feather.read_table(annotation_path, columns=NEURON_COLUMNS)
    integers(annotations, "bodyId", positive=True)
    statuses = Counter(annotations["status"].to_pylist())
    selected = annotations.filter(pc.equal(annotations["status"], status)).sort_by([("bodyId", "ascending")])
    ids = selected["bodyId"].to_numpy().astype(np.int64)
    if not len(ids) or np.any(ids[1:] <= ids[:-1]) or len(ids) > np.iinfo(np.uint32).max:
        raise ValueError(f"selected neuron IDs must be nonempty and unique (status={status!r})")
    return selected, ids, statuses


def attach_transmitters(selected, ids, transmitter_path):
    nt_values, confidence_values = [None] * len(ids), [None] * len(ids)
    nt_seen = np.zeros(len(ids), dtype=bool)
    for batch in batches(transmitter_path):
        body = integers(batch, "body", positive=True)
        indices, valid = map_ids(ids, body)
        matched = indices[valid]
        if nt_seen[matched].any() or len(np.unique(matched)) != len(matched):
            raise ValueError("duplicate neurotransmitter records for selected neurons")
        nt_seen[matched] = True
        subset = batch.filter(pa.array(valid))
        for index, nt, confidence in zip(matched, subset.column("consensus_nt").to_pylist(),
                                          subset.column("predicted_nt_confidence").to_pylist()):
            nt_values[index], confidence_values[index] = nt, confidence
    selected = selected.append_column("consensus_nt", pa.array(nt_values, type=pa.string()))
    selected = selected.append_column("predicted_nt_confidence", pa.array(confidence_values, type=pa.float64()))
    return selected, nt_values, nt_seen


def write_edges(connection_path, ids, handle):
    """Stream connections; keep only edges whose both endpoints are selected."""
    counts = dict(total_rows=0, kept_rows=0, total_synapses=0, kept_synapses=0, self_edges=0)
    in_degree, out_degree = np.zeros(len(ids), dtype=np.int64), np.zeros(len(ids), dtype=np.int64)
    for index, batch in enumerate(batches(connection_path)):
        pre, post = integers(batch, "body_pre", positive=True), integers(batch, "body_post", positive=True)
        weights = integers(batch, "weight", positive=True).astype(np.uint64)
        source, valid_source = map_ids(ids, pre)
        target, valid_target = map_ids(ids, post)
        keep = valid_source & valid_target
        edges = np.empty(int(keep.sum()), dtype=EDGE_DTYPE)
        edges["source"], edges["target"], edges["synapses"] = source[keep], target[keep], weights[keep]
        handle.write(edges.tobytes())
        out_degree += np.bincount(edges["source"], minlength=len(ids))
        in_degree += np.bincount(edges["target"], minlength=len(ids))
        counts["total_rows"] += len(batch)
        counts["kept_rows"] += len(edges)
        counts["total_synapses"] += int(weights.sum(dtype=np.uint64))
        counts["kept_synapses"] += int(edges["synapses"].sum(dtype=np.uint64))
        counts["self_edges"] += int((edges["source"] == edges["target"]).sum())
        if index % 200 == 0:
            print(f"Processed {counts['total_rows']:,} rows; retained {counts['kept_rows']:,}", flush=True)
    counts["isolated_neurons"] = int(((in_degree == 0) & (out_degree == 0)).sum())
    return counts


def preprocess(raw, output, *, status="Traced"):
    raw, output = Path(raw), Path(output)
    staging = output.with_name(output.name + ".part")
    if output.exists() or staging.exists():
        raise FileExistsError(f"output already exists: {output} (or its .part staging folder)")
    receipt, files = verified_receipt(raw)
    selected, ids, statuses = select_neurons(raw / files["annotations"]["name"], status)
    selected, nt_values, nt_seen = attach_transmitters(selected, ids, raw / files["neurotransmitters"]["name"])
    staging.mkdir(parents=True)
    try:
        np.save(staging / "neuron_ids.npy", ids, allow_pickle=False)
        pq.write_table(selected, staging / "neurons.parquet")
        with (staging / "edges.bin").open("wb") as handle:
            counts = write_edges(raw / files["connections"]["name"], ids, handle)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)  # only the folder this call created
        raise
    metadata = dict(format_version=1, dataset=receipt["dataset"], version=receipt["version"],
                    source_page=receipt["source_page"], license=receipt["license"],
                    attribution=receipt["attribution"], source_files=receipt["files"],
                    population_filter=dict(status=status), num_neurons=len(ids), num_edges=counts["kept_rows"],
                    annotation_status_counts={str(k): v for k, v in statuses.items()},
                    raw_connection_rows=counts["total_rows"],
                    excluded_connection_rows=counts["total_rows"] - counts["kept_rows"],
                    raw_synapse_count=counts["total_synapses"], retained_synapse_count=counts["kept_synapses"],
                    self_edges=counts["self_edges"], isolated_neurons=counts["isolated_neurons"],
                    neurons_missing_nt_record=int((~nt_seen).sum()),
                    consensus_nt_counts={str(k): v for k, v in Counter(nt_values).items()},
                    edge_dtype=EDGE_DTYPE.descr,
                    edge_index_interpretation="source/target are 0-based positions in neuron_ids.npy, not body IDs.",
                    weight_interpretation="Exact integer synapse counts; no scaling, clipping or sign inference.",
                    sha256={name: sha256_file(staging / name) for name in ARCHIVE_FILES})
    (staging / "graph_meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    staging.replace(output)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/malecns-v1.0"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/malecns-v1.0-traced"))
    parser.add_argument("--status", default="Traced")
    args = parser.parse_args(argv)
    result = preprocess(args.input, args.output, status=args.status)
    print(json.dumps({key: result[key] for key in ("num_neurons", "num_edges", "retained_synapse_count")}, indent=2))
    return result


if __name__ == "__main__":
    main()
