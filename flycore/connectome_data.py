"""Memory-bounded storage for measured connectivity, separate from LIF weights."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .connectome import ConnectomeGraph

EDGE_DTYPE = np.dtype([("source", "<u4"), ("target", "<u4"), ("synapses", "<u8")])


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def map_ids(ids, values):
    """Exact integer lookup; return dense indices and membership flags."""
    indices = np.searchsorted(ids, values)
    valid = indices < len(ids)
    valid[valid] &= ids[indices[valid]] == values[valid]
    return indices, valid


class ConnectomeArchive:
    """Read a completed archive without making millions of Python edge objects."""

    def __init__(self, folder, *, verify=False):
        self.folder = Path(folder)
        self.metadata = json.loads((self.folder / "graph_meta.json").read_text(encoding="utf-8"))
        if self.metadata.get("format_version") != 1:
            raise ValueError("unsupported connectome archive version")
        self.neuron_ids = np.load(self.folder / "neuron_ids.npy", mmap_mode="r", allow_pickle=False)
        if (self.neuron_ids.dtype != np.dtype("int64") or self.neuron_ids.ndim != 1
                or len(self.neuron_ids) != self.metadata["num_neurons"] or len(self.neuron_ids) == 0
                or np.any(self.neuron_ids[1:] <= self.neuron_ids[:-1])):
            raise ValueError("archive neuron IDs must be sorted unique int64 values")
        self.num_edges = self.metadata["num_edges"]
        if type(self.num_edges) is not int or self.num_edges < 0:
            raise ValueError("invalid edge count")
        path = self.folder / "edges.bin"
        if path.stat().st_size != self.num_edges * EDGE_DTYPE.itemsize:
            raise ValueError("archive edge size does not match metadata")
        self.edges = (np.memmap(path, dtype=EDGE_DTYPE, mode="r", shape=(self.num_edges,))
                      if self.num_edges else np.empty(0, dtype=EDGE_DTYPE))
        if verify:
            for name in ("edges.bin", "neuron_ids.npy", "neurons.parquet"):
                if sha256_file(self.folder / name) != self.metadata["sha256"][name]:
                    raise ValueError(f"archive checksum mismatch: {name}")
            for batch in self.iter_edges():
                if (np.any(batch["source"] >= len(self.neuron_ids))
                        or np.any(batch["target"] >= len(self.neuron_ids))
                        or np.any(batch["synapses"] == 0)):
                    raise ValueError("archive contains invalid edges")

    def iter_edges(self, batch_size=65536):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch size must be a positive integer")
        for start in range(0, self.num_edges, batch_size):
            yield self.edges[start:start + batch_size]

    def simulation_subgraph(self, neuron_ids, *, transmitter_signs, weight_scale,
                            unknown="reject", max_neurons=10000):
        """Explicitly project an induced subgraph into a simplified signed LIF model.

        Synapse counts in the archive remain unchanged. Unknown/modulatory NTs
        require rejection or explicit edge exclusion; neither is inferred.
        """
        import pyarrow.parquet as pq
        selected = np.asarray(neuron_ids)
        if selected.dtype.kind not in "iu" or selected.ndim != 1 or not 0 < len(selected) <= max_neurons:
            raise ValueError("select between 1 and max_neurons integer neuron IDs")
        selected = np.sort(selected)
        indices, valid = map_ids(self.neuron_ids, selected)
        if not valid.all() or np.any(selected[1:] == selected[:-1]):
            raise ValueError("selected neurons must be distinct archive IDs")
        if not np.isfinite(weight_scale) or weight_scale <= 0 or unknown not in ("reject", "exclude"):
            raise ValueError("invalid scale or unknown transmitter policy")
        if any(sign not in (-1, 1) for sign in transmitter_signs.values()):
            raise ValueError("transmitter signs must be -1 or 1")
        nt = pq.read_table(self.folder / "neurons.parquet", columns=["consensus_nt"])["consensus_nt"].to_pylist()
        signs = np.array([transmitter_signs.get(value, 0) for value in nt], dtype=np.int8)
        included = np.zeros(len(self.neuron_ids), dtype=bool)
        included[indices] = True
        edges, excluded, kept_synapses = [], 0, 0
        for batch in self.iter_edges():
            within = included[batch["source"]] & included[batch["target"]]
            chosen = batch[within]
            known = signs[chosen["source"]] != 0
            excluded += int((~known).sum())
            if not known.all() and unknown == "reject":
                raise ValueError("subgraph contains edges with unknown transmitter signs")
            for source, target, count in chosen[known]:
                count = int(count)
                edges.append((int(self.neuron_ids[source]), int(self.neuron_ids[target]),
                              count * weight_scale, int(signs[source])))
                kept_synapses += count
        graph = ConnectomeGraph(edges, neuron_ids=[int(i) for i in selected])
        projection = dict(dataset=self.metadata["dataset"], version=self.metadata["version"],
                          archive=str(self.folder), selected_neurons=len(selected),
                          retained_edges=len(edges), retained_synapse_count=kept_synapses,
                          excluded_unknown_sign_edges=excluded, unknown_policy=unknown,
                          transmitter_signs=transmitter_signs, weight_scale=weight_scale,
                          interpretation="Engineering subgraph; signs and scale are simulation assumptions.")
        return graph, projection
