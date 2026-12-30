"""Health report and population summaries for a connectome archive.

Reads ``edges.bin`` in bounded batches through the memmap and never builds
per-edge Python objects. The report is descriptive input for choosing a
subgraph; it does not select neurons or decide signs.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from flycore.connectome_data import ConnectomeArchive

KNOWN_SIGN_LABELS = ("acetylcholine", "gaba", "glutamate")
PERCENTILES = (1, 5, 25, 50, 75, 95, 99)


def summarize(values):
    values = np.asarray(values)
    if values.size == 0:
        return dict(count=0)
    percentiles = np.percentile(values, PERCENTILES)
    return dict(count=int(values.size), min=int(values.min()), max=int(values.max()),
                mean=float(values.mean()), median=float(np.median(values)),
                percentiles={str(p): float(v) for p, v in zip(PERCENTILES, percentiles)},
                zeros=int((values == 0).sum()))


def weight_histogram(archive):
    """Exact synapse-count histogram accumulated batch by batch."""
    histogram = np.zeros(1, dtype=np.int64)
    for batch in archive.iter_edges():
        counts = batch["synapses"]
        if counts.size == 0:
            continue
        top = int(counts.max())
        if top >= histogram.size:
            histogram = np.concatenate((histogram, np.zeros(top + 1 - histogram.size, dtype=np.int64)))
        histogram += np.bincount(counts.astype(np.int64), minlength=histogram.size)
    return histogram


def histogram_summary(histogram):
    total = int(histogram.sum())
    if total == 0:
        return dict(count=0)
    nonzero = np.flatnonzero(histogram)
    cumulative = np.cumsum(histogram)
    values = np.arange(histogram.size)

    def value_at_rank(rank):  # 0-based rank in the sorted multiset
        return int(np.searchsorted(cumulative, rank, side="right"))

    def quantile(fraction):  # linear interpolation, matching numpy's default percentile
        position = fraction * (total - 1)
        lower, upper = int(np.floor(position)), int(np.ceil(position))
        low, high = value_at_rank(lower), value_at_rank(upper)
        return low + (high - low) * (position - lower)

    return dict(count=total, min=int(nonzero[0]), max=int(nonzero[-1]),
                mean=float((values * histogram).sum() / total), median=float(quantile(0.5)),
                percentiles={str(p): float(quantile(p / 100)) for p in PERCENTILES},
                top_values={str(v): int(histogram[v]) for v in nonzero[:10]})


def degrees(archive):
    n = len(archive.neuron_ids)
    in_degree, out_degree = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    in_synapses, out_synapses = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    self_edges = 0
    for batch in archive.iter_edges():
        source, target = batch["source"].astype(np.int64), batch["target"].astype(np.int64)
        synapses = batch["synapses"].astype(np.int64)
        out_degree += np.bincount(source, minlength=n)
        in_degree += np.bincount(target, minlength=n)
        out_synapses += np.bincount(source, weights=synapses, minlength=n).astype(np.int64)
        in_synapses += np.bincount(target, weights=synapses, minlength=n).astype(np.int64)
        self_edges += int((source == target).sum())
    return dict(in_degree=in_degree, out_degree=out_degree, in_synapses=in_synapses,
                out_synapses=out_synapses, self_edges=self_edges)


def population_tables(archive, degree, *, top=30):
    table = pq.read_table(archive.folder / "neurons.parquet",
                          columns=["bodyId", "superclass", "somaSide", "type", "consensus_nt"]).to_pydict()
    nt = ["missing" if value is None else value for value in table["consensus_nt"]]
    superclass = ["None" if value is None else value for value in table["superclass"]]
    known = np.array([label in KNOWN_SIGN_LABELS for label in nt])
    connected = (degree["in_degree"] > 0) | (degree["out_degree"] > 0)
    per_superclass = {}
    for name in sorted(set(superclass), key=lambda s: (-superclass.count(s), s)):
        mask = np.array([value == name for value in superclass])
        per_superclass[name] = dict(
            neurons=int(mask.sum()), connected=int((mask & connected).sum()),
            known_sign=int((mask & known).sum()),
            transmitters=dict(Counter(label for label, m in zip(nt, mask) if m)),
            median_out_degree=float(np.median(degree["out_degree"][mask])) if mask.any() else 0.0,
            median_in_degree=float(np.median(degree["in_degree"][mask])) if mask.any() else 0.0,
        )
    return dict(
        transmitters=dict(Counter(nt)),
        neurons_with_known_sign=int(known.sum()),
        neurons_with_unknown_sign=int((~known).sum()),
        connected_neurons_with_unknown_sign=int((connected & ~known).sum()),
        soma_side=dict(Counter("None" if v is None else v for v in table["somaSide"])),
        superclass=per_superclass,
        top_types=dict(Counter("None" if v is None else v for v in table["type"]).most_common(top)),
    )


def inspect(folder, *, top=30, verify=False):
    archive = ConnectomeArchive(folder, verify=verify)
    meta = archive.metadata
    degree = degrees(archive)
    histogram = weight_histogram(archive)
    report = dict(
        archive=str(Path(folder)), dataset=meta["dataset"], version=meta["version"],
        population_filter=meta["population_filter"], num_neurons=meta["num_neurons"], num_edges=meta["num_edges"],
        retained_synapse_count=meta["retained_synapse_count"], raw_synapse_count=meta["raw_synapse_count"],
        excluded_connection_rows=meta["excluded_connection_rows"],
        isolated_neurons=int(((degree["in_degree"] == 0) & (degree["out_degree"] == 0)).sum()),
        self_edges=degree["self_edges"], neurons_missing_nt_record=meta["neurons_missing_nt_record"],
        edge_weight=histogram_summary(histogram),
        in_degree=summarize(degree["in_degree"]), out_degree=summarize(degree["out_degree"]),
        in_synapses=summarize(degree["in_synapses"]), out_synapses=summarize(degree["out_synapses"]),
        population=population_tables(archive, degree, top=top),
        notes=["Edge weights are raw synapse counts from the publisher; no scaling or sign was applied.",
               "known_sign counts only acetylcholine/gaba/glutamate labels; mapping them to +1/-1 is a config decision.",
               "This report does not select a subgraph or input/output populations."],
    )
    if report["isolated_neurons"] != meta["isolated_neurons"] or degree["self_edges"] != meta.get("self_edges", degree["self_edges"]):
        raise ValueError("archive metadata disagrees with edge contents")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, help="Write the JSON report here (default: print only)")
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--verify", action="store_true", help="Also verify archive checksums and edge ranges")
    args = parser.parse_args(argv)
    report = inspect(args.archive, top=args.top, verify=args.verify)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    brief = {key: report[key] for key in ("num_neurons", "num_edges", "retained_synapse_count", "isolated_neurons",
                                          "self_edges", "neurons_missing_nt_record")}
    brief["edge_weight"] = {k: report["edge_weight"][k] for k in ("min", "median", "max") if k in report["edge_weight"]}
    brief["transmitters"] = report["population"]["transmitters"]
    brief["neurons_with_unknown_sign"] = report["population"]["neurons_with_unknown_sign"]
    print(json.dumps(brief, indent=2))
    return report


if __name__ == "__main__":
    main()
