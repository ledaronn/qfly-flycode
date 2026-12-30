"""Choose connected, auditable MaleCNS candidates without training or random node cuts."""

import argparse
from collections import Counter
import heapq
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import yaml

from flycore.connectome_data import ConnectomeArchive, sha256_file
from flycore.flylang import FlyLangVM
from .inspect_connectome import degrees, summarize

SENSORY = {"cb_sensory", "ol_sensory", "vnc_sensory", "sensory_ascending", "sensory_descending", "visual_projection"}
OUTPUT = {"descending_neuron", "ascending_neuron", "cb_motor", "vnc_motor", "cb_efferent", "vnc_efferent"}
CENTRAL = {"cb_intrinsic", "vnc_intrinsic", "ol_intrinsic", "visual_centrifugal"}
KNOWN_NT = {"acetylcholine", "gaba", "histamine", "glutamate", "dopamine", "serotonin", "octopamine"}
POLICIES = {
    "conservative": {"acetylcholine": 1, "gaba": -1, "histamine": -1},
    "glutamate_inhibitory": {"acetylcholine": 1, "gaba": -1, "histamine": -1, "glutamate": -1},
    "unsigned_control": {name: 1 for name in sorted(KNOWN_NT)},
}


def topology_csr(archive, out_degree):
    """Fill CSR in bounded batches even if the source archive is not sorted."""
    n = len(archive.neuron_ids)
    indptr = np.r_[0, np.cumsum(out_degree)].astype(np.int32)
    indices = np.empty(archive.num_edges, dtype=np.int32)
    cursor = indptr[:-1].copy()
    for batch in archive.iter_edges():
        order = np.argsort(batch["source"], kind="stable")
        source, target = batch["source"][order], batch["target"][order]
        unique, starts, counts = np.unique(source, return_index=True, return_counts=True)
        within = np.arange(len(source)) - np.repeat(starts, counts)
        indices[cursor[source] + within] = target
        cursor[unique] += counts
    graph = csr_matrix((np.ones(len(indices), dtype=np.uint8), indices, indptr), shape=(n, n))
    graph.sort_indices()
    return graph


def component_summary(graph):
    result = {}
    for connection in ("weak", "strong"):
        count, labels = connected_components(graph, directed=True, connection=connection)
        sizes = np.bincount(labels)
        result[connection] = dict(count=int(count), largest_size=int(sizes.max()),
                                  largest_fraction=float(sizes.max() / graph.shape[0]))
    return result


def connected_growth(outgoing, incoming, allowed, score, size, *, seed, mode, groups=None):
    """Grow only through actual neighbors; size is exact, without trimming a node sample."""
    rng = np.random.default_rng(seed)
    tie = rng.random(len(allowed))
    eligible = np.flatnonzero(allowed)
    if len(eligible) < size:
        raise ValueError("component smaller than requested sample")
    root = int(rng.choice(eligible) if mode == "random" else eligible[np.argmax(score[eligible])])
    if mode == "pathway":
        choices = eligible[groups[eligible] == 2]
        root = int(choices[np.argmax(score[choices])])
    seen = np.zeros(len(allowed), dtype=bool)
    selected, group_counts = [], np.zeros(4, dtype=int)
    heaps = [[] for _ in range(4)]
    frontier = []

    def add(node):
        if not allowed[node] or seen[node]:
            return
        seen[node] = True
        if mode == "random":
            frontier.append(int(node))
        else:
            group = int(groups[node]) if mode == "pathway" else 0
            heapq.heappush(heaps[group], (-float(score[node]), tie[node], int(node)))

    add(root)
    targets = np.array([0.15, 0.70, 0.15, 0.0])
    while len(selected) < size:
        if mode == "random":
            if not frontier:
                raise ValueError("connected frontier exhausted")
            position = int(rng.integers(len(frontier)))
            node = frontier[position]
            frontier[position] = frontier[-1]
            frontier.pop()
        else:
            available = [g for g, heap in enumerate(heaps) if heap]
            if not available:
                raise ValueError("connected frontier exhausted")
            group = (max(available, key=lambda g: targets[g] * (len(selected) + 1) - group_counts[g])
                     if mode == "pathway" else 0)
            node = heapq.heappop(heaps[group])[2]
        selected.append(node)
        if mode == "pathway":
            group_counts[groups[node]] += 1
        for graph in (outgoing, incoming):
            for neighbor in graph.indices[graph.indptr[node]:graph.indptr[node + 1]]:
                add(neighbor)
    return np.sort(selected)


def extract(archive, selected):
    remap = np.full(len(archive.neuron_ids), -1, dtype=np.int32)
    remap[selected] = np.arange(len(selected))
    src, dst, count = [], [], []
    for batch in archive.iter_edges():
        source, target = remap[batch["source"]], remap[batch["target"]]
        keep = (source >= 0) & (target >= 0)
        src.append(source[keep]); dst.append(target[keep]); count.append(batch["synapses"][keep].copy())
    return np.concatenate(src), np.concatenate(dst), np.concatenate(count)


def choose_populations(ids, source, target, classes, transmitters, *, seed, input_size=8, output_size=16, max_tokens=8):
    if type(input_size) is not int or type(output_size) is not int or min(input_size, output_size) < 2:
        raise ValueError("input/output populations must each contain at least two neurons")
    n = len(ids)
    incoming, outgoing = np.bincount(target, minlength=n), np.bincount(source, minlength=n)
    rng = np.random.default_rng(seed)
    tie = rng.random(n)
    sensory = np.array([x in SENSORY for x in classes])
    output_like = np.array([x in OUTPUT for x in classes])
    known_source = np.array([x in KNOWN_NT for x in transmitters])
    # Allocate sensory neurons first, then disjoint output neurons. Priorities
    # are annotations first and connectivity second; fallback is disclosed.
    input_order = np.lexsort((tie, -outgoing / (incoming + 1), ~sensory))
    input_order = input_order[(outgoing[input_order] > 0) & known_source[input_order]]
    observation_size = 1 + 4 + 6 + max_tokens + 8 + 2
    channels = 2 * observation_size
    inputs = input_order[:channels * input_size]
    allowed = np.ones(n, dtype=bool); allowed[inputs] = False
    output_order = np.lexsort((tie, -incoming / (outgoing + 1), ~output_like))
    outputs = output_order[allowed[output_order] & (incoming[output_order] > 0)][:8 * output_size]
    if len(inputs) != channels * input_size or len(outputs) != 8 * output_size:
        raise ValueError("insufficient connected neurons for populations")
    # Striding distributes ranked neurons across channels/tokens.
    inputs = inputs.reshape(input_size, channels).T
    outputs = outputs.reshape(output_size, 8).T
    names = (["bias"] + [f"task_stage_{i}" for i in range(4)]
             + [f"example_{i}_{field}" for i in range(3) for field in ("input", "target")]
             + [f"program_position_{i}" for i in range(max_tokens)]
             + [f"previous_token_{action}" for action in FlyLangVM.ACTIONS]
             + ["previous_execution_status", "previous_reward"])
    return dict(seed=seed, observation_size=observation_size, max_tokens=max_tokens,
                input_population_size=input_size, output_population_size=output_size,
                input_populations={f"{polarity}:{name}": ids[population].tolist()
                                   for polarity, offset in (("positive", 0), ("negative", observation_size))
                                   for name, population in zip(names, inputs[offset:offset + observation_size])},
                output_populations={token: ids[population].tolist() for token, population in zip(FlyLangVM.ACTIONS, outputs)},
                input_sensory_neurons=int(sensory[inputs].sum()), input_fallback_neurons=int((~sensory[inputs]).sum()),
                output_related_neurons=int(output_like[outputs].sum()), output_fallback_neurons=int((~output_like[outputs]).sum()),
                selection="annotation priority, directional degree ratio, seeded ties, strided balanced assignment",
                readout_features="eight output population spike rates only; no direct sensory features")


def write_candidate_markdown(folder, report):
    lines = [f"# {report['name']}", "", "All weights below are unscaled integer synapse counts.", "",
             "| Metric | Value |", "|---|---:|"]
    for key in ("num_neurons", "num_edges", "synapse_count", "isolated_neurons", "unknown_nt_fraction", "input_candidates", "output_candidates"):
        lines.append(f"| {key} | {report[key]} |")
    for title in ("in_degree", "out_degree", "weight", "components", "nt_distribution", "superclass_distribution", "sign_policy_effects", "populations"):
        lines += ["", f"## {title}", "", "```json", json.dumps(report[title], indent=2, default=int), "```"]
    lines += ["", "Exact neuron assignments are in populations.json. These are engineering population mappings."]
    (Path(folder) / "report.md").write_text("\n".join(lines), encoding="utf-8")


def select_candidates(archive_path, raw_path, output, *, size=10000, seed=2026):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    archive = ConnectomeArchive(archive_path, verify=True)
    raw = Path(raw_path)
    manifest = json.loads((raw / "manifest.json").read_text())
    annotation = next(f for f in manifest["files"] if f["role"] == "annotations")
    if sha256_file(raw / annotation["name"]) != annotation["sha256"]:
        raise ValueError("annotation checksum mismatch")
    raw_table = feather.read_table(raw / annotation["name"])
    positions = pc.index_in(pa.array(archive.neuron_ids), value_set=raw_table["bodyId"])
    if positions.null_count:
        raise ValueError("archive IDs missing from raw annotations")
    table = raw_table.take(positions)
    stored = pq.read_table(archive.folder / "neurons.parquet", columns=["consensus_nt"])
    table = table.append_column("consensus_nt", stored["consensus_nt"])
    schema = {f.name: dict(type=str(f.type), nonnull=table.num_rows - table[f.name].null_count)
              for f in table.schema}
    (output / "annotation_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    classes = np.array(table["superclass"].to_pylist(), dtype=object)
    degree = degrees(archive)
    print("Building topology CSR", flush=True)
    graph = topology_csr(archive, degree["out_degree"])
    incoming = graph.T.tocsr()
    weak_n, weak = connected_components(graph, directed=True, connection="weak")
    strong_n, strong = connected_components(graph, directed=True, connection="strong")
    largest_weak, largest_strong = np.argmax(np.bincount(weak)), np.argmax(np.bincount(strong))
    full_components = dict(weak_count=int(weak_n), strong_count=int(strong_n),
                           largest_weak_size=int((weak == largest_weak).sum()),
                           largest_strong_size=int((strong == largest_strong).sum()))
    group = np.array([0 if x in SENSORY else 1 if x in CENTRAL else 2 if x in OUTPUT else 3 for x in classes])
    score = degree["in_degree"] + degree["out_degree"]
    reports = []
    for name, mode, allowed in (("connected_core", "core", strong == largest_strong),
                                 ("sensory_central_output", "pathway", weak == largest_weak),
                                 ("random_connected", "random", weak == largest_weak)):
        print(f"Selecting {name}", flush=True)
        selected = connected_growth(graph, incoming, allowed, score, size, seed=seed, mode=mode, groups=group)
        src, dst, counts = extract(archive, selected)
        folder = output / name; folder.mkdir()
        ids = np.asarray(archive.neuron_ids[selected])
        np.save(folder / "neuron_ids.npy", ids, allow_pickle=False)
        np.savez_compressed(folder / "circuit.npz", source=src, target=dst, synapses=counts, neuron_ids=ids)
        local = table.take(pa.array(selected))
        pq.write_table(local, folder / "neurons.parquet")
        nt, local_classes = local["consensus_nt"].to_pylist(), local["superclass"].to_pylist()
        adj = csr_matrix((np.ones(len(src)), (src, dst)), shape=(size, size))
        indegree, outdegree = np.bincount(dst, minlength=size), np.bincount(src, minlength=size)
        populations = choose_populations(ids, src, dst, local_classes, nt, seed=seed)
        (folder / "populations.json").write_text(json.dumps(populations, indent=2), encoding="utf-8")
        report = dict(name=name, seed=seed, selection_mode=mode, num_neurons=size, num_edges=len(src),
                      synapse_count=int(counts.sum()), isolated_neurons=int(((indegree + outdegree) == 0).sum()),
                      in_degree=summarize(indegree), out_degree=summarize(outdegree),
                      components=component_summary(adj), weight=summarize(counts),
                      nt_distribution=dict(Counter(str(x) for x in nt)),
                      unknown_nt_fraction=sum(x not in KNOWN_NT for x in nt) / size,
                      superclass_distribution=dict(Counter(str(x) for x in local_classes)),
                      input_candidates=sum(c in SENSORY and d > 0 for c, d in zip(local_classes, outdegree)),
                      output_candidates=sum(c in OUTPUT and d > 0 for c, d in zip(local_classes, indegree)),
                      populations={k: v for k, v in populations.items() if not k.endswith("populations")},
                      sign_policy_effects={})
        for policy, mapping in POLICIES.items():
            signs = np.array([mapping.get(x, 0) for x in nt])
            kept = signs[src] != 0
            signed_graph = csr_matrix((np.ones(int(kept.sum())), (src[kept], dst[kept])), shape=(size, size))
            report["sign_policy_effects"][policy] = dict(retained_edges=int(kept.sum()),
                retained_synapses=int(counts[kept].sum()), excluded_edges=int((~kept).sum()),
                components=component_summary(signed_graph))
        config = dict(schema_version=1, engine="population_candidate", dataset="MaleCNS", version="1.0", candidate=name,
                      archive=str(Path(archive_path).resolve()), circuit="circuit.npz", populations="populations.json",
                      selection=dict(strategy=mode, seed=seed, size=size),
                      sign_policy="pending_calibration", weight_model="pending_calibration", training_enabled=False,
                      source_archive_sha256=archive.metadata["sha256"], circuit_sha256=sha256_file(folder / "circuit.npz"))
        (folder / "candidate.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        (folder / "report.json").write_text(json.dumps(report, indent=2, default=int), encoding="utf-8")
        write_candidate_markdown(folder, report)
        reports.append(report)
    result = dict(archive=str(archive_path), full_components=full_components, candidates=reports)
    (output / "report.json").write_text(json.dumps(result, indent=2, default=int), encoding="utf-8")
    lines = ["# MaleCNS alt ağları — eğitim yapılmadı", "", "| Aday | Nöron | Kenar | Sinaps | İzole | En büyük WCC | En büyük SCC | Girdi / çıktı adayı |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in reports:
        lines.append(f"| {r['name']} | {size} | {r['num_edges']} | {r['synapse_count']} | {r['isolated_neurons']} | {r['components']['weak']['largest_fraction']:.3f} | {r['components']['strong']['largest_fraction']:.3f} | {r['input_candidates']} / {r['output_candidates']} |")
    lines += ["", "A: En büyük tam-ağ SCC'sinde derece öncelikli bağlantılı büyüme; seçilen alt ağın SCC olması garanti edilmez, ölçülür.",
              "B: En büyük WCC'de bağlantılı büyüme; yaklaşık %15 duyusal/ilişkili, %70 ara nöron, %15 çıkış/ilişkili hedefi.",
              "C: En büyük WCC'de uniform frontier seçimi. Uniform nöron örneklemesi veya derece eşlemeli kontrol değildir.",
              "", "Tüm iç kenarlar ve tamsayı sinaps sayıları korunur. İşaret politikalarının dışladığı kenarlar ayrıca raporlanır.",
              "Nöron kimlikleri, popülasyonlar, derece/ağırlık dağılımları ve NT oranları her adayın JSON dosyasındadır.",
              "Anatomik etiketler programlama için doğal kodlama alanı iddiası taşımaz.", "", "## Kullanılabilir annotation alanları", ""]
    lines += [f"- `{name}`: {item['type']}; {item['nonnull']} dolu değer." for name, item in schema.items()]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/processed/malecns-v1.0-traced"))
    parser.add_argument("--raw", type=Path, default=Path("flybrain/malecns-v1.0"))
    parser.add_argument("--output", type=Path, default=Path("data/analysis/subgraphs"))
    parser.add_argument("--size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    return select_candidates(args.archive, args.raw, args.output, size=args.size, seed=args.seed)


if __name__ == "__main__":
    main()
