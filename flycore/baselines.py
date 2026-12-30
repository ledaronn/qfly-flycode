import numpy as np

from .connectome import ConnectomeGraph


def baseline_graph(graph, kind, *, seed=0):
    """Keep node/edge counts and weight/sign multiset; permit parallel/self edges.

    Shuffling destinations also preserves incoming and outgoing edge counts.
    Random graphs sample both endpoints freely, retaining isolated neurons.
    """
    if kind not in ("original", "shuffled", "random"):
        raise ValueError("baseline kind must be original, shuffled or random")
    rng = np.random.default_rng(seed)
    if kind == "original" or not graph.edges:
        edges = list(graph.edges)
    else:
        sources = [src for src, _, _, _ in graph.edges]
        targets = [dst for _, dst, _, _ in graph.edges]
        if kind == "shuffled":
            targets = rng.permutation(targets)
        else:
            sources = rng.choice(graph.neuron_ids, size=graph.num_edges)
            targets = rng.choice(graph.neuron_ids, size=graph.num_edges)
        edges = [(int(src), int(dst), weight, sign)
                 for src, dst, (_, _, weight, sign) in zip(sources, targets, graph.edges)]
    return ConnectomeGraph(edges, neuron_ids=graph.neuron_ids)
