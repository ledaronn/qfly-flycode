from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


class ConnectomeGraph:
    """Minimal connectome graph representation for early prototyping."""

    def __init__(self, edges: Iterable[Tuple[int, int, float, int]], *, neuron_ids=None):
        self.edges: List[Tuple[int, int, float, int]] = list(edges)
        self.neuron_ids = sorted(set(() if neuron_ids is None else neuron_ids) | {src for src, _, _, _ in self.edges}
                                 | {dst for _, dst, _, _ in self.edges})
        self.adjacency: Dict[int, List[Tuple[int, float, int]]] = {n: [] for n in self.neuron_ids}

        for src, dst, weight, sign in self.edges:
            self.adjacency.setdefault(src, []).append((dst, weight, sign))

    @property
    def num_neurons(self) -> int:
        return len(self.neuron_ids)

    @property
    def num_edges(self) -> int:
        return len(self.edges)


def load_connectome_csv(path: str | Path) -> ConnectomeGraph:
    """Load a CSV connectome file with columns: src,dst,weight,sign."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Connectome CSV not found: {csv_path}")

    rows: List[Tuple[int, int, float, int]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"src", "dst", "weight", "sign"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError("Connectome CSV must include src,dst,weight,sign columns.")

        for index, row in enumerate(reader, start=2):
            try:
                src = int(row["src"])
                dst = int(row["dst"])
                weight = float(row["weight"])
                sign = int(row["sign"])
                if not math.isfinite(weight) or sign not in (-1, 1):
                    raise ValueError("weight must be finite and sign must be -1 or 1")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid connection row at line {index}: {row}") from exc

            rows.append((src, dst, weight, sign))

    return ConnectomeGraph(rows)


__all__ = ["ConnectomeGraph", "load_connectome_csv"]
