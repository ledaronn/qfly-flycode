"""Read-only geometry and activity export. Missing anatomy is never invented."""

from pathlib import Path

import numpy as np
import pandas as pd


def brain_geometry(agent, annotation_path):
    ids = agent.ids
    positions = [None] * len(ids)
    types = [""] * len(ids)
    classes = [""] * len(ids)
    path = Path(annotation_path)
    if path.is_file():
        table = pd.read_parquet(path).set_index("bodyId").reindex(ids)
        for i, (_, row) in enumerate(table.iterrows()):
            value = row.get("somaLocation")
            if isinstance(value, (list, tuple, np.ndarray)) and np.shape(value) == (3,):
                xyz = np.asarray(value, dtype=float)
                if np.isfinite(xyz).all():
                    positions[i] = xyz.tolist()
            for field, destination in (("type", types), ("superclass", classes)):
                value = row.get(field)
                if isinstance(value, str):
                    destination[i] = value
    known = np.array([p is not None for p in positions])
    targets, sources = agent.base_matrix.nonzero()
    eligible = np.flatnonzero(known[sources] & known[targets])
    # Evenly sample real, retained edges only; these straight lines are not axons.
    selected = eligible[np.linspace(0, len(eligible)-1, min(3000, len(eligible)), dtype=int)] if len(eligible) else []
    roles = ["internal"] * len(ids)
    for i in agent.input_indices.ravel():
        roles[i] = "input"
    for action, population in zip(agent.actions, agent.output_indices):
        for i in population:
            roles[i] = action
    return dict(dataset="MaleCNS v1.0", ids=ids.tolist(), positions=positions,
                types=types, classes=classes, roles=roles, positioned=int(known.sum()),
                missing_positions=int((~known).sum()), coordinate_field="somaLocation",
                layout="original soma coordinates; centered and uniformly scaled in viewer",
                edges=[[int(sources[i]), int(targets[i])] for i in selected],
                edge_count=int(agent.base_matrix.nnz), edge_display="sampled schematic soma-to-soma links, not morphology",
                source="https://male-cns.janelia.org/download/", license="CC-BY-4.0",
                attribution="FlyEM / HHMI Janelia, Cambridge, MRC LMB, Google Research")


def neural_snapshot(agent, *, sequence, elapsed_ms):
    return dict(sequence=sequence, elapsed_ms=elapsed_ms, dt_ms=agent.engine.dt,
                window_ms=len(agent.last_spike_trace)*agent.engine.dt,
                counts=agent.last_spike_counts.tolist(),
                voltage_mv=np.round(agent.engine.voltage, 2).tolist(),
                frames=agent.last_spike_frames,
                trace=agent.last_spike_trace,
                active_neurons=int(np.count_nonzero(agent.last_spike_counts)),
                window_spikes=int(agent.last_spike_counts.sum()),
                rest_mv=agent.engine.rest, threshold_mv=agent.engine.threshold)
