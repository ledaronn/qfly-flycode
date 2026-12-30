"""Research features from measured output spikes, without sensory bypass."""

import numpy as np


def grouped_spike_rates(core, groups=1):
    """Split each existing output population in its fixed neuron-ID order.

    Uses the last measured simulation window only. Groups never depend on
    examples, task labels or rewards; no dynamics or learning state is changed.
    """
    indices = np.asarray(core.output_indices)
    ticks = len(core.last_spike_trace)
    if (type(groups) is not int or groups < 1 or indices.ndim != 2
            or indices.shape[1] % groups or not ticks):
        raise ValueError('groups must divide each population; measured window required')
    counts = np.asarray(core.last_spike_counts)
    if (counts.ndim != 1 or indices.dtype.kind not in 'iu'
            or np.any(indices < 0) or np.any(indices >= len(counts))
            or not np.isfinite(counts).all() or np.any(counts < 0)
            or np.any(counts > ticks)):
        raise ValueError('invalid measured spike counts or output indices')
    rates = counts[indices].reshape(indices.shape[0], groups, -1).mean(axis=2)
    rates *= (core.engine.refractory_steps + 1) / ticks
    return np.clip(rates, 0, 1).ravel()
