"""Population interface for measured graphs; the small legacy controller is unchanged.

This vectorized LIF implementation uses the same Euler update, reset and
one-tick synaptic delay as LIFNeuron. Only output-population rates reach the
readout; injected sensory currents and raw observations cannot bypass the graph.
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .flylang import FlyLangVM
from .io import InputEncoder
from .readout import RewardReadout


def transform_counts(counts, model):
    values = np.asarray(counts, dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("synapse counts must be positive and finite")
    if model == "linear":
        return values
    if model == "sqrt":
        return np.sqrt(values)
    if model == "log":
        return np.log1p(values)
    raise ValueError("weight model must be linear, sqrt or log")


class PopulationLIF:
    def __init__(self, matrix, *, scale=1.0, dt=1.0, tau=20.0, rest=-70.0,
                 threshold=-50.0, reset=-65.0, refractory_steps=2):
        if (matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0
                or not np.isfinite(matrix.data).all() or not np.isfinite([scale, dt, tau, rest, threshold, reset]).all()
                or min(scale, dt, tau) <= 0 or type(refractory_steps) is not int or refractory_steps < 0):
            raise ValueError("invalid LIF parameters")
        self.matrix = matrix
        self.scale, self.dt, self.tau = scale, dt, tau
        self.rest, self.threshold, self.reset_voltage = rest, threshold, reset
        self.refractory_steps = refractory_steps
        self.reset()

    def reset(self):
        n = self.matrix.shape[0]
        self.voltage = np.full(n, self.rest, dtype=float)
        self.refractory = np.zeros(n, dtype=np.int32)
        self.activity = np.zeros(n, dtype=bool)

    def step(self, external):
        current = self.matrix @ self.activity * self.scale + external
        available = self.refractory == 0
        self.refractory[~available] -= 1
        self.voltage[available] += (-(self.voltage[available] - self.rest) + current[available]) * (self.dt / self.tau)
        self.activity = available & (self.voltage >= self.threshold)
        self.voltage[self.activity] = self.reset_voltage
        self.refractory[self.activity] = self.refractory_steps
        return self.activity


class PopulationCore:
    CONDITIONS = {"original", "shuffled", "frozen_activity", "random_activity", "frozen_readout", "internal_plasticity", "frozen"}

    def __init__(self, circuit, populations, transmitters, *, signs, transform="linear", scale=0.01,
                 input_current=80.0, seed=7, condition="original", readout_config=None,
                 feature_scale=None):
        if condition not in self.CONDITIONS or not np.isfinite(input_current) or input_current < 0:
            raise ValueError("invalid condition or input current")
        self.rng = np.random.default_rng(seed)
        self.condition = condition
        self.actions = FlyLangVM.ACTIONS
        self.feature_scale = np.ones(len(self.actions)) if feature_scale is None else np.asarray(feature_scale, dtype=float).copy()
        if (self.feature_scale.shape != (len(self.actions),) or not np.isfinite(self.feature_scale).all()
                or np.any(self.feature_scale <= 0)):
            raise ValueError("feature_scale must contain one positive finite value per output population")
        self.zero_readout_activity = False  # Evaluation intervention; does not alter neural dynamics.
        self.observation_size = populations["observation_size"]
        self.ids = np.asarray(circuit["neuron_ids"])
        if self.ids.ndim != 1 or np.any(self.ids[1:] <= self.ids[:-1]):
            raise ValueError("neuron IDs must be sorted and unique")
        self.source, self.target = np.array(circuit["source"], dtype=np.int32), np.array(circuit["target"], dtype=np.int32)
        if (self.source.ndim != 1 or self.target.shape != self.source.shape
                or len(circuit["synapses"]) != len(self.source)
                or np.any(self.source < 0) or np.any(self.target < 0)
                or np.any(self.source >= len(self.ids)) or np.any(self.target >= len(self.ids))):
            raise ValueError("invalid circuit edge indices")
        if any(type(sign) is not int or sign not in (-1, 1) for sign in signs.values()):
            raise ValueError("sign assumptions must be integer -1 or 1")
        if condition == "shuffled":
            self.target = self.target[np.random.default_rng(seed + 100000).permutation(len(self.target))]
        source_sign = np.array([signs.get(nt, 0) for nt in transmitters], dtype=np.int8)
        if len(source_sign) != len(self.ids) or not np.isin(source_sign, [-1, 0, 1]).all():
            raise ValueError("invalid transmitter mapping")
        self.base_magnitudes = transform_counts(circuit["synapses"], transform)
        edge_sign = source_sign[self.source]
        self.base_matrix = csr_matrix((self.base_magnitudes * edge_sign, (self.target, self.source)),
                                      shape=(len(self.ids), len(self.ids)))
        self.base_matrix.eliminate_zeros()
        self.engine = PopulationLIF(self.base_matrix, scale=scale)
        self.input_current = input_current
        self.input_indices = self._indices(list(populations["input_populations"].values()))
        self.output_indices = self._indices([populations["output_populations"][token] for token in self.actions])
        if self.input_indices.shape[0] != 2 * self.observation_size or self.output_indices.shape[0] != len(self.actions):
            raise ValueError("population count does not match observation/action space")
        all_indices = np.r_[self.input_indices.ravel(), self.output_indices.ravel()]
        if len(np.unique(all_indices)) != len(all_indices):
            raise ValueError("populations must be disjoint")
        self.readout = RewardReadout(len(self.actions), len(self.actions), **(readout_config or {}))
        self.decoder_mode = "policy"
        self.learning_enabled = True
        self.episodes_completed = 0
        self.internal_learning_rate = 0.0001 if condition == "internal_plasticity" else 0.0
        self.capture_spike_frames = False  # Read-only live telemetry; disabled in research runs.
        # Eligibility follows the CSR's coalesced edge order, including after shuffle.
        self.matrix_targets = np.repeat(np.arange(len(self.ids)), np.diff(self.base_matrix.indptr))
        self.matrix_sources = self.base_matrix.indices
        self.initial_matrix_data = self.base_matrix.data.copy()
        self.reset()

    def _indices(self, values):
        values = np.asarray(values)
        if values.ndim != 2 or values.dtype.kind not in "iu" or values.shape[1] < 2:
            raise ValueError("each population must contain at least two integer neuron IDs")
        indices = np.searchsorted(self.ids, values)
        if np.any(indices >= len(self.ids)) or not np.array_equal(self.ids[indices], values):
            raise ValueError("population IDs are absent from circuit")
        return indices

    def reset(self):
        self.engine.reset()
        self.readout.reset()
        self.encoded = np.zeros(2 * self.observation_size)
        self.neural_activity = np.zeros(len(self.actions))
        self.spikes = self.simulation_steps = 0
        self.last_spike_counts = np.zeros(len(self.ids), dtype=np.int32)
        self.last_spike_trace, self.last_spike_frames = [], []
        self.last_learning_metrics = {}
        self.eligibility = np.zeros(len(self.base_matrix.data)) if self.internal_learning_rate else None

    def inject_observation(self, observation):
        self.encoded = InputEncoder.encode_observation(observation, self.observation_size)

    def simulate(self, duration_ms):
        ticks = duration_ms / self.engine.dt
        if not math.isfinite(ticks) or not 0 < ticks <= 10000 or not math.isclose(ticks, round(ticks)):
            raise ValueError("duration must be a positive integer number of ticks")
        ticks = round(ticks)
        current = np.zeros(len(self.ids))
        current[self.input_indices] = self.encoded[:, None] * self.input_current
        counts = np.zeros(len(self.ids), dtype=np.int32)
        trace = []
        frames = []
        self.last_voltage_min, self.last_voltage_max, self.last_finite = math.inf, -math.inf, True
        for _ in range(ticks):
            previous = self.engine.activity.copy() if self.eligibility is not None else None
            activity = self.engine.step(current)
            self.last_voltage_min = min(self.last_voltage_min, float(self.engine.voltage.min()))
            self.last_voltage_max = max(self.last_voltage_max, float(self.engine.voltage.max()))
            self.last_finite &= bool(np.isfinite(self.engine.voltage).all())
            if self.eligibility is not None:
                self.eligibility *= 0.5 ** (self.engine.dt / 1000)
                self.eligibility[previous[self.matrix_sources] & activity[self.matrix_targets]] = 1.0
            counts += activity
            trace.append(int(activity.sum()))
            if self.capture_spike_frames:
                frames.append(np.flatnonzero(activity).tolist())
        self.last_spike_counts, self.last_spike_trace = counts, trace
        self.last_spike_frames = frames
        self.spikes += int(counts.sum())
        self.simulation_steps += ticks
        self.neural_activity = np.clip(counts[self.output_indices].mean(axis=1) / ticks * (self.engine.refractory_steps + 1), 0, 1)
        if self.condition == "frozen_activity":
            self.neural_activity = np.full(len(self.actions), 0.05)
        elif self.condition == "random_activity":
            self.neural_activity = self.rng.uniform(0, 0.1, len(self.actions))
        return self.neural_activity.copy()

    def decode_action(self, action_mask=None, *, deterministic=False):
        return self.actions[self.readout.select(self.readout_activity(), self.rng, mask=action_mask, deterministic=deterministic)]

    def readout_activity(self):
        if self.zero_readout_activity:
            return np.zeros(len(self.actions))
        return np.clip(self.neural_activity * self.feature_scale, 0, 1)

    def apply_reward(self, reward):
        if not math.isfinite(reward):
            raise ValueError("reward must be finite")
        if self.learning_enabled and self.internal_learning_rate and reward:
            factor = np.clip(1 + self.internal_learning_rate * reward * self.eligibility, 0.99, 1.01)
            candidate = self.base_matrix.data * factor
            # Preserve signs and cap departure from calibrated initial magnitudes.
            bound = np.abs(self.initial_matrix_data)
            self.base_matrix.data[:] = np.sign(candidate) * np.clip(np.abs(candidate), bound * 0.5, bound * 1.5)

    def finish_episode(self, reward):
        if self.learning_enabled and self.condition not in ("frozen", "frozen_readout"):
            self.last_learning_metrics = self.readout.update(reward)

    def save_checkpoint(self, path):
        """Population pilot endpoint snapshot; not a legacy FlyCore checkpoint."""
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(format="population-pilot-endpoint-v1", episodes=self.episodes_completed,
                        condition=self.condition, baseline=self.readout.baseline, updates=self.readout.updates,
                        rng_state=self.rng.bit_generator.state, feature_scale=self.feature_scale.tolist(),
                        include_bias=self.readout.include_bias, zero_readout_activity=self.zero_readout_activity)
        np.savez_compressed(path, metadata=np.array(json.dumps(metadata)), neuron_ids=self.ids,
                            matrix_data=self.base_matrix.data, matrix_indices=self.base_matrix.indices,
                            matrix_indptr=self.base_matrix.indptr, readout=self.readout.weights)
