from __future__ import annotations

import copy
import math

import numpy as np

from .connectome import ConnectomeGraph
from .io import ActionDecoder, InputEncoder
from .neural import LIFNetwork, LIFNeuron
from .plasticity import RewardModulatedPlasticity
from .readout import RewardReadout


class FlyCore:
    """World-independent controller using sparse, one-tick-delayed synapses.

    Edge weights are magnitudes; the connectome sign determines polarity.
    A small synthetic sensory-to-motor graph is used when no graph is supplied.
    """

    def __init__(
        self, config=None, *, graph=None, observation_size=8, actions=("0", "1"),
        input_neurons=None, action_neurons=None, seed=0,
    ):
        self.config = copy.deepcopy(config or {})
        if self.config.get("engine") in ("population", "population_candidate"):
            raise ValueError("population configs require experiments.real_connectome_pilot; legacy FlyCore cannot load them")
        self.actions = tuple(actions)
        if not self.actions or len(set(self.actions)) != len(self.actions):
            raise ValueError("actions must be nonempty and unique")
        if type(observation_size) is not int or observation_size <= 0:
            raise ValueError("observation_size must be a positive integer")
        self.observation_size = observation_size
        self.rng = np.random.default_rng(seed)
        neural = self.config.get("neural", {})
        plasticity = self.config.get("plasticity", {})
        decoder = self.config.get("decoder", {})
        self.decoder_mode = decoder.get("mode", "spikes")
        if self.decoder_mode not in ("spikes", "policy", "uniform"):
            raise ValueError("decoder mode must be spikes, policy or uniform")
        self.dt = float(neural.get("dt_ms", 1.0))
        self.input_current = float(neural.get("input_current", 500.0))
        self.synaptic_current = float(neural.get("synaptic_current", 100.0))
        self.eligibility_tau = float(plasticity.get("eligibility_tau_ms", 1000.0))
        self.min_weight = float(plasticity.get("min_weight", 0.0))
        self.max_weight = float(plasticity.get("max_weight", 5.0))
        self.learning_enabled = bool(plasticity.get("enabled", True))
        self.epsilon = float(decoder.get("epsilon", 0.1))
        self.rule = RewardModulatedPlasticity(float(plasticity.get("learning_rate", 0.01)))
        tau = float(neural.get("membrane_tau_ms", 20.0))
        rest = float(neural.get("v_rest", -70.0))
        threshold = float(neural.get("v_threshold", -50.0))
        reset = float(neural.get("v_reset", -65.0))
        refractory = float(neural.get("refractory_ms", 2.0))
        values = [self.dt, self.input_current, self.synaptic_current, self.eligibility_tau,
                  self.min_weight, self.max_weight, self.epsilon, self.rule.learning_rate,
                  tau, rest, threshold, reset, refractory]
        if not np.isfinite(values).all():
            raise ValueError("controller parameters must be finite")
        if min(self.dt, tau, self.eligibility_tau) <= 0 or refractory < 0:
            raise ValueError("time constants must be positive and refractory nonnegative")
        if not 0 <= self.min_weight <= self.max_weight or not 0 <= self.epsilon <= 1:
            raise ValueError("invalid weight bounds or exploration probability")
        if min(self.input_current, self.synaptic_current, self.rule.learning_rate) < 0:
            raise ValueError("current scales and learning rate must be nonnegative")

        sensory_count = 2 * observation_size
        if graph is None:
            graph = ConnectomeGraph(
                (src, sensory_count + dst, float(self.rng.uniform(0.5, 1.5)), 1)
                for src in range(sensory_count) for dst in range(len(self.actions))
            )
        self.graph = graph
        ids = graph.neuron_ids
        index = {neuron_id: i for i, neuron_id in enumerate(ids)}
        input_neurons = list(ids[:sensory_count] if input_neurons is None else input_neurons)
        action_neurons = list(ids[-len(self.actions):] if action_neurons is None else action_neurons)
        if len(input_neurons) != sensory_count or len(action_neurons) != len(self.actions):
            raise ValueError("neuron mappings must match sensory channels and actions")
        mappings = input_neurons + action_neurons
        if len(set(mappings)) != len(mappings) or any(i not in index for i in mappings):
            raise ValueError("input and action mappings must be distinct existing neuron IDs")
        self.input_ids, self.action_ids = input_neurons, action_neurons
        self.input_indices = np.array([index[i] for i in input_neurons], dtype=int)
        self.action_indices = np.array([index[i] for i in action_neurons], dtype=int)
        self.sources = np.array([index[src] for src, _, _, _ in graph.edges], dtype=int)
        self.targets = np.array([index[dst] for _, dst, _, _ in graph.edges], dtype=int)
        self.signs = np.array([sign for _, _, _, sign in graph.edges], dtype=float)
        self.weights = np.array([abs(weight) for _, _, weight, _ in graph.edges], dtype=float)
        if not np.isfinite(self.weights).all() or not np.isin(self.signs, [-1, 1]).all():
            raise ValueError("connectome must have finite weights and signs of -1 or 1")
        self.weights = np.clip(self.weights, self.min_weight, self.max_weight)
        self.eligibility = np.zeros(len(graph.edges), dtype=float)
        self.learning_mask = np.ones(len(graph.edges), dtype=bool)
        self.network = LIFNetwork([
            LIFNeuron(v_rest=rest, v_threshold=threshold, v_reset=reset, tau_m=tau,
                      voltage=rest, refractory_steps=math.ceil(refractory / self.dt))
            for _ in ids
        ])
        self.readout = (RewardReadout(len(ids), len(self.actions), **self.config.get("readout", {}))
                        if self.decoder_mode == "policy" else None)
        self.episodes_completed = 0
        self.reset()

    def reset(self, checkpoint=None):
        """Clear episode state, preserving learned weights and RNG progression."""
        if checkpoint is not None:
            self.load_checkpoint(checkpoint)
            return
        self.network.reset()
        self.eligibility.fill(0.0)
        self.encoded = np.zeros(len(self.input_indices), dtype=float)
        self.scores = np.zeros(len(self.actions), dtype=float)
        self.simulation_steps = 0
        self.spikes = 0
        self.neural_activity = np.zeros(len(self.network.neurons), dtype=float)
        self.last_learning_metrics = {}
        if self.readout is not None:
            self.readout.reset()

    def inject_observation(self, observation):
        self.encoded = InputEncoder.encode_observation(observation, self.observation_size)

    def simulate(self, duration_ms: float):
        ticks = duration_ms / self.dt
        if not math.isfinite(ticks) or ticks <= 0 or not math.isclose(ticks, round(ticks)):
            raise ValueError("duration_ms must be a positive multiple of dt_ms")
        if ticks > 10000:
            raise ValueError("simulation window exceeds 10000 ticks")
        self.scores.fill(0.0)
        self.neural_activity.fill(0.0)
        decay = 0.5 ** (self.dt / self.eligibility_tau)
        for _ in range(round(ticks)):
            previous = self.network.activity
            presynaptic = previous[self.sources]
            self.network.inputs.fill(0.0)
            self.network.inputs[self.input_indices] = self.encoded * self.input_current
            np.add.at(self.network.inputs, self.targets,
                      presynaptic * self.weights * self.signs * self.synaptic_current)
            activity = self.network.step(self.dt)
            self.eligibility *= decay
            self.eligibility[presynaptic & activity[self.targets]] = 1.0
            self.scores += activity[self.action_indices]
            self.neural_activity += activity
            self.simulation_steps += 1
            self.spikes += int(activity.sum())
        # Normalize spike counts without inspecting raw task features.
        self.neural_activity /= max(1.0, float(self.neural_activity.max()))
        return self.scores.copy()

    def decode_action(self, action_mask=None, *, deterministic=False):
        mask = np.ones(len(self.actions), dtype=bool) if action_mask is None else np.asarray(action_mask)
        if mask.dtype != bool or mask.shape != (len(self.actions),) or not mask.any():
            raise ValueError("action mask must be a nonempty boolean action vector")
        if self.readout is not None:
            return self.actions[self.readout.select(self.neural_activity, self.rng,
                                                    mask=mask, deterministic=deterministic)]
        available = np.flatnonzero(mask)
        if self.decoder_mode == "uniform":
            return self.actions[int(self.rng.choice(available))]
        if deterministic:
            return self.actions[int(available[np.argmax(self.scores[available])])]
        if self.rng.random() < self.epsilon:
            return self.actions[int(self.rng.choice(available))]
        # Shuffle ties with the local RNG; avoid a permanent first-token bias.
        order = self.rng.permutation(available)
        return ActionDecoder.decode(self.scores[order], [self.actions[i] for i in order])

    def apply_reward(self, value: float):
        if not math.isfinite(value):
            raise ValueError("reward must be finite")
        if self.learning_enabled:
            updated = self.rule.apply(self.weights, self.eligibility, value)
            self.weights[self.learning_mask] = np.clip(
                updated[self.learning_mask], self.min_weight, self.max_weight,
            )

    def finish_episode(self, reward):
        """Credit all sampled choices once, using the complete episode return."""
        if self.readout is not None and self.learning_enabled:
            self.last_learning_metrics = self.readout.update(reward)

    def save_checkpoint(self, path):
        from .checkpoint import save_checkpoint
        save_checkpoint(self, path)

    def load_checkpoint(self, path):
        from .checkpoint import load_checkpoint
        load_checkpoint(self, path)
