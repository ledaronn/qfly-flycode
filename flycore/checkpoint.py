"""Versioned NumPy checkpoints, without pickle or executable payloads."""

import json
import os
from pathlib import Path
import tempfile

import numpy as np


def _identity(agent):
    return dict(version=3, config=agent.config, actions=list(agent.actions),
                observation_size=agent.observation_size, neuron_ids=agent.graph.neuron_ids,
                input_ids=agent.input_ids, action_ids=agent.action_ids)


def save_checkpoint(agent, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = _identity(agent)
    metadata.update(rng=agent.rng.bit_generator.state, episodes_completed=agent.episodes_completed,
                    simulation_steps=agent.simulation_steps, spikes=agent.spikes,
                    learning_enabled=agent.learning_enabled, epsilon=agent.epsilon)
    metadata["last_learning_metrics"] = agent.last_learning_metrics
    policy_arrays = {}
    if agent.readout is not None:
        metadata["readout"] = {key: getattr(agent.readout, key) for key in
                               ("baseline", "updates", "log_probability", "entropy_sum", "decisions")}
        policy_arrays = {"readout_" + key: getattr(agent.readout, key)
                         for key in ("weights", "eligibility", "entropy_gradient",
                                     "state_features", "old_probabilities", "action_masks")}
    neuron_state = np.array([
        [n.voltage, n.current, n.refractory, n.spike] for n in agent.network.neurons
    ], dtype=float)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(
                handle, metadata=json.dumps(metadata, allow_nan=False),
                sources=agent.sources, targets=agent.targets, signs=agent.signs,
                weights=agent.weights, eligibility=agent.eligibility, learning_mask=agent.learning_mask,
                neuron_state=neuron_state, inputs=agent.network.inputs,
                activity=agent.network.activity, encoded=agent.encoded, scores=agent.scores,
                neural_activity=agent.neural_activity, **policy_arrays,
            )
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_checkpoint(agent, path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        version = metadata.get("version")
        if version not in (1, 2, 3) or (version == 1 and agent.readout is not None):
            raise ValueError("unsupported checkpoint version")
        if any(metadata.get(key) != value for key, value in _identity(agent).items() if key != "version"):
            raise ValueError("checkpoint configuration or neuron mapping does not match")
        for key in ("sources", "targets", "signs"):
            if not np.array_equal(archive[key], getattr(agent, key)):
                raise ValueError("checkpoint topology does not match")
        arrays = {}
        expected = dict(weights=agent.weights, eligibility=agent.eligibility,
                        learning_mask=agent.learning_mask, inputs=agent.network.inputs,
                        activity=agent.network.activity, encoded=agent.encoded, scores=agent.scores,
                        neuron_state=np.empty((len(agent.network.neurons), 4)))
        if version >= 2:
            expected["neural_activity"] = agent.neural_activity
        if agent.readout is not None:
            expected.update({"readout_" + key: getattr(agent.readout, key)
                             for key in ("weights", "eligibility", "entropy_gradient")})
            if version >= 3:
                decisions = metadata.get("readout", {}).get("decisions")
                if type(decisions) is not int or decisions < 0:
                    raise ValueError("invalid readout decision count")
                rows = decisions if agent.readout.max_policy_kl is not None else 0
                for key in ("state_features", "old_probabilities", "action_masks"):
                    current = getattr(agent.readout, key)
                    expected["readout_" + key] = ((rows, current.shape[1]), current.dtype)
            elif agent.readout.max_policy_kl is not None:
                raise ValueError("constrained readout requires a V3 checkpoint")
        for key, target in expected.items():
            shape, dtype = target if isinstance(target, tuple) else (target.shape, target.dtype)
            value = archive[key]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"invalid checkpoint array: {key}")
            if key in ("learning_mask", "activity", "readout_action_masks") and not np.isin(value, [0, 1]).all():
                raise ValueError(f"invalid checkpoint boolean array: {key}")
            arrays[key] = value.astype(dtype, copy=True)
    neural_activity = arrays.get("neural_activity", np.zeros_like(agent.neural_activity))
    if np.any(neural_activity < 0) or np.any(neural_activity > 1):
        raise ValueError("invalid normalized neural activity")
    if agent.readout is not None:
        readout_state = metadata.get("readout", {})
        for key in ("baseline", "log_probability", "entropy_sum"):
            if not isinstance(readout_state.get(key), (int, float)) or not np.isfinite(readout_state[key]):
                raise ValueError(f"invalid readout state: {key}")
        for key in ("updates", "decisions"):
            if type(readout_state.get(key)) is not int or readout_state[key] < 0:
                raise ValueError(f"invalid readout counter: {key}")
        if readout_state["entropy_sum"] < 0 or readout_state["log_probability"] > 0:
            raise ValueError("invalid readout probability statistics")
        features = arrays.get("readout_state_features", np.empty((0, agent.readout.weights.shape[1])))
        probabilities = arrays.get("readout_old_probabilities", np.empty((0, len(agent.actions))))
        masks = arrays.get("readout_action_masks", np.empty((0, len(agent.actions)), dtype=bool))
        if (np.any(features < 0) or np.any(features > 1)
                or (len(features) and not np.all(features[:, -1] == 1))
                or np.any(probabilities < 0) or np.any(probabilities > 1)
                or (len(probabilities) and not np.allclose(probabilities.sum(axis=1), 1))
                or np.any(probabilities[~masks] != 0) or (len(masks) and not masks.any(axis=1).all())):
            raise ValueError("invalid readout episode history")
    metrics = metadata.get("last_learning_metrics", {})
    if not isinstance(metrics, dict) or not all(isinstance(v, (int, float)) and np.isfinite(v)
                                               for v in metrics.values()):
        raise ValueError("invalid learning metrics")
    if np.any(arrays["weights"] < agent.min_weight) or np.any(arrays["weights"] > agent.max_weight):
        raise ValueError("checkpoint weights outside configured bounds")
    if np.any(arrays["eligibility"] < 0) or np.any(arrays["eligibility"] > 1):
        raise ValueError("invalid checkpoint eligibility")
    state = arrays["neuron_state"]
    if np.any(state[:, 2] < 0) or np.any(state[:, 2] != np.floor(state[:, 2])):
        raise ValueError("invalid refractory state")
    if not np.isin(state[:, 3], [0, 1]).all():
        raise ValueError("invalid spike state")
    for key in ("episodes_completed", "simulation_steps", "spikes"):
        if type(metadata.get(key)) is not int or metadata[key] < 0:
            raise ValueError(f"invalid checkpoint counter: {key}")
    if type(metadata.get("learning_enabled")) is not bool or not 0 <= metadata["epsilon"] <= 1:
        raise ValueError("invalid checkpoint decoder/plasticity settings")
    rng = np.random.default_rng()
    rng.bit_generator.state = metadata["rng"]
    # Commit only after every field has been validated.
    for key in ("weights", "eligibility", "learning_mask", "encoded", "scores"):
        setattr(agent, key, arrays[key])
    agent.network.inputs = arrays["inputs"]
    agent.network.activity = arrays["activity"]
    for neuron, (voltage, current, refractory, spike) in zip(agent.network.neurons, state):
        neuron.voltage, neuron.current = float(voltage), float(current)
        neuron.refractory, neuron.spike = int(refractory), bool(spike)
    agent.rng = rng
    agent.neural_activity = neural_activity
    agent.last_learning_metrics = metrics
    if agent.readout is not None:
        for key in ("weights", "eligibility", "entropy_gradient"):
            setattr(agent.readout, key, arrays["readout_" + key])
        agent.readout.state_features = features
        agent.readout.old_probabilities = probabilities
        agent.readout.action_masks = masks
        for key in ("baseline", "updates", "log_probability", "entropy_sum", "decisions"):
            setattr(agent.readout, key, readout_state[key])
    for key in ("episodes_completed", "simulation_steps", "spikes", "learning_enabled", "epsilon"):
        setattr(agent, key, metadata[key])
