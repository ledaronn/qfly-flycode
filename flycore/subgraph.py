"""Declared (never inferred) projection of a connectome archive into a LIF graph.

A subgraph config is a YAML mapping that makes every modelling assumption
explicit and reviewable:

archive: data/processed/malecns-v1.0-traced   # ConnectomeArchive folder
neurons:                                       # exactly one of:
  ids: [10001, 10002]                          #   explicit global body IDs
  ids_file: path/to/ids.json|.npy|.txt         #   or a file of global body IDs
transmitter_signs:                             # consensus_nt label -> -1 | 1
  acetylcholine: 1
  gaba: -1
unknown_transmitters: reject                   # reject | exclude (edges from unlabeled sources)
weight_scale: 0.01                             # LIF weight = synapse_count * weight_scale
input_neurons: [...]                           # 2 * observation_size global IDs (positive, then negative channels)
action_neurons: [...]                          # len(actions) global IDs in FlyLang ACTIONS order

Relative paths resolve against the config file's folder. Nothing here decides
which neurons are sensory or motor; the config author does, and the run folder
records the resulting projection for provenance.
"""

import json
from pathlib import Path

import numpy as np
import yaml

from .connectome_data import ConnectomeArchive

REQUIRED_KEYS = ("archive", "neurons", "transmitter_signs", "unknown_transmitters", "weight_scale",
                 "input_neurons", "action_neurons")


def _id_list(values, label):
    if isinstance(values, (str, bytes, dict)) or values is None:
        raise ValueError(f"{label} must be a list of integer neuron IDs")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{label} must contain only integers")
        result.append(int(value))
    if not result or len(set(result)) != len(result):
        raise ValueError(f"{label} must be nonempty and unique")
    return result


def load_neuron_ids(source, base):
    """Read selected global IDs from a .json, .npy or whitespace-separated .txt file."""
    path = (base / source).resolve() if not Path(source).is_absolute() else Path(source)
    if path.suffix == ".npy":
        values = np.load(path, allow_pickle=False)
        if values.ndim != 1 or values.dtype.kind not in "iu":
            raise ValueError("ids_file .npy must hold a 1-D integer array")
        return _id_list(values.tolist(), "ids_file")
    if path.suffix == ".json":
        return _id_list(json.loads(path.read_text(encoding="utf-8")), "ids_file")
    if path.suffix == ".txt":
        return _id_list([int(token) for token in path.read_text(encoding="utf-8").split()], "ids_file")
    raise ValueError("ids_file must be .json, .npy or .txt")


def load_subgraph_spec(path):
    path = Path(path)
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError("subgraph config must be a mapping")
    missing = [key for key in REQUIRED_KEYS if key not in spec]
    unknown = sorted(set(spec) - set(REQUIRED_KEYS))
    if missing or unknown:
        raise ValueError(f"subgraph config missing {missing}, unknown {unknown}")
    base = path.parent
    neurons = spec["neurons"]
    if not isinstance(neurons, dict) or len(neurons) != 1 or not set(neurons) <= {"ids", "ids_file"}:
        raise ValueError("neurons must contain exactly one of ids or ids_file")
    ids = _id_list(neurons["ids"], "neurons.ids") if "ids" in neurons else load_neuron_ids(neurons["ids_file"], base)
    signs = spec["transmitter_signs"]
    if not isinstance(signs, dict) or not signs or any(
            not isinstance(key, str) or isinstance(value, bool) or value not in (-1, 1)
            for key, value in signs.items()):
        raise ValueError("transmitter_signs must map transmitter labels to -1 or 1")
    if spec["unknown_transmitters"] not in ("reject", "exclude"):
        raise ValueError("unknown_transmitters must be reject or exclude")
    scale = spec["weight_scale"]
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("weight_scale must be a positive finite number")
    inputs = _id_list(spec["input_neurons"], "input_neurons")
    actions = _id_list(spec["action_neurons"], "action_neurons")
    selected = set(ids)
    if set(inputs) & set(actions) or not set(inputs) <= selected or not set(actions) <= selected:
        raise ValueError("input and action neurons must be distinct members of the selected neurons")
    archive = spec["archive"]
    if not isinstance(archive, str) or not archive:
        raise ValueError("archive must be a folder path")
    archive_path = Path(archive) if Path(archive).is_absolute() else (base / archive).resolve()
    return dict(config_path=str(path), archive=archive_path, neuron_ids=ids,
                transmitter_signs={str(k): int(v) for k, v in signs.items()},
                unknown_transmitters=spec["unknown_transmitters"], weight_scale=float(scale),
                input_neurons=inputs, action_neurons=actions)


def build_subgraph(spec, *, verify_archive=False):
    """Return (graph, projection) for a loaded spec; the projection is provenance."""
    archive = ConnectomeArchive(spec["archive"], verify=verify_archive)
    graph, projection = archive.simulation_subgraph(
        spec["neuron_ids"], transmitter_signs=spec["transmitter_signs"],
        weight_scale=spec["weight_scale"], unknown=spec["unknown_transmitters"],
        max_neurons=max(len(spec["neuron_ids"]), 1))
    projection.update(subgraph_config=spec["config_path"], input_neurons=list(spec["input_neurons"]),
                      action_neurons=list(spec["action_neurons"]))
    return graph, projection


__all__ = ["load_subgraph_spec", "build_subgraph", "load_neuron_ids"]
