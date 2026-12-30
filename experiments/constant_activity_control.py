"""Evaluation-only control: replace changing output features with a fixed mean."""

import argparse
import json
from pathlib import Path
from types import MethodType

import numpy as np
import yaml

from flycore.population import PopulationCore
from flycore.connectome_data import sha256_file
from worlds.population_world import PopulationCodeWorld
from .calibrate_connectome import load_candidate
from .evaluation import evaluate_policy


def fixed_activity(self):
    return self._fixed_feature_vector.copy()


def set_constant_features(agent, vector):
    values = np.asarray(vector, dtype=float)
    if values.shape != (8,) or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("constant activity must be eight normalized finite values")
    agent._fixed_feature_vector = values.copy()
    # A bound method remains bound to the copied agent in isolated evaluation.
    agent.readout_activity = MethodType(fixed_activity, agent)


def evaluate_constant(pilot, samples_path, output, *, episodes=100):
    if type(episodes) is not int or not 0 < episodes <= 100:
        raise ValueError("constant-control budget must be 1..100 episodes")
    pilot, output = Path(pilot), Path(output)
    if output.exists():
        raise FileExistsError(output)
    config = yaml.safe_load((pilot / "config.yaml").read_text(encoding="utf-8"))
    report = json.loads((pilot / "report.json").read_text(encoding="utf-8"))
    if report["status"] != "completed":
        raise ValueError("constant control requires completed pilot")
    samples = np.load(samples_path, allow_pickle=False)
    if samples.ndim != 2 or samples.shape[1] != 8 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError("invalid calibration samples")
    vector = np.clip(samples * np.asarray(config.get("feature_scale", np.ones(8))), 0, 1).mean(axis=0)
    circuit, populations, nt = load_candidate(config["candidate_folder"])
    runs = []
    for run in report["runs"]:
        if run["condition"] != "original":
            continue
        seed, stage = run["seed"], run["stage"]
        agent = PopulationCore(circuit, populations, nt, signs=config["transmitter_signs"],
                               transform=config["transform"], scale=config["scale"],
                               input_current=config["input_current"], seed=seed,
                               feature_scale=config.get("feature_scale"), readout_config=config.get("readout_config"))
        endpoint = pilot / f"seed-{seed}" / "original" / f"stage-{stage}" / "endpoint.npz"
        with np.load(endpoint, allow_pickle=False) as saved:
            if (not np.array_equal(agent.base_matrix.indices, saved["matrix_indices"])
                    or not np.array_equal(agent.base_matrix.indptr, saved["matrix_indptr"])):
                raise ValueError("endpoint topology mismatch")
            agent.base_matrix.data[:] = saved["matrix_data"]
            agent.readout.weights[:] = saved["readout"]
        set_constant_features(agent, vector)
        result = evaluate_policy(agent, PopulationCodeWorld(stage, max_tokens=populations["max_tokens"]),
                                 episodes, seed=seed + 3000000, duration_ms=config["duration_ms"], mask_actions=True)
        runs.append(dict(seed=seed, stage=stage, condition="original", constant_rollout=result,
                         endpoint_sha256=sha256_file(endpoint)))
        print(f"Constant {pilot.name}/{seed}/{stage}: {result['success_rate']:.3f}", flush=True)
    result = dict(training=False, constant_features=vector.tolist(), runs=runs,
                  samples_sha256=sha256_file(samples_path),
                  interpretation="Fixed mean of the same pretraining samples, after the variant's scaling; no state-dependent activity reaches readout.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--samples", type=Path, default=Path("data/runs/readout-dependence/feature_samples.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate_constant(args.pilot, args.samples, args.output)


if __name__ == "__main__":
    main()
