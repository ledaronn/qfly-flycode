"""Measure a learned readout's dependence on activity without training it."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from flycore.connectome_data import sha256_file
from flycore.population import PopulationCore
from flycore.training import run_episode
from worlds.population_world import PopulationCodeWorld
from .calibrate_connectome import load_candidate
from .evaluation import evaluate_policy


def feature_effect(readout, activity, mask):
    _, full = readout.distribution(activity, mask)
    _, bias_only = readout.distribution(np.zeros_like(activity), mask)
    return dict(total_variation=float(np.abs(full - bias_only).sum() / 2),
                max_probability_change=float(np.abs(full - bias_only).max()),
                greedy_changed=bool(full.argmax() != bias_only.argmax()),
                active=bool(np.any(activity)), feature_l1=float(np.abs(activity).sum()))


def diagnose(pilot, output, *, episodes=20, rollout_episodes=100):
    if type(episodes) is not int or not 0 < episodes <= 100:
        raise ValueError("diagnostic budget must be 1..100 evaluation episodes")
    if type(rollout_episodes) is not int or not 0 < rollout_episodes <= 100:
        raise ValueError("rollout budget must be 1..100 evaluation episodes")
    pilot, output = Path(pilot), Path(output)
    if output.exists():
        raise FileExistsError(output)
    report = json.loads((pilot / "report.json").read_text(encoding="utf-8"))
    if report["status"] != "completed":
        raise ValueError("readout diagnostics require completed pilot endpoints")
    config = yaml.safe_load((pilot / "config.yaml").read_text(encoding="utf-8"))
    circuit, populations, nt = load_candidate(config["candidate_folder"])
    rows = []
    for run in report["runs"]:
        seed, condition, stage = run["seed"], run["condition"], run["stage"]
        agent = PopulationCore(circuit, populations, nt, signs=config["transmitter_signs"],
                               transform=config["transform"], scale=config["scale"],
                               input_current=config["input_current"], seed=seed, condition=condition,
                               feature_scale=config.get("feature_scale"), readout_config=config.get("readout_config"))
        endpoint = pilot / f"seed-{seed}" / condition / f"stage-{stage}" / "endpoint.npz"
        with np.load(endpoint, allow_pickle=False) as saved:
            if (not np.array_equal(agent.base_matrix.indices, saved["matrix_indices"])
                    or not np.array_equal(agent.base_matrix.indptr, saved["matrix_indptr"])):
                raise ValueError("endpoint topology differs from proposed reconstruction")
            agent.base_matrix.data[:] = saved["matrix_data"]
            agent.readout.weights[:] = saved["readout"]
        agent.rng = np.random.default_rng(seed + 2000000)
        world = PopulationCodeWorld(stage, max_tokens=populations["max_tokens"])
        effects = []
        decode = agent.decode_action

        def record_and_decode(mask=None, *, deterministic=False):
            effects.append(feature_effect(agent.readout, agent.readout_activity(), mask))
            return decode(mask, deterministic=deterministic)

        agent.decode_action = record_and_decode
        for _ in range(episodes):
            run_episode(agent, world, duration_ms=config["duration_ms"], learn=False,
                        mask_actions=True, max_actions=world.max_tokens)
        # Remove the recording closure before deep-copy evaluation. Both full
        # rollouts start from a fresh world with identical RNG and no learning.
        del agent.decode_action
        args = dict(seed=seed + 3000000, duration_ms=config["duration_ms"], mask_actions=True)
        full_rollout = evaluate_policy(agent, PopulationCodeWorld(stage, max_tokens=populations["max_tokens"]), rollout_episodes, **args)
        agent.zero_readout_activity = True
        zero_rollout = evaluate_policy(agent, PopulationCodeWorld(stage, max_tokens=populations["max_tokens"]), rollout_episodes, **args)
        rows.append(dict(seed=seed, stage=stage, condition=condition, episodes=episodes, decisions=len(effects),
                         active_feature_window_fraction=float(np.mean([e["active"] for e in effects])),
                         mean_total_variation=float(np.mean([e["total_variation"] for e in effects])),
                         max_total_variation=max(e["total_variation"] for e in effects),
                         greedy_change_fraction=float(np.mean([e["greedy_changed"] for e in effects])),
                         mean_feature_l1=float(np.mean([e["feature_l1"] for e in effects])),
                         feature_weight_norm=float(np.linalg.norm(agent.readout.weights[:, :-1])),
                         bias_weight_norm=float(np.linalg.norm(agent.readout.weights[:, -1])),
                         full_rollout=full_rollout, zero_rollout=zero_rollout,
                         endpoint_sha256=sha256_file(endpoint)))
        print(f"Readout {seed}/{condition}/{stage}: mean TV={rows[-1]['mean_total_variation']:.6f}", flush=True)
    result = dict(training=False, intervention="Zero activity features while retaining bias weights and exactly the same syntax mask at visited states.",
                  interpretation="Conditional policy sensitivity plus paired full-episode zero-feature interventions; neither alone proves topology benefit.", runs=rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("data/runs/real-connectome-pilot"))
    parser.add_argument("--output", type=Path, default=Path("data/analysis/readout_diagnostics.json"))
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args(argv)
    return diagnose(args.pilot, args.output, episodes=args.episodes)


if __name__ == "__main__":
    main()
