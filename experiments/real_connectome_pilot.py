"""Run only a stability-approved Stage 0->1->2 pilot; never runs increment."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from flycore.population import PopulationCore
from flycore.training import train
from worlds.population_world import PopulationCodeWorld
from .calibrate_connectome import load_candidate, stability_validation
from .select_connectome import POLICIES
from .evaluation import evaluate_policy


def preflight_allowed(validation, condition):
    return validation["numerically_safe"] and (condition == "shuffled" or validation["responsive"])


def run_pilot(config_path, calibration_path, output):
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    if not config["training_enabled"] or not calibration["training_approved"]:
        result = dict(status="skipped_stability_gate", training_episodes=0, stages=[0, 1, 2],
                      seeds=config["seeds"], conditions=["original", "shuffled", "frozen"],
                      reason="No approved combination of scale screening, population response and stability validation.",
                      calibration=str(calibration_path), increment_recommended=False)
        (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    expected = calibration["recommendation"]
    if any(config[key] != expected[key] for key in ("candidate", "policy", "transform", "scale")):
        raise ValueError("pilot parameters differ from approved calibration")
    if config["transmitter_signs"] != POLICIES[config["policy"]]:
        raise ValueError("pilot sign mapping differs from approved policy")
    episodes = config["pilot_episodes_per_stage"]
    if type(episodes) is not int or not 0 < episodes <= min(500, config["max_episodes_per_stage"]):
        raise ValueError("pilot episode budget exceeds 500")
    circuit, populations, nt = load_candidate(config["candidate_folder"])
    # Topology shuffling has its own seed. Check every proposed control before
    # any learner runs, rather than assuming seed 7 generalizes to all seeds.
    preflight = []
    for seed in config["seeds"]:
        for condition in ("original", "shuffled", "frozen"):
            candidate = PopulationCore(circuit, populations, nt, signs=config["transmitter_signs"],
                                       transform=config["transform"], scale=config["scale"],
                                       input_current=config["input_current"], seed=seed, condition=condition)
            validation = stability_validation(candidate, windows=100, seed=seed)
            # A disrupted negative control may legitimately lose selectivity.
            # Require numerical safety for all; functional response for the
            # original circuit (including its frozen-readout copy).
            required_gate = preflight_allowed(validation, condition)
            preflight.append(dict(seed=seed, condition=condition, required_gate=required_gate, **validation))
    (output / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    if not all(item["required_gate"] for item in preflight):
        result = dict(status="skipped_control_stability", training_episodes=0,
                      reason="At least one proposed seed/control failed stability preflight.",
                      preflight_summary=[{k: item[k] for k in ("seed", "condition", "required_gate")} for item in preflight],
                      increment_recommended=False)
        (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    runs = []
    for seed in config["seeds"]:
        for condition in ("original", "shuffled", "frozen"):
            agent = PopulationCore(circuit, populations, nt, signs=config["transmitter_signs"],
                                   transform=config["transform"], scale=config["scale"],
                                   input_current=config["input_current"], seed=seed, condition=condition,
                                   feature_scale=config.get("feature_scale"), readout_config=config.get("readout_config"))
            if condition == "frozen":
                agent.learning_enabled = False
            for stage in (0, 1, 2):
                world = PopulationCodeWorld(stage, max_tokens=populations["max_tokens"])
                folder = output / f"seed-{seed}" / condition / f"stage-{stage}"
                args = dict(seed=seed + 1000000, duration_ms=config["duration_ms"], mask_actions=True)
                before = evaluate_policy(agent, world, config["evaluation_episodes"], **args)
                records = train(agent, world, episodes, duration_ms=config["duration_ms"], mask_actions=True,
                                max_actions=world.max_tokens, telemetry_path=folder / "metrics.jsonl")
                after = evaluate_policy(agent, world, config["evaluation_episodes"], **args)
                record = dict(seed=seed, stage=stage, condition=condition, training_episodes=episodes,
                              success_rate_training=sum(r["success"] for r in records) / episodes,
                              before=before, after=after, stage_transfer="weights carried from previous stage",
                              graph_source="MaleCNS-v1.0-traced", candidate=config["candidate"])
                agent.save_checkpoint(folder / "endpoint.npz")
                (folder / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
                runs.append(record)
                print(f"seed={seed} {condition} stage={stage}: {after['success_rate']:.3f}", flush=True)
    aggregate = []
    for stage in (0, 1, 2):
        for condition in ("original", "shuffled", "frozen"):
            selected = [r for r in runs if r["stage"] == stage and r["condition"] == condition]
            rates = [r["after"]["success_rate"] for r in selected]
            aggregate.append(dict(stage=stage, condition=condition, mean_success=float(np.mean(rates)),
                                  min_success=min(rates), max_success=max(rates)))
    result = dict(status="completed", runs=runs, aggregate=aggregate,
                  increment_recommended=False,
                  reason="A small pilot cannot establish a causal advantage of biological topology; evaluate controls and seed stability first.")
    (output / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/real_connectome_pilot.yaml"))
    parser.add_argument("--calibration", type=Path, default=Path("data/analysis/weight_calibration.json"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/real-connectome-pilot"))
    args = parser.parse_args(argv)
    return run_pilot(args.config, args.calibration, args.output)


if __name__ == "__main__":
    main()
