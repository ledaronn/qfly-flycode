"""Bounded mixed-task Python training with heldout and misleading-example controls."""

import argparse
import copy
import json
from pathlib import Path
from types import MethodType

import numpy as np
import yaml

from flycore.connectome_data import sha256_file
from flycore.population import PopulationCore
from flycore.training import run_episode, train
from worlds.python_world import PythonCodeWorld, MIXED_KINDS, target_for
from .calibrate_connectome import load_candidate
from .generalization_controls import load_endpoint


def checked_simulate(self, duration_ms):
    result = PopulationCore.simulate(self, duration_ms)
    if not self.last_finite or self.last_voltage_min < -200 or self.last_voltage_max > 0:
        raise RuntimeError("mixed Python numerical safety gate failed")
    return result


class WrongExamplesWorld(PythonCodeWorld):
    """Only visible y values are altered; actual reward/hidden task stays fixed."""

    def observe(self):
        observation = super().observe()
        wrong_kind = MIXED_KINDS[(MIXED_KINDS.index(self.active_task)+1) % len(MIXED_KINDS)]
        for i,(x,_) in enumerate(self.task.examples):
            y = target_for(wrong_kind,x)
            observation[6+2*i] = y/(1+abs(y))
        return observation


def evaluate_mixed(agent, *, seed, episodes=90, intervention="live", duration_ms=12):
    if intervention not in ("live","zero","wrong_examples") or type(episodes) is not int or episodes<=0 or episodes%3:
        raise ValueError("evaluation requires a known control and whole balanced blocks")
    candidate = copy.deepcopy(agent)
    candidate.rng = np.random.default_rng(seed+5000000)
    candidate.zero_readout_activity = intervention=="zero"
    world_class = WrongExamplesWorld if intervention=="wrong_examples" else PythonCodeWorld
    world = world_class("mixed",seed=seed,split="heldout")
    rows = []
    initial_weights = candidate.readout.weights.copy()
    initial_updates = candidate.readout.updates
    for _ in range(episodes):
        result = run_episode(candidate,world,learn=False,mask_actions=True,max_actions=8,duration_ms=duration_ms)
        hidden = world.evaluator.evaluate(world.program,world.task,hidden=True)
        rows.append(dict(task=world.active_task,source=world.source,program=list(result.actions),
                         examples=world.task.examples,success=world.evaluation.success,
                         hidden_success=hidden.success,hidden_accuracy=hidden.pass_fraction,reward=result.reward))
    if not np.array_equal(candidate.readout.weights,initial_weights) or candidate.readout.updates!=initial_updates:
        raise RuntimeError("evaluation must not learn")
    per_task = {}
    for kind in MIXED_KINDS:
        selected = [r for r in rows if r["task"]==kind]
        per_task[kind] = dict(episodes=len(selected),success_rate=float(np.mean([r["success"] for r in selected])),
                              hidden_success_rate=float(np.mean([r["hidden_success"] for r in selected])))
    return dict(episodes=episodes,intervention=intervention,per_task=per_task,
                success_rate=float(np.mean([r["success"] for r in rows])),
                hidden_success_rate=float(np.mean([r["hidden_success"] for r in rows])),runs=rows)


def run_study(pilot, output, *, episodes=300):
    if type(episodes) is not int or not 3<=episodes<=300 or episodes%3:
        raise ValueError("training budget must be balanced and at most 300")
    pilot,output=Path(pilot),Path(output)
    config=yaml.safe_load((pilot/"config.yaml").read_text(encoding="utf-8"))
    output.mkdir(parents=True,exist_ok=False)
    protocol=dict(seeds=[7,11,23],training_episodes_per_seed=episodes,evaluation_episodes=90,
                  tasks=MIXED_KINDS,shared_stage_cue=2,source_stage=2,task_seed_offset=3000000,
                  eval_seed_offset=8000000,controls=["live","zero","wrong_examples"],
                  reward="Python world signed reward, unchanged from live app",
                  decision="No automatic model promotion. Report per-task heldout before/after and ablations.",
                  config_sha256=sha256_file(pilot/"config.yaml"))
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    sources=[__file__,"worlds/python_world.py","worlds/python_worker.py","flycore/population.py","flycore/readout.py","flycore/training.py"]
    (output/"source_hashes.json").write_text(json.dumps({str(p):sha256_file(p) for p in sources},indent=2),encoding="utf-8")
    circuit,populations,nt=load_candidate(config["candidate_folder"])
    runs=[]
    for seed in protocol["seeds"]:
        folder=output/f"seed-{seed}";folder.mkdir()
        endpoint=pilot/f"seed-{seed}"/"original"/"stage-2"/"endpoint.npz"
        source_hash=sha256_file(endpoint)
        agent=load_endpoint(config,circuit,populations,nt,endpoint,seed)
        agent.simulate=MethodType(checked_simulate,agent)
        agent.learning_enabled=True
        eval_args=dict(seed=seed+protocol["eval_seed_offset"],duration_ms=config["duration_ms"])
        before=evaluate_mixed(agent,**eval_args)
        (folder/"before.json").write_text(json.dumps(before,indent=2),encoding="utf-8")
        print(f"seed={seed} before={before['success_rate']:.3f}",flush=True)
        world=PythonCodeWorld("mixed",seed=seed+protocol["task_seed_offset"])
        records=train(agent,world,episodes,duration_ms=config["duration_ms"],mask_actions=True,
                      max_actions=8,telemetry_path=folder/"training.jsonl")
        agent.save_checkpoint(folder/"endpoint.npz")
        record=dict(seed=seed,source_endpoint_sha256=source_hash,training_episodes=len(records),
                    before={k:v for k,v in before.items() if k!="runs"},after={})
        for control in protocol["controls"]:
            evaluated=evaluate_mixed(agent,intervention=control,**eval_args)
            (folder/f"after-{control}.json").write_text(json.dumps(evaluated,indent=2),encoding="utf-8")
            record["after"][control]={k:v for k,v in evaluated.items() if k!="runs"}
            print(f"seed={seed} after/{control}={evaluated['success_rate']:.3f}",flush=True)
        if sha256_file(endpoint)!=source_hash:
            raise RuntimeError("source model changed")
        runs.append(record)
    result=dict(status="completed",training_episodes=3*episodes,evaluation_episodes=3*4*90,
                auto_promoted=False,runs=runs)
    (output/"report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",type=Path,default=Path("data/runs/readout-dependence/scaled_bias"))
    parser.add_argument("--output",type=Path,default=Path("data/runs/mixed-python-pilot"))
    parser.add_argument("--episodes",type=int,default=300)
    args=parser.parse_args();run_study(args.pilot,args.output,episodes=args.episodes)


if __name__=="__main__":
    main()
