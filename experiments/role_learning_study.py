"""Paired position-routed vs shared readout, same feature norms and parameters."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import latest_path,restore_live
from flycore.live_session import LiveSession
from flycore.role_readout import attach_role_readout
from flycore.training import run_episode
from .discovery_reinforcement import make_world
from .window_learning_study import evaluate,summary


def run(source,output,episodes=128):
    if type(episodes) is not int or not 4<=episodes<=128 or episodes%4:raise ValueError('balanced budget 4..128 required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    snapshot=output/'source_live_state.npz';snapshot.write_bytes(Path(source).read_bytes())
    protocol=dict(source=str(source),source_sha256=sha256_file(snapshot),seeds=[7,11,23],
        variants=['shared','roles'],training_per_seed=episodes,before_episodes=16,after_episodes=32,control_episodes=32,
        features=18,weight_shape=[8,19],shared='relative_v2, smooth neural rates, expression grammar, temp=2, entropy=.05, global reward baseline',
        routing='First decision block 0, all subsequent decisions block 1; shared both blocks / sqrt(2)',
        initialization='Duplicate source weights per role; shared copies / sqrt(2); identical initial logits and feature norm',
        capacity='Same tensor size; shared blocks redundant and remain tied, roles adds position conditioning',
        zero_control='Zero only neural channels; routed constant bias features remain active',
        swap_control='Evaluation only: swap first/subsequent routing, neural measurements unchanged',
        gate='Each new task >=25%; roles beats shared and own before; live beats zero/wrong/swap; identity retained; no timeouts',
        decision_ms=12,settling_ms=36,self_imitation=False,task_labels_in_actor=False,automatic_promotion=False)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    names=[__file__,'flycore/role_readout.py','flycore/readout.py','flycore/training.py','experiments/window_learning_study.py',
           'experiments/task_signal_study.py','experiments/discovery_reinforcement.py','worlds/expression_world.py',
           'worlds/example_world.py','worlds/python_world.py','worlds/example_encoding.py']
    (output/'source_hashes.json').write_text(json.dumps({str(p):sha256_file(p) for p in names},indent=2),encoding='utf-8')
    session=LiveSession(output=output/'bootstrap',resume=False);restore_live(session,snapshot)
    runs=[]
    for seed in protocol['seeds']:
        for variant in protocol['variants']:
            folder=output/f'seed-{seed}'/variant;folder.mkdir(parents=True)
            agent=copy.deepcopy(session.agent);agent.capture_spike_frames=False;agent.learning_enabled=True
            attach_role_readout(agent,variant)
            agent.rng=np.random.default_rng(seed+1000000)
            agent.readout.temperature=2;agent.readout.entropy_bonus=.05;agent.readout.warmup_updates=0
            initial=agent.readout.updates
            before=evaluate(agent,12,seed,episodes=16)
            (folder/'before.json').write_text(json.dumps(before),encoding='utf-8')
            world=make_world('expression',seed+2000000);rows=[]
            with (folder/'training.jsonl').open('w',encoding='utf-8') as handle:
                for episode in range(1,episodes+1):
                    baseline=agent.readout.baseline
                    result=run_episode(agent,world,learn=True,mask_actions=True,max_actions=16,duration_ms=12)
                    row=dict(episode=episode,task=world.active_task,examples=world.task.examples,program=list(result.actions),
                        success=world.evaluation.success,reward=result.reward,status=world.evaluation.status,
                        hidden_success=None,hidden_status=None,simulation_steps=result.simulation_steps,
                        baseline_before=baseline,metrics=copy.deepcopy(agent.last_learning_metrics),trace=copy.deepcopy(agent.role_trace))
                    handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush();rows.append(row)
                    if episode%32==0:print(f'seed={seed} variant={variant} episode={episode}',flush=True)
            assert agent.readout.updates==initial+episodes and np.isfinite(agent.readout.weights).all()
            agent.save_checkpoint(folder/'endpoint.npz')
            record=dict(seed=seed,variant=variant,initial_updates=initial,updates=agent.readout.updates,
                        before=summary(before),training=summary(rows))
            phases=[('after','live'),('after_zero','zero'),('after_wrong','wrong')]
            if variant=='roles':phases.append(('after_swap','live'))
            for phase,mode in phases:
                agent.swap_roles=phase=='after_swap'
                measured=evaluate(agent,12,seed,episodes=32,mode=mode)
                (folder/f'{phase}.json').write_text(json.dumps(measured,allow_nan=False),encoding='utf-8')
                record[phase]=summary(measured)
            agent.swap_roles=False
            runs.append(record)
            (output/'progress.json').write_text(json.dumps(runs,indent=2),encoding='utf-8')
            print(json.dumps(dict(seed=seed,variant=variant,after=record['after'])),flush=True)
    (output/'report.json').write_text(json.dumps(dict(status='completed',protocol=protocol,runs=runs),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=128)
    args=parser.parse_args();run(args.source or latest_path('data/runs/live-python'),args.output,args.episodes)
