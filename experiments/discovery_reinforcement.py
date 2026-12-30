"""Separate grammar-assisted discovery from replay of self-generated successes."""

import argparse
import copy
import json
from pathlib import Path
from types import MethodType

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import latest_path,restore_live
from flycore.live_session import LiveSession
from flycore.population import PopulationCore
from flycore.self_imitation import reinforce_success,trajectory_log_probability
from flycore.training import run_episode
from worlds.expression_world import ExpressionWorld
from worlds.example_world import EncodedWorld
from worlds.example_encoding import encode_pair
from worlds.python_world import ARITHMETIC_KINDS,target_for
from .task_signal_study import smooth_readout_activity,warmed_simulate


VARIANTS=('free','expression','expression_replay')


def record_decode(self,mask=None,*,deterministic=False):
    activity=self.readout_activity().copy()
    action=PopulationCore.decode_action(self,mask,deterministic=deterministic)
    self.trajectory.append(dict(activity=activity.tolist(),mask=mask.tolist(),action=self.actions.index(action)))
    return action


def make_world(variant,seed,split='train',wrong=False):
    if variant not in VARIANTS:raise ValueError('unknown variant')
    parent=EncodedWorld if variant=='free' else ExpressionWorld
    if wrong:
        class WrongWorld(parent):
            def observe(self):
                observation=super().observe()
                other=ARITHMETIC_KINDS[(ARITHMETIC_KINDS.index(self.active_task)+1)%4]
                for i,(x,_) in enumerate(self.task.examples):
                    observation[5+2*i:7+2*i]=encode_pair(x,target_for(other,x),'relative_v2')
                return observation
        parent=WrongWorld
    return parent('arithmetic',seed=seed,split=split,max_tokens=16,require_output=True,encoding='relative_v2')


def evaluate(agent,variant,seed,*,episodes=48,mode='live'):
    if mode not in ('live','zero','wrong') or type(episodes) is not int or episodes<=0 or episodes%4:
        raise ValueError('known control and balanced positive episode budget required')
    candidate=copy.deepcopy(agent);candidate.rng=np.random.default_rng(seed+8000000)
    candidate.zero_readout_activity=mode=='zero'
    initial=candidate.readout.weights.copy();updates=candidate.readout.updates
    world=make_world(variant,seed+9000000,'heldout',mode=='wrong')
    rows=[]
    for _ in range(episodes):
        candidate.trajectory=[]
        result=run_episode(candidate,world,learn=False,mask_actions=True,max_actions=16,duration_ms=12)
        hidden=world.evaluator.evaluate(world.program,world.task,hidden=True)
        rows.append(dict(task=world.active_task,examples=world.task.examples,program=list(result.actions),
                         visible_success=world.evaluation.success,hidden_success=hidden.success,
                         status=world.evaluation.status,hidden_status=hidden.status))
    assert np.array_equal(initial,candidate.readout.weights) and updates==candidate.readout.updates
    return rows


def summary(rows):
    return {k:dict(attempts=sum(r['task']==k for r in rows),
                   successes=sum(r['task']==k and r.get('hidden_success',r.get('success',False)) for r in rows))
            for k in ARITHMETIC_KINDS}


def run(source,output,episodes=256):
    if type(episodes) is not int or not 4<=episodes<=256 or episodes%4:raise ValueError('balanced budget 4..256 required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    snapshot=output/'source_live_state.npz';snapshot.write_bytes(Path(source).read_bytes())
    protocol=dict(source=str(source),source_sha256=sha256_file(snapshot),seeds=[7,11,23],variants=VARIANTS,
                  training_per_seed=episodes,before_episodes=24,after_episodes=48,control_episodes=24,
                  shared_signal='relative_v2 + smooth neural output + 36 ms sensory settling',
                  temperature=2,entropy_bonus=.05,replay=dict(every_episodes=4,passes=2,learning_rate=.2,max_step_norm=.1,
                                                            bank='Latest self-generated successful training trajectory per task'),
                  gate='Each new task >=25% heldout success; replay beats expression on new tasks; live beats zero and wrong controls; identity retained; no extra timeout.',
                  labels='Only used to balance the training replay bank; never passed to neural observation/readout.',
                  note='Forced OUTPUT/STOP are syntax aid, not learned decisions. Replay is off-policy self-imitation, not on-policy policy gradient.',
                  automatic_promotion=False)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    sources=[__file__,'worlds/expression_world.py','worlds/example_world.py','flycore/self_imitation.py','flycore/readout.py','experiments/task_signal_study.py']
    (output/'source_hashes.json').write_text(json.dumps({p:sha256_file(p) for p in sources},indent=2),encoding='utf-8')
    session=LiveSession(output=output/'bootstrap',resume=False);restore_live(session,snapshot)
    runs=[]
    for seed in protocol['seeds']:
        for variant in VARIANTS:
            folder=output/f'seed-{seed}'/variant;folder.mkdir(parents=True)
            agent=copy.deepcopy(session.agent);agent.capture_spike_frames=False;agent.learning_enabled=True
            agent.rng=np.random.default_rng(seed+1000000)
            agent.simulate=MethodType(warmed_simulate,agent);agent.readout_activity=MethodType(smooth_readout_activity,agent)
            agent.decode_action=MethodType(record_decode,agent)
            agent.readout.temperature=2;agent.readout.entropy_bonus=.05;agent.readout.warmup_updates=0
            before=evaluate(agent,variant,seed,episodes=24)
            world=make_world(variant,seed+2000000);initial_updates=agent.readout.updates
            bank={};anchors={};rows=[];replays=[]
            with (folder/'training.jsonl').open('w',encoding='utf-8') as handle:
                for episode in range(1,episodes+1):
                    agent.trajectory=[]
                    result=run_episode(agent,world,learn=True,mask_actions=True,max_actions=16,duration_ms=12)
                    trace=copy.deepcopy(agent.trajectory)
                    row=dict(episode=episode,task=world.active_task,examples=world.task.examples,program=list(result.actions),
                             success=world.evaluation.success,reward=result.reward,status=world.evaluation.status,
                             trace=trace,logp_before_reward=agent.last_learning_metrics.get('policy_loss',0)/(-agent.last_learning_metrics['advantage'])
                             if agent.last_learning_metrics['advantage'] else None,
                             logp_after_reward=trajectory_log_probability(agent.readout,trace))
                    if row['success']:
                        bank[world.active_task]=dict(episode=episode,program=row['program'],examples=row['examples'],trace=trace)
                        if world.active_task not in anchors:
                            anchors[world.active_task]=dict(episode=episode,trace=trace,
                                logp_before_reward=row['logp_before_reward'],logp_after_reward=row['logp_after_reward'])
                    if variant=='expression_replay' and episode%4==0:
                        for _ in range(2):
                            for kind in ARITHMETIC_KINDS:
                                if kind in bank:
                                    metrics=reinforce_success(agent.readout,bank[kind]['trace'],learning_rate=.2,max_step_norm=.1)
                                    replays.append(dict(at_episode=episode,source_episode=bank[kind]['episode'],task=kind,**metrics))
                    handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush();rows.append(row)
                    if episode%64==0:print(f'seed={seed} variant={variant} episode={episode}',flush=True)
            assert agent.readout.updates==initial_updates+episodes and np.isfinite(agent.readout.weights).all()
            for anchor in anchors.values():anchor['final_logp']=trajectory_log_probability(agent.readout,anchor['trace'])
            agent.save_checkpoint(folder/'endpoint.npz')
            (folder/'replay.json').write_text(json.dumps(replays,allow_nan=False),encoding='utf-8')
            (folder/'anchors.json').write_text(json.dumps(anchors,allow_nan=False),encoding='utf-8')
            result=dict(seed=seed,variant=variant,initial_updates=initial_updates,updates=agent.readout.updates,
                        extra_optimizer_steps=len(replays),training=summary(rows))
            (folder/'before.json').write_text(json.dumps(before),encoding='utf-8');result['before']=summary(before)
            for phase,mode in [('after','live'),('after_zero','zero'),('after_wrong','wrong')]:
                measured=evaluate(agent,variant,seed,episodes=48 if phase=='after' else 24,mode=mode)
                (folder/(phase+'.json')).write_text(json.dumps(measured),encoding='utf-8');result[phase]=summary(measured)
            runs.append(result)
            (output/'progress.json').write_text(json.dumps(runs,indent=2),encoding='utf-8')
            print(json.dumps(dict(seed=seed,variant=variant,after=result['after'],replay_steps=len(replays))),flush=True)
    (output/'report.json').write_text(json.dumps(dict(protocol=protocol,runs=runs,status='completed'),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=256)
    args=parser.parse_args();run(args.source or latest_path('data/runs/live-python'),args.output,args.episodes)
