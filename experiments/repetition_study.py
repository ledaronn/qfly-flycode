"""Paired, bounded exploration/reward ablation; never promotes a live model."""

import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import MethodType

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import restore_live
from flycore.live_session import LiveSession
from flycore.population import PopulationCore
from flycore.training import run_episode
from worlds.python_world import PythonCodeWorld, PythonEvaluator, MIXED_KINDS
from .diagnose_repetition import summarize_programs
from .train_mixed_python import checked_simulate


PROFILES = {
    'control': dict(temperature=1.0, entropy_bonus=.01, empty_penalty=False),
    'explore': dict(temperature=2.0, entropy_bonus=.05, empty_penalty=False),
    'explore_feedback': dict(temperature=2.0, entropy_bonus=.05, empty_penalty=True),
}


class FeedbackEvaluator(PythonEvaluator):
    def evaluate(self, *args, **kwargs):
        result = super().evaluate(*args, **kwargs)
        return replace(result, reward=-.75) if result.status=='no_output' else result


def observed_decode(self, action_mask=None, *, deterministic=False):
    features=self.readout_activity()
    _,probabilities=self.readout.distribution(features,action_mask)
    self.decision_log.append(dict(features=features.tolist(),probabilities=probabilities.tolist(),
                                  mask=action_mask.tolist(),position=len(self.decision_log)))
    return PopulationCore.decode_action(self,action_mask,deterministic=deterministic)


def measure(agent, profile, *, seed, episodes, duration_ms, learn, world_class=PythonCodeWorld):
    world=world_class('mixed',seed=seed,split='train' if learn else 'heldout',max_tokens=16,
                          evaluator=(FeedbackEvaluator if profile['empty_penalty'] else PythonEvaluator)(max_tokens=16))
    rows=[]
    for i in range(episodes):
        agent.decision_log=[]
        result=run_episode(agent,world,learn=learn,mask_actions=True,max_actions=16,duration_ms=duration_ms)
        hidden=world.evaluator.evaluate(world.program,world.task,hidden=True) if not learn else None
        rows.append(dict(episode=i+1,task=world.active_task,examples=world.task.examples,
                         program=list(result.actions),status=world.evaluation.status,
                         success=world.evaluation.success,reward=result.reward,
                         hidden_success=hidden.success if hidden else None,
                         hidden_status=hidden.status if hidden else None,
                         decisions=agent.decision_log,metrics=agent.last_learning_metrics.copy()))
    return rows


def summary(rows):
    result=summarize_programs(rows)
    result.update(successes=sum(r['success'] for r in rows),
                  hidden_successes=sum(bool(r['hidden_success']) for r in rows),
                  timeouts=sum(r['status']=='timeout' or r['hidden_status']=='timeout' for r in rows),
                  per_task={k:dict(attempts=sum(r['task']==k for r in rows),
                                   hidden_successes=sum(r['task']==k and bool(r['hidden_success']) for r in rows))
                            for k in MIXED_KINDS})
    return result


def evaluation(agent,profile,seed,duration_ms,world_class=PythonCodeWorld):
    candidate=copy.deepcopy(agent)
    candidate.rng=np.random.default_rng(seed+8000000)
    weights=candidate.readout.weights.copy(); updates=candidate.readout.updates
    rows=measure(candidate,profile,seed=seed+9000000,episodes=36,duration_ms=duration_ms,learn=False,world_class=world_class)
    assert np.array_equal(weights,candidate.readout.weights) and updates==candidate.readout.updates
    return rows


def run(source,output,episodes=96):
    if type(episodes) is not int or not 3<=episodes<=120 or episodes%3:
        raise ValueError('training budget must be 3..120 and balanced')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    data=Path(source).read_bytes();snapshot=output/'source_live_state.npz';snapshot.write_bytes(data)
    protocol=dict(source=str(source),source_sha256=hashlib.sha256(data).hexdigest(),seeds=[7,11,23],
                  profiles=PROFILES,training_per_seed=episodes,evaluation_per_condition=36,
                  task='mixed',max_tokens=16,automatic_promotion=False,
                  primary='Paired heldout empty-output rate; success and timeouts are guardrails.',
                  gate='Every seed: fewer empty heldout programs; pooled hidden success >= control; no extra timeouts.',
                  note='Before evaluation uses each profile: random exploration alone is not learned improvement.')
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    sources=[__file__,'experiments/diagnose_repetition.py','flycore/readout.py','worlds/python_world.py','worlds/python_worker.py']
    (output/'source_hashes.json').write_text(json.dumps({p:sha256_file(p) for p in sources},indent=2),encoding='utf-8')
    session=LiveSession(output=output/'bootstrap',resume=False)
    restore_live(session,snapshot)
    runs=[]
    for seed in protocol['seeds']:
        for name,profile in PROFILES.items():
            folder=output/f'seed-{seed}'/name;folder.mkdir(parents=True)
            agent=copy.deepcopy(session.agent);agent.capture_spike_frames=False;agent.learning_enabled=True
            agent.rng=np.random.default_rng(seed+1000000)
            agent.simulate=MethodType(checked_simulate,agent)
            agent.decode_action=MethodType(observed_decode,agent)
            agent.readout.temperature=profile['temperature'];agent.readout.entropy_bonus=profile['entropy_bonus']
            agent.readout.warmup_updates=0
            duration=session.config['duration_ms']
            before=evaluation(agent,profile,seed,duration)
            training=measure(agent,profile,seed=seed+2000000,episodes=episodes,duration_ms=duration,learn=True)
            after=evaluation(agent,profile,seed,duration)
            assert agent.readout.updates==session.agent.readout.updates+episodes
            assert np.isfinite(agent.readout.weights).all()
            agent.save_checkpoint(folder/'endpoint.npz')
            for key,rows in [('before',before),('training',training),('after',after)]:
                (folder/(key+'.json')).write_text(json.dumps(rows,allow_nan=False),encoding='utf-8')
            record=dict(seed=seed,profile=name,before=summary(before),training=summary(training),after=summary(after))
            runs.append(record)
            print(json.dumps(dict(seed=seed,profile=name,before_empty=record['before']['empty_programs'],
                                 after_empty=record['after']['empty_programs'],
                                 hidden=record['after']['hidden_successes'],
                                 arithmetic=record['training']['arithmetic_actions'])),flush=True)
            (output/'progress.json').write_text(json.dumps(runs,indent=2),encoding='utf-8')
    assert sha256_file(snapshot)==protocol['source_sha256']
    report=dict(protocol=protocol,runs=runs,status='completed',automatic_promotion=False)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=96)
    args=parser.parse_args()
    run(args.source,args.output,args.episodes)
