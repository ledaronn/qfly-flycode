"""Matched numeric-example probes: encoding vs sensory delay, without training."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import latest_path, restore_live
from flycore.live_session import LiveSession
from worlds.curriculum import Task
from worlds.example_encoding import encode_pair, ENCODINGS
from worlds.example_world import EncodedWorld
from worlds.python_world import PythonCodeWorld, ARITHMETIC_KINDS, MIXED_SPLITS, target_for
from .train_mixed_python import checked_simulate


def smooth_readout_activity(self):
    if self.zero_readout_activity:return np.zeros(len(self.actions))
    scaled=self.neural_activity*self.feature_scale
    return scaled/(1+scaled)


def warmed_simulate(self,duration_ms):
    # Sensory settling precedes the first decision; all currents still traverse
    # the measured graph. These 36 ticks count as actual simulation work.
    if self.simulation_steps==0:checked_simulate(self,36)
    return checked_simulate(self,duration_ms)


def classify(rows, key, position):
    selected=[r for r in rows if r['position']==position]
    train=[r for r in selected if r['split']=='train']
    held=[r for r in selected if r['split']=='heldout']
    centers=np.array([np.mean([r[key] for r in train if r['task']==k],axis=0) for k in ARITHMETIC_KINDS])
    predicted=[ARITHMETIC_KINDS[int(np.argmin(np.sum((centers-r[key])**2,axis=1)))] for r in held]
    return dict(accuracy=sum(p==r['task'] for p,r in zip(predicted,held))/len(held),
                correct=sum(p==r['task'] for p,r in zip(predicted,held)),total=len(held),
                confusion={k:{q:sum(r['task']==k and p==q for r,p in zip(held,predicted))
                              for q in ARITHMETIC_KINDS} for k in ARITHMETIC_KINDS})


def probe(agent, encoding, warmup_ms, *, seed=1701, blocks=20):
    candidate=copy.deepcopy(agent);candidate.capture_spike_frames=False
    initial=candidate.readout.weights.copy();rng=np.random.default_rng(seed)
    rows=[]
    for split in ('train','heldout'):
        for block in range(blocks):
            xs=list(map(int,rng.choice(MIXED_SPLITS[split][0],size=3,replace=False)))
            for kind in ARITHMETIC_KINDS:
                world=EncodedWorld(kind,encoding=encoding,require_output=True,max_tokens=16)
                world.task=Task(2,kind,tuple((x,target_for(kind,x)) for x in xs),(),())
                candidate.reset()
                for position,prefix_action in enumerate(('INPUT','CONST_1',None)):
                    observation=world.observe();candidate.inject_observation(observation)
                    if position==0 and warmup_ms:candidate.simulate(warmup_ms)
                    candidate.simulate(12)
                    if not candidate.last_finite or candidate.last_voltage_min < -200 or candidate.last_voltage_max > 0:
                        raise RuntimeError('neural probe stability gate failed')
                    features=candidate.readout_activity()
                    _,probabilities=candidate.readout.distribution(features,world.action_mask())
                    rows.append(dict(split=split,block=block,task=kind,position=position,
                                     examples=world.task.examples,observation=observation.tolist(),
                                     raw_activity=candidate.neural_activity.tolist(),features=features.tolist(),
                                     probabilities=probabilities.tolist()))
                    if prefix_action:world.program.append(prefix_action)
    assert np.array_equal(initial,candidate.readout.weights)
    summary=[]
    for position in range(3):
        selected=[r for r in rows if r['position']==position]
        identical=0
        for split in ('train','heldout'):
            for block in range(blocks):
                group=np.array([r['features'] for r in selected if r['split']==split and r['block']==block])
                identical+=int(np.all(group==group[0]))
        summary.append(dict(position=position,paired_blocks=2*blocks,identical_task_features=identical,
                            clipped=classify(rows,'features',position),raw=classify(rows,'raw_activity',position),
                            observation=classify(rows,'observation',position)))
    return dict(encoding=encoding,warmup_ms=warmup_ms,seed=seed,blocks=blocks,summary=summary,rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=args.source or latest_path('data/runs/live-python')
    args.output.mkdir(parents=True,exist_ok=False)
    snapshot=args.output/'source_live_state.npz';snapshot.write_bytes(source.read_bytes())
    protocol=dict(source=str(source),source_sha256=sha256_file(snapshot),encodings=ENCODINGS,warmups=[0,36],
                  diagnostic_only=True,shared_stage_cue=2,prefix=['INPUT','CONST_1'],blocks_per_split=20,
                  classifier='Nearest centroid fitted on train inputs; scored on disjoint heldout inputs.',
                  note='Labels and fixed prefixes are diagnostic only, never policy training demonstrations.')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    session=LiveSession(output=args.output/'bootstrap',resume=False);restore_live(session,snapshot)
    report=[]
    for encoding in ENCODINGS:
        for warmup in protocol['warmups']:
            measured=probe(session.agent,encoding,warmup)
            (args.output/f'{encoding}-{warmup}.json').write_text(json.dumps(measured,allow_nan=False),encoding='utf-8')
            record={k:v for k,v in measured.items() if k!='rows'};report.append(record)
            print(json.dumps(dict(encoding=encoding,warmup=warmup,
                                 accuracy=[p['clipped']['accuracy'] for p in record['summary']],
                                 raw=[p['raw']['accuracy'] for p in record['summary']])),flush=True)
    (args.output/'report.json').write_text(json.dumps(dict(protocol=protocol,runs=report),indent=2),encoding='utf-8')


if __name__=='__main__':main()
