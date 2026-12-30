"""Read-only endpoint comparison of exploratory, cool and greedy decoding."""

import copy
import json
from pathlib import Path
from types import MethodType

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import restore_live
from flycore.live_session import LiveSession
from flycore.training import run_episode
from .discovery_reinforcement import make_world
from .task_signal_study import smooth_readout_activity,warmed_simulate
from .window_learning_study import summary


SETTINGS={'explore':(2.,False),'cool':(.5,False),'greedy':(2.,True)}


def restore_research_endpoint(source,path):
    """Restore only a graph-matching eight-feature research endpoint into a copy."""
    candidate=copy.deepcopy(source);candidate.reset()
    with np.load(path,allow_pickle=False) as archive:
        for name,expected in [('neuron_ids',candidate.ids),('matrix_data',candidate.base_matrix.data),
                              ('matrix_indices',candidate.base_matrix.indices),('matrix_indptr',candidate.base_matrix.indptr)]:
            np.testing.assert_array_equal(archive[name],expected)
        weights=archive['readout'].copy();meta=json.loads(str(archive['metadata']))
    if weights.shape!=(8,9) or not np.isfinite(weights).all():raise ValueError('finite eight-feature endpoint required')
    if (meta['format']!='population-pilot-endpoint-v1' or meta['include_bias']!=candidate.readout.include_bias
            or not np.isfinite(meta['baseline']) or any(type(meta[k]) is not int or meta[k]<0 for k in ('updates','episodes'))):
        raise ValueError('invalid research endpoint metadata')
    np.testing.assert_array_equal(meta['feature_scale'],candidate.feature_scale)
    if meta['condition']!=candidate.condition:raise ValueError('matching graph condition required')
    candidate.readout.weights[:]=weights;candidate.readout.baseline=meta['baseline']
    candidate.readout.updates=meta['updates'];candidate.episodes_completed=meta['episodes']
    candidate.rng.bit_generator.state=meta['rng_state']
    candidate.zero_readout_activity=False;candidate.capture_spike_frames=False
    candidate.readout.temperature=2;candidate.readout.entropy_bonus=.05;candidate.readout.warmup_updates=0
    candidate.simulate=MethodType(warmed_simulate,candidate)
    candidate.readout_activity=MethodType(smooth_readout_activity,candidate)
    return candidate


def evaluate_selection(agent,seed,setting='explore',mode='live',episodes=32):
    if setting not in SETTINGS or mode not in ('live','zero','wrong') or type(episodes) is not int or episodes<=0 or episodes%4:
        raise ValueError('known setting/control and balanced episode count required')
    candidate=copy.deepcopy(agent)
    candidate.rng=np.random.default_rng(seed+8000000)
    candidate.readout.temperature,deterministic=SETTINGS[setting]
    candidate.zero_readout_activity=mode=='zero'
    weights=candidate.readout.weights.copy();baseline=candidate.readout.baseline;updates=candidate.readout.updates
    matrix=candidate.base_matrix.data.copy();initial_rng=json.dumps(candidate.rng.bit_generator.state)
    world=make_world('expression',seed+9000000,'heldout',mode=='wrong');rows=[]
    for episode in range(1,episodes+1):
        result=run_episode(candidate,world,learn=False,mask_actions=True,max_actions=16,duration_ms=12,deterministic=deterministic)
        hidden=world.evaluator.evaluate(world.program,world.task,hidden=True)
        rows.append(dict(episode=episode,task=world.active_task,examples=world.task.examples,program=list(result.actions),
            source=world.source,success=world.evaluation.success,reward=result.reward,status=world.evaluation.status,
            hidden_success=hidden.success,hidden_status=hidden.status,simulation_steps=result.simulation_steps,
            spikes=result.spikes,metrics={}))
    np.testing.assert_array_equal(weights,candidate.readout.weights)
    np.testing.assert_array_equal(matrix,candidate.base_matrix.data)
    assert updates==candidate.readout.updates and baseline==candidate.readout.baseline
    if deterministic:assert json.dumps(candidate.rng.bit_generator.state)==initial_rng
    return rows


def main():
    root=Path('data/runs/distance-reward-study')
    original=json.loads((root/'report.json').read_text(encoding='utf-8'))
    output=Path('data/runs/selection-evaluation-study');output.mkdir(parents=True,exist_ok=False)
    source=root/'source_live_state.npz'
    assert sha256_file(source)==original['protocol']['source_sha256']
    protocol=dict(source=str(root),source_sha256=sha256_file(source),seeds=[7,11,23],variants=['original','distance'],
        settings={k:dict(temperature=t,deterministic=d) for k,(t,d) in SETTINGS.items()},episodes_per_condition=32,
        controls=['live','zero','wrong'],cached_explore_episodes=576,new_comparison_episodes=1152,
        restore_validation_episodes=24,new_training_episodes=0,automatic_promotion=False,
        gate='Each new task >=25%; new settings beat explore on new tasks; live beats zero/wrong; identity retained; constants not increased; no timeouts',
        note='Settings fixed before evaluation. Same endpoints/tasks/examples; no reward updates, hidden data training or tuning. Greedy fixed argmax tie-breaking.')
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    names=[__file__,'flycore/readout.py','flycore/training.py','experiments/task_signal_study.py','experiments/discovery_reinforcement.py',
        'worlds/python_world.py','worlds/python_worker.py','worlds/expression_world.py','worlds/example_world.py','worlds/example_encoding.py']
    provenance=dict(code={str(p):sha256_file(p) for p in names},inputs={str(source):sha256_file(source)})
    session=LiveSession(output=output/'bootstrap',resume=False);restore_live(session,source)
    records=[]
    for seed in protocol['seeds']:
        for variant in protocol['variants']:
            folder=root/f'seed-{seed}'/variant
            endpoint=folder/'endpoint.npz';provenance['inputs'][str(endpoint)]=sha256_file(endpoint)
            candidate=restore_research_endpoint(session.agent,endpoint)
            assert candidate.readout.updates==session.agent.readout.updates+128
            target=output/f'seed-{seed}'/variant;target.mkdir(parents=True)
            cached={}
            for mode,phase in [('live','after'),('zero','after_zero'),('wrong','after_wrong')]:
                path=folder/f'{phase}.json';provenance['inputs'][str(path)]=sha256_file(path)
                cached[mode]=json.loads(path.read_text(encoding='utf-8'))
                assert len(cached[mode])==32
            validation=evaluate_selection(candidate,seed,episodes=4)
            assert [(r['program'],r['hidden_success']) for r in validation]==[(r['program'],r['hidden_success']) for r in cached['live'][:4]]
            (target/'restore_validation.json').write_text(json.dumps(validation),encoding='utf-8')
            for setting in SETTINGS:
                for mode in protocol['controls']:
                    rows=cached[mode] if setting=='explore' else evaluate_selection(candidate,seed,setting,mode)
                    (target/f'{setting}-{mode}.json').write_text(json.dumps(rows,allow_nan=False),encoding='utf-8')
                    records.append(dict(seed=seed,variant=variant,setting=setting,mode=mode,updates=candidate.readout.updates,summary=summary(rows)))
                (output/'progress.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
                print(json.dumps(dict(seed=seed,variant=variant,setting=setting,live=records[-3]['summary'])),flush=True)
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    (output/'report.json').write_text(json.dumps(dict(status='completed',protocol=protocol,runs=records),indent=2),encoding='utf-8')


if __name__=='__main__':main()
