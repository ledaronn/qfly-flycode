"""Finish interrupted evaluation from research endpoints; never retrain."""

import copy
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import restore_live
from flycore.live_session import LiveSession
from flycore.neural_history import attach_history
from .window_learning_study import evaluate,summary


def restore_endpoint(source,folder,variant):
    agent=copy.deepcopy(source)
    attach_history(agent,variant)
    agent.capture_spike_frames=False
    agent.readout.temperature=2
    agent.readout.entropy_bonus=.05
    agent.readout.warmup_updates=0
    with np.load(folder/'endpoint.npz',allow_pickle=False) as archive:
        for name,expected in [('neuron_ids',agent.ids),('matrix_data',agent.base_matrix.data),
                              ('matrix_indices',agent.base_matrix.indices),('matrix_indptr',agent.base_matrix.indptr)]:
            np.testing.assert_array_equal(archive[name],expected)
        weights=archive['readout'].copy()
        if weights.shape!=(8,25) or not np.isfinite(weights).all():raise ValueError('invalid history endpoint')
        meta=json.loads(str(archive['metadata']))
    np.testing.assert_array_equal(meta['feature_scale'],agent.feature_scale)
    assert meta['include_bias']==agent.readout.include_bias
    agent.readout.weights[:]=weights
    agent.readout.baseline=meta['baseline']
    agent.readout.updates=meta['updates']
    agent.episodes_completed=meta['episodes']
    agent.rng.bit_generator.state=meta['rng_state']
    return agent


def main():
    root=Path('data/runs/history-learning-study')
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    assert sha256_file(root/'source_live_state.npz')==protocol['source_sha256']
    for name,value in json.loads((root/'source_hashes.json').read_text(encoding='utf-8')).items():
        assert sha256_file(name)==value
    session=LiveSession(output=root/'recovery-bootstrap',resume=False)
    restore_live(session,root/'source_live_state.npz')
    runs=[];recovered=[];validated=[]
    for seed in protocol['seeds']:
        for variant in protocol['variants']:
            folder=root/f'seed-{seed}'/variant
            training=[json.loads(line) for line in (folder/'training.jsonl').read_text(encoding='utf-8').splitlines()]
            assert len(training)==protocol['training_per_seed']
            agent=restore_endpoint(session.agent,folder,variant)
            assert agent.readout.updates==session.agent.readout.updates+len(training)
            record=dict(seed=seed,variant=variant,initial_updates=session.agent.readout.updates,
                        updates=agent.readout.updates,training=summary(training))
            phases=['before','after','after_zero','after_wrong']
            if variant=='history':phases.append('after_drop_history')
            for phase in phases:
                path=folder/f'{phase}.json'
                if not path.exists():
                    assert phase=='after_drop_history', 'only missing history-ablation recovery authorized'
                    original=json.loads((folder/'after.json').read_text(encoding='utf-8'))
                    check=evaluate(agent,12,seed,episodes=32)
                    assert [(r['program'],r['hidden_success']) for r in check]==[(r['program'],r['hidden_success']) for r in original]
                    validated.append(dict(seed=seed,variant=variant,episodes=32))
                    ablated=copy.deepcopy(agent);ablated.disable_history=True
                    rows=evaluate(ablated,12,seed,episodes=32)
                    path.write_text(json.dumps(rows,allow_nan=False),encoding='utf-8')
                    recovered.append(str(path))
                rows=json.loads(path.read_text(encoding='utf-8'))
                assert len(rows)==(16 if phase=='before' else 32)
                record[phase]=summary(rows)
            runs.append(record)
    (root/'recovery.json').write_text(json.dumps(dict(retrained_episodes=0,recovered=recovered,
        endpoint_validation=validated,recovery_source_sha256=sha256_file(__file__)),indent=2),encoding='utf-8')
    (root/'report.json').write_text(json.dumps(dict(status='completed',protocol=protocol,runs=runs),indent=2),encoding='utf-8')
    print(json.dumps(dict(retrained_episodes=0,recovered=recovered,validated=validated)))


if __name__=='__main__':main()
