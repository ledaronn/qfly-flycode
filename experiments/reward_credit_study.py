"""Replay existing own-action traces to audit reward effects, without retraining."""

import copy
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import restore_live
from flycore.live_session import LiveSession
from flycore.reward_diagnostics import update_diagnostics
from flycore.self_imitation import reinforce_success
from worlds.python_world import ARITHMETIC_KINDS,MIXED_SPLITS,target_for
from worlds.python_worker import execute


def main():
    root=Path('data/runs/discovery-reinforcement')
    original=json.loads((root/'report.json').read_text(encoding='utf-8'))
    protocol=original['protocol']
    assert sha256_file(root/'source_live_state.npz')==protocol['source_sha256']
    output=Path('data/runs/reward-credit-study');output.mkdir(parents=True,exist_ok=False)
    (output/'protocol.json').write_text(json.dumps(dict(source=str(root),source_sha256=protocol['source_sha256'],
        mode='Replay original own-action cached neural states, no new training',
        anchors='First successful training trajectory per task in each original run; posthoc frozen measurement panel',
        counterfactuals=['no entropy','entropy only','bias only','neural weights only'],
        automatic_promotion=False),indent=2),encoding='utf-8')
    session=LiveSession(output=output/'bootstrap',resume=False)
    restore_live(session,root/'source_live_state.npz')
    results=[]
    for run in original['runs']:
        seed,variant=run['seed'],run['variant'];folder=root/f'seed-{seed}'/variant
        rows=[json.loads(line) for line in (folder/'training.jsonl').read_text(encoding='utf-8').splitlines()]
        anchors={}
        for row in rows:
            if row['success'] and row['task'] not in anchors:
                values=execute(row['program'],list(MIXED_SPLITS['train'][1]),16)
                assert all(v['status']=='ok' and v['output']==target_for(row['task'],x)
                           for v,x in zip(values,MIXED_SPLITS['train'][1]))
                anchors[row['task']]=row['trace']
        readout=copy.deepcopy(session.agent.readout)
        readout.temperature=2;readout.entropy_bonus=.05;readout.warmup_updates=0
        replays=json.loads((folder/'replay.json').read_text(encoding='utf-8'))
        at_episode={}
        for replay in replays:at_episode.setdefault(replay['at_episode'],[]).append(replay)
        measured=[]
        for row in rows:
            assert len(row['program'])==len(row['trace'])
            readout,effect=update_diagnostics(readout,row['trace'],row['reward'],anchors)
            np.testing.assert_allclose(effect['logp_before'],row['logp_before_reward'],rtol=0,atol=1e-10)
            np.testing.assert_allclose(effect['logp_after'],row['logp_after_reward'],rtol=0,atol=1e-10)
            measured.append(dict(episode=row['episode'],task=row['task'],success=row['success'],
                                 program=row['program'],**effect))
            for replay in at_episode.get(row['episode'],[]):
                source=rows[replay['source_episode']-1]
                assert source['success'] and source['task']==replay['task']
                metrics=reinforce_success(readout,source['trace'],learning_rate=.2,max_step_norm=.1)
                np.testing.assert_allclose(metrics['after_log_probability'],replay['after_log_probability'],rtol=0,atol=1e-10)
        with np.load(folder/'endpoint.npz',allow_pickle=False) as archive:
            difference=float(np.max(np.abs(readout.weights-archive['readout'])))
            np.testing.assert_allclose(readout.weights,archive['readout'],rtol=0,atol=1e-10)
            metadata=json.loads(str(archive['metadata']))
            assert readout.updates==metadata['updates']
            np.testing.assert_allclose(readout.baseline,metadata['baseline'],rtol=0,atol=1e-12)
        (output/f'seed-{seed}-{variant}.json').write_text(json.dumps(measured,allow_nan=False),encoding='utf-8')
        results.append(dict(seed=seed,variant=variant,episodes=len(rows),extra_replay_steps=len(replays),
                            endpoint_max_difference=difference,anchor_tasks=list(anchors)))
        print(json.dumps(results[-1]),flush=True)
    (output/'report.json').write_text(json.dumps(dict(status='reproduced',runs=results,
        source_sha256=protocol['source_sha256'],new_training_episodes=0),indent=2),encoding='utf-8')


if __name__=='__main__':main()
