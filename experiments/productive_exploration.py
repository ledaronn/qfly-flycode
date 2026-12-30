"""Follow-up: grammar forbids STOP before OUTPUT; exploration remains stochastic."""
import copy
import json
from pathlib import Path
from types import MethodType

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_session import LiveSession
from flycore.live_checkpoint import restore_live
from worlds.python_world import PythonCodeWorld
from .repetition_study import measure,evaluation,summary,observed_decode
from .train_mixed_python import checked_simulate


class OutputRequiredWorld(PythonCodeWorld):
    def action_mask(self):
        mask=super().action_mask()
        if 'OUTPUT' not in self.program:
            mask[self.actions.index('STOP')]=False
        return mask


def run():
    output=Path('data/runs/productive-exploration');output.mkdir(parents=True,exist_ok=False)
    source=Path('data/runs/repetition-diagnosis/source_live_state.npz')
    snapshot=output/'source_live_state.npz';snapshot.write_bytes(source.read_bytes())
    profile=dict(temperature=2.0,entropy_bonus=.05,empty_penalty=False)
    protocol=dict(source=str(source),source_sha256=sha256_file(snapshot),seeds=[7,11,23],
                  profile=profile,training_per_seed=96,evaluation_per_condition=36,
                  control='data/runs/repetition-study',max_tokens=16,task='mixed',
                  change='Syntax mask: STOP requires earlier OUTPUT. No targets or tests in mask.',
                  gate='Empty outputs fewer in every seed; pooled hidden success and executable count >= control; no extra timeouts.',
                  note='Follow-up after exploration/reward alone failed empty-output gate. Grammar is not learned competence.',
                  automatic_promotion=False)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    (output/'source_hashes.json').write_text(json.dumps({p:sha256_file(p) for p in [__file__,'experiments/repetition_study.py','worlds/python_world.py','flycore/readout.py']},indent=2),encoding='utf-8')
    session=LiveSession(output=output/'bootstrap',resume=False);restore_live(session,snapshot)
    records=[]
    for seed in protocol['seeds']:
        agent=copy.deepcopy(session.agent);agent.capture_spike_frames=False;agent.learning_enabled=True
        agent.rng=np.random.default_rng(seed+1000000)
        agent.simulate=MethodType(checked_simulate,agent);agent.decode_action=MethodType(observed_decode,agent)
        agent.readout.temperature=2;agent.readout.entropy_bonus=.05;agent.readout.warmup_updates=0
        folder=output/f'seed-{seed}';folder.mkdir()
        duration=session.config['duration_ms']
        before=evaluation(agent,profile,seed,duration,OutputRequiredWorld)
        training=measure(agent,profile,seed=seed+2000000,episodes=96,duration_ms=duration,learn=True,world_class=OutputRequiredWorld)
        after=evaluation(agent,profile,seed,duration,OutputRequiredWorld)
        agent.save_checkpoint(folder/'endpoint.npz')
        record=dict(seed=seed)
        for key,rows in [('before',before),('training',training),('after',after)]:
            (folder/(key+'.json')).write_text(json.dumps(rows,allow_nan=False),encoding='utf-8')
            record[key]=summary(rows);record[key]['executable']=sum(r['status']=='ok' for r in rows)
        records.append(record)
        print(json.dumps(record),flush=True)
    (output/'report.json').write_text(json.dumps(dict(protocol=protocol,runs=records,status='completed'),indent=2),encoding='utf-8')


if __name__=='__main__':run()
