"""Atomic, pickle-free live checkpoints, including in-progress learning state."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import uuid

import numpy as np

from worlds.curriculum import Task
from worlds.evaluator import Evaluation
from worlds.python_world import PythonCodeWorld

SESSION_FIELDS = ('learning','interval','limit','episode','successes','per_task','history',
                  'result','error','token','phase','neural_sequence','neural_elapsed_ms','neural','max_tokens')
AGENT_FIELDS = ('spikes','simulation_steps','episodes_completed','last_learning_metrics',
                'last_spike_trace','last_spike_frames','learning_enabled')
ARRAY_FIELDS = ('encoded','neural_activity','last_spike_counts')
OPTIONAL_SESSION_FIELDS = ('decision','program_decisions','recent_programs','exploration')


def signature(session):
    h=hashlib.sha256(json.dumps(session.config,sort_keys=True).encode())
    for value in (session.agent.ids,session.agent.base_matrix.indices,session.agent.base_matrix.indptr,
                  session.agent.initial_matrix_data,session.agent.input_indices,session.agent.output_indices):
        h.update(value.tobytes())
    return h.hexdigest()


def atomic_replace(temporary,path):
    for attempt in range(4):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            if attempt==3 or getattr(error,'winerror',None) not in (5,32,33):raise
            time.sleep(.02*3**attempt)


def atomic_json(path, data):
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        atomic_replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def save_live(session):
    agent,world=session.agent,session.world
    arrays={name:getattr(agent,name) for name in ARRAY_FIELDS}
    arrays.update({'engine_'+name:getattr(agent.engine,name) for name in ('voltage','refractory','activity')})
    arrays['matrix_data']=agent.base_matrix.data
    readout={}
    for name,value in vars(agent.readout).items():
        if isinstance(value,np.ndarray):arrays['readout_'+name]=value
        else:readout[name]=value
    metadata=dict(format='flycode-live-v1',signature=signature(session),seed=session.seed,
                  session={name:getattr(session,name) for name in SESSION_FIELDS+OPTIONAL_SESSION_FIELDS},
                  agent={name:getattr(agent,name) for name in AGENT_FIELDS},readout=readout,
                  policy_rng=agent.rng.bit_generator.state,
                  world=dict(task_name=world.task_name,max_tokens=world.max_tokens,split=world.split,
                             require_output=world.require_output,
                             task=asdict(world.task),active_task=world.active_task,program=world.program,
                             evaluation=asdict(world.evaluation) if world.evaluation else None,
                             previous_status=world.previous_status,previous_reward=world.previous_reward,
                             pending_kinds=world._pending_kinds,
                             block_inputs=None if world._block_inputs is None else list(map(int,world._block_inputs)),
                             rng=world.task_rng.bit_generator.state))
    path=session.folder/'live_state.npz'
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temporary.open('wb') as handle:
            np.savez_compressed(handle,metadata=np.array(json.dumps(metadata,allow_nan=False)),**arrays)
        atomic_replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
    atomic_json(session.output/'latest-session.json',dict(folder=session.folder.name))
    session.checkpoint_status='Kaydedildi'


def latest_path(output):
    pointer=Path(output)/'latest-session.json'
    if not pointer.exists():return None
    folder=json.loads(pointer.read_text(encoding='utf-8'))['folder']
    if not isinstance(folder,str) or not folder or Path(folder).name!=folder or folder in ('.','..'):
        raise ValueError('invalid checkpoint folder')
    path=(Path(output)/folder/'live_state.npz').resolve()
    if not path.is_relative_to(Path(output).resolve()):raise ValueError('checkpoint outside output directory')
    return path


def restore_live(session, path):
    # Validate on a disposable candidate. Caller replaces the live session only on success.
    with np.load(path,allow_pickle=False) as stored:
        meta=json.loads(str(stored['metadata']))
        if meta['format']!='flycode-live-v1' or meta['signature']!=signature(session) or meta['seed']!=session.seed:
            raise ValueError('checkpoint graph/configuration mismatch')
        agent=session.agent
        for name in ARRAY_FIELDS:
            value=stored[name]
            if value.shape!=getattr(agent,name).shape or not np.isfinite(value).all():raise ValueError('invalid neural array')
            setattr(agent,name,value.copy())
        for name in ('voltage','refractory','activity'):
            value=stored['engine_'+name]
            if value.shape!=getattr(agent.engine,name).shape or not np.isfinite(value).all():raise ValueError('invalid engine array')
            setattr(agent.engine,name,value.copy())
        matrix=stored['matrix_data']
        if matrix.shape!=agent.base_matrix.data.shape or not np.isfinite(matrix).all():raise ValueError('invalid matrix')
        agent.base_matrix.data[:]=matrix
        for name,old in vars(agent.readout).copy().items():
            if isinstance(old,np.ndarray):
                value=stored['readout_'+name]
                variable=name in ('state_features','old_probabilities','action_masks')
                if ((not variable and value.shape!=old.shape) or
                    (variable and (value.ndim!=2 or value.shape[1]!=old.shape[1] or value.shape[0]>32)) or
                    not np.isfinite(value).all()):raise ValueError('invalid readout array')
                setattr(agent.readout,name,value.copy())
            elif name=='freeze_bias':setattr(agent.readout,name,bool(meta['readout'].get(name,False)))
            elif name=='activity_center':
                if 'readout_activity_center' in stored:
                    value=stored['readout_activity_center']
                    if value.shape!=(agent.readout.weights.shape[1]-1,) or not np.isfinite(value).all():
                        raise ValueError('invalid readout activity_center')
                    agent.readout.activity_center=value.copy()
                else:agent.readout.activity_center=None
            else:setattr(agent.readout,name,meta['readout'][name])
        for name in AGENT_FIELDS:setattr(agent,name,meta['agent'][name])
        agent.rng.bit_generator.state=meta['policy_rng']
        w=meta['world']; world=PythonCodeWorld(w['task_name'],split=w['split'],max_tokens=w['max_tokens'],
                                              require_output=w.get('require_output',False))
        task=w['task']
        for key in ('examples','tests','hidden_tests'):task[key]=tuple(map(tuple,task[key]))
        world.task=Task(**task)
        for name in ('active_task','program','previous_status','previous_reward'):setattr(world,name,w[name])
        evaluation=w['evaluation']
        if evaluation:
            evaluation['results']=tuple(evaluation['results']);world.evaluation=Evaluation(**evaluation)
        world._pending_kinds=w['pending_kinds'];world._block_inputs=w['block_inputs']
        world.task_rng.bit_generator.state=w['rng']
        session.world=world
        for name in SESSION_FIELDS:setattr(session,name,meta['session'][name])
        for name in OPTIONAL_SESSION_FIELDS:
            default=None if name=='decision' else False if name=='exploration' else []
            setattr(session,name,meta['session'].get(name,default))
        if 'recent_programs' not in meta['session']:
            log=Path(path).parent/'episodes.jsonl'
            if log.exists():
                records=[json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
                session.recent_programs=[dict(episode=r['episode'],program=r['program'],
                    task=r.get('active_task',r['task']),status=r['result']['status'],success=r['result']['success'])
                    for r in records if r['episode']<=session.episode][-40:]
        session.running=False
        session.agent.capture_spike_frames=True
        session.checkpoint_status='Kayıttan devam ediyor'
