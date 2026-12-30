"""Thread-safe interactive Python sessions using the measured population engine."""

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
import uuid

import numpy as np
import yaml

from experiments.calibrate_connectome import load_candidate
from experiments.generalization_controls import load_endpoint
from .connectome_data import sha256_file
from .neural_view import brain_geometry, neural_snapshot
from .policy_diagnostics import decision_snapshot, repetition_snapshot
from .live_checkpoint import latest_path, save_live, restore_live, atomic_json
from worlds.python_world import PythonCodeWorld, TASKS, ALL_KINDS, SCHEDULES
from worlds.python_worker import PROGRAM_BUDGETS


class LiveSession:
    def __init__(self, pilot="data/runs/readout-dependence/scaled_bias", output="data/runs/live-python", seed=7, *, resume=True):
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.pilot, self.output, self.seed = Path(pilot), Path(output), seed
        self.config = yaml.safe_load((self.pilot/"config.yaml").read_text(encoding="utf-8"))
        self.circuit, self.populations, self.nt = load_candidate(self.config["candidate_folder"])
        self.running, self.learning, self.interval, self.limit = False, True, 0.7, 100
        self.max_tokens=8
        self.exploration=False
        self.checkpoint_status='Henüz kaydedilmedi'
        self.revision = 0
        self._initializing=True
        checkpoint=latest_path(self.output) if resume else None
        self.reset("identity")
        if checkpoint:
            restore_live(self,checkpoint)
            self._record_parent(checkpoint,'exact_live_resume')
        elif resume:
            self._import_legacy()
        for kind in ALL_KINDS:
            self.per_task.setdefault(kind,dict(attempts=0,successes=0))
        self._initializing=False
        save_live(self)

    def _record_parent(self,path,mode):
        manifest=json.loads((self.folder/'session.json').read_text(encoding='utf-8'))
        manifest.update(parent_checkpoint=str(path),continuation=mode,task=self.world.task_name,
                        max_tokens=self.max_tokens)
        atomic_json(self.folder/'session.json',manifest)

    def _import_legacy(self):
        """Older endpoints have learned weights, but no in-progress world state."""
        for path in sorted(self.output.glob('*/latest_endpoint.npz'),reverse=True):
            manifest=json.loads((path.parent/'session.json').read_text(encoding='utf-8'))
            if manifest.get('config')!=self.config or manifest.get('seed')!=self.seed:continue
            with np.load(path,allow_pickle=False) as stored:
                meta=json.loads(str(stored['metadata']))
                if (not np.array_equal(stored['neuron_ids'],self.agent.ids) or
                    not np.array_equal(stored['matrix_indices'],self.agent.base_matrix.indices) or
                    not np.array_equal(stored['matrix_indptr'],self.agent.base_matrix.indptr)):
                    raise ValueError('legacy checkpoint graph mismatch')
                for key in ('readout','matrix_data'):
                    if not np.isfinite(stored[key]).all():raise ValueError('invalid legacy weights')
                self.agent.readout.weights[:]=stored['readout']
                self.agent.base_matrix.data[:]=stored['matrix_data']
                self.agent.readout.baseline=meta['baseline'];self.agent.readout.updates=meta['updates']
                self.agent.rng.bit_generator.state=meta['rng_state']
                self.agent.episodes_completed=meta['episodes']
            self.episode=self.agent.episodes_completed
            records_path=path.parent/'episodes.jsonl'
            records=[json.loads(line) for line in records_path.read_text(encoding='utf-8').splitlines()] if records_path.exists() else []
            records=[r for r in records if r['episode']<=self.episode]
            self.successes=sum(r['result']['success'] for r in records)
            for r in records:
                kind=r.get('active_task',manifest['task'])
                if kind in self.per_task:
                    self.per_task[kind]['attempts']+=1;self.per_task[kind]['successes']+=int(r['result']['success'])
            self.history=[dict(episode=r['episode'],reward=r['result']['reward'],success=r['result']['success'],
                               active_task=r.get('active_task',manifest['task'])) for r in records[-100:]]
            self.world=PythonCodeWorld(manifest['task'],seed=self.seed+3000000)
            self.limit=max(100,self.episode)
            self._record_parent(path,'legacy_weights_and_rng; new episode and task schedule')
            return

    def reset(self, task_name):
        if task_name not in TASKS:
            raise ValueError("unknown task")
        with self.lock:
            self.running = False
            stage = TASKS[task_name][0]
            endpoint = self.pilot/f"seed-{self.seed}"/"original"/f"stage-{stage}"/"endpoint.npz"
            self.agent = load_endpoint(self.config, self.circuit, self.populations, self.nt, endpoint, self.seed)
            self.agent.learning_enabled = self.learning
            self.world = PythonCodeWorld(task_name, seed=self.seed+3000000,max_tokens=self.max_tokens,
                                         require_output=self.exploration)
            if self.exploration:self._set_exploration(True)
            self.folder = self.output/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"-"+uuid.uuid4().hex[:8])
            self.folder.mkdir(parents=True)
            manifest = dict(task=task_name, source_endpoint=str(endpoint), source_sha256=sha256_file(endpoint),
                            seed=self.seed, graph_neurons=len(self.agent.ids), graph_edges=self.agent.base_matrix.nnz,
                            model="MaleCNS v1.0 population LIF + learned readout", internal_plasticity=False,
                            python="bounded generated statements, actual isolated Python process",
                            reward="success +1; valid failure -0.1-0.4*(1-fraction); invalid -0.75; timeout -1",
                            learning=self.learning, config=self.config, task_seed=self.seed+3000000,
                            max_tokens=self.max_tokens,exploration=self.exploration,
                            task_schedule=f"Shuffled blocks of {len(SCHEDULES[task_name])}; shared Stage 2 cue" if task_name in SCHEDULES else "fixed")
            (self.folder/"session.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
            self.episode = self.successes = 0
            self.limit=100
            self.per_task = {kind:dict(attempts=0,successes=0) for kind in ALL_KINDS}
            self.history, self.result, self.error = [], None, None
            self.decision, self.program_decisions, self.recent_programs = None, [], []
            self.token = None
            self.phase = "ready"
            self.agent.reset()
            self.agent.capture_spike_frames = True
            self.neural_sequence, self.neural_elapsed_ms = 0, 0.0
            self.neural = neural_snapshot(self.agent, sequence=0, elapsed_ms=0)
            if not hasattr(self,'geometry'):
                self.geometry = brain_geometry(self.agent, Path(self.config["candidate_folder"])/"neurons.parquet")
            self.revision += 1
            if not self._initializing:save_live(self)

    def command(self, payload):
        with self.lock:
            action = payload.get("action")
            if action == "reset":
                if self.running:raise ValueError('Önce duraklatın.')
                self.reset(payload.get("task", self.world.task_name))
            elif action == 'next_round':
                if self.running or (self.world.program and not self.world.done()):
                    raise ValueError('Yeni tur için programı tamamlayıp duraklatın.')
                task=payload.get('task',self.world.task_name)
                if task not in TASKS:raise ValueError('unknown task')
                if task!=self.world.task_name:
                    previous=self.world.evaluation
                    self.world=PythonCodeWorld(task,seed=self.seed+3000000+self.episode,max_tokens=self.max_tokens,
                                               require_output=self.exploration)
                    if previous:
                        self.world.previous_reward=previous.reward
                        self.world.previous_status=1.0 if previous.valid else -1.0
                    self.agent.reset();self.result=None;self.token=None;self.phase='ready'
                    self.decision=None;self.program_decisions=[]
                    self.neural=neural_snapshot(self.agent,sequence=self.neural_sequence,elapsed_ms=self.neural_elapsed_ms)
                self.limit=self.episode+100
            elif action == "start":
                if self.episode >= self.limit:
                    raise ValueError("Oturum sınırına ulaşıldı; yeni oturum başlatın.")
                self.running = True
            elif action == "pause":
                self.running = False
            elif action == "step":
                if self.running:
                    raise ValueError("Tek adım için önce duraklatın.")
                self._step()
            elif action == "settings":
                if self.running or (self.world.program and not self.world.done()):
                    raise ValueError("Ayarları yeni bölümden önce, duraklatılmış halde değiştirin.")
                if 'exploration' in payload:
                    if type(payload['exploration']) is not bool:raise ValueError('exploration must be boolean')
                    self._set_exploration(payload['exploration'])
                if "learning" in payload:
                    if type(payload["learning"]) is not bool:
                        raise ValueError("learning must be boolean")
                    self.learning = payload["learning"]
                    self.agent.learning_enabled = self.learning
                if "interval" in payload:
                    interval = payload["interval"]
                    if type(interval) not in (int,float) or not 0.15 <= interval <= 2:
                        raise ValueError("invalid speed")
                    self.interval = interval
                if 'max_tokens' in payload:
                    budget=payload['max_tokens']
                    if type(budget) is not int or budget not in PROGRAM_BUDGETS:
                        raise ValueError('invalid_program_budget')
                    self.max_tokens=budget
                    if not self.world.program:
                        self.world.max_tokens=budget;self.world.evaluator.limits['max_program_length']=budget
            else:
                raise ValueError("unknown action")
            self.revision += 1
            save_live(self)
            return self.snapshot()

    def _set_exploration(self, enabled):
        self.exploration=enabled
        self.world.require_output=enabled
        self.agent.readout.temperature=2.0 if enabled else 1.0
        self.agent.readout.entropy_bonus=.05 if enabled else .01
        self.agent.readout.warmup_updates=0

    def _step(self):
        if self.episode >= self.limit:
            self.running = False
            return
        if self.world.done():
            self.world.reset(); self.agent.reset()
            self.world.max_tokens=self.max_tokens
            self.world.evaluator.limits['max_program_length']=self.max_tokens
            self.result, self.token = None, None
            self.decision=None;self.program_decisions=[]
        self.agent.inject_observation(self.world.observe())
        self.agent.simulate(self.config["duration_ms"])
        if not self.agent.last_finite or self.agent.last_voltage_min < -200 or self.agent.last_voltage_max > 0:
            raise RuntimeError("Nöral kararlılık sınırı aşıldı.")
        self.neural_sequence += 1
        self.neural_elapsed_ms += self.config["duration_ms"]
        self.neural = neural_snapshot(self.agent, sequence=self.neural_sequence, elapsed_ms=self.neural_elapsed_ms)
        mask=self.world.action_mask()
        self.decision=decision_snapshot(self.agent,mask,len(self.world.program))
        self.token = self.agent.decode_action(mask)
        self.decision['selected']=self.token
        self.program_decisions.append(copy.deepcopy(self.decision))
        self.world.step(self.token)
        self.phase = "coding"
        if self.world.done():
            evaluation = self.world.evaluation
            self.agent.finish_episode(evaluation.reward)
            self.agent.episodes_completed += 1
            self.episode += 1; self.successes += int(evaluation.success)
            count = self.per_task[self.world.active_task]
            count["attempts"] += 1; count["successes"] += int(evaluation.success)
            self.phase = "success" if evaluation.success else "failure"
            self.result = dict(success=evaluation.success, reward=evaluation.reward, status=evaluation.status,
                               active_task=self.world.active_task,
                               passed=evaluation.tests_passed, total=evaluation.tests_total,
                               tests=[dict(input=x, expected=y, actual=r["output"], status=r["status"],
                                           passed=r["status"]=="ok" and r["output"]==y)
                                      for (x,y),r in zip(self.world.task.tests,evaluation.results)])
            record = dict(episode=self.episode, task=self.world.task_name, program=list(self.world.program),
                          active_task=self.world.active_task, examples=self.world.task.examples,
                          source=self.world.source, learning=self.learning, spikes=self.agent.spikes,
                          result=self.result, learning_metrics=self.agent.last_learning_metrics,
                          decisions=copy.deepcopy(self.program_decisions),exploration=self.exploration)
            with (self.folder/"episodes.jsonl").open("a",encoding="utf-8") as handle:
                handle.write(json.dumps(record,allow_nan=False)+"\n")
            self.history.append(dict(episode=self.episode,reward=evaluation.reward,success=evaluation.success,
                                     active_task=self.world.active_task))
            self.history = self.history[-100:]
            self.recent_programs.append(dict(episode=self.episode,program=list(self.world.program),
                                             task=self.world.active_task,status=evaluation.status,
                                             success=evaluation.success))
            self.recent_programs=self.recent_programs[-40:]
            self.agent.save_checkpoint(self.folder/"latest_endpoint.npz")
            if self.episode >= self.limit:
                self.running = False
        self.revision += 1
        save_live(self)

    def snapshot(self):
        with self.lock:
            activity = self.agent.readout_activity()
            return dict(revision=self.revision, running=self.running, learning=self.learning,
                        supports_continuation=True,max_tokens=self.max_tokens,program_limit=self.world.max_tokens,
                        checkpoint_status=self.checkpoint_status,
                        supports_exploration=True,exploration=self.exploration,
                        interval=self.interval, limit=self.limit, phase=self.phase, error=self.error,
                        episode=self.episode, successes=self.successes, task=self.world.task_name,
                        supports_mixed=True, active_task=self.world.active_task,
                        supports_arithmetic=True, task_kinds=list(SCHEDULES.get(self.world.task_name,())),
                        task_labels={kind:TASKS[kind][1] for kind in ALL_KINDS},
                        active_task_title=TASKS[self.world.active_task][1], per_task=copy.deepcopy(self.per_task),
                        task_title=TASKS[self.world.task_name][1], task_expression=TASKS[self.world.task_name][2],
                        examples=[dict(input=x,expected=y) for x,y in self.world.task.examples],
                        source=self.world.source, program=list(self.world.program), token=self.token,
                        activity=activity.tolist(), spikes=self.agent.spikes, neuron_count=len(self.agent.ids),
                        edge_count=self.agent.base_matrix.nnz, updates=self.agent.readout.updates,
                        neural=copy.deepcopy(self.neural),
                        policy=copy.deepcopy(self.decision), repetition=repetition_snapshot(self.recent_programs),
                        result=copy.deepcopy(self.result), history=copy.deepcopy(self.history),
                        session=str(self.folder), actions=list(self.agent.actions))

    def work(self):
        while not self.closed.is_set():
            with self.lock:
                if self.running:
                    try:
                        self._step()
                    except Exception as error:
                        self.error = str(error); self.running = False; self.phase = "error"; self.revision += 1
                delay = max(self.interval,1.2) if self.world.done() else self.interval
            self.closed.wait(delay if self.running else 0.1)
