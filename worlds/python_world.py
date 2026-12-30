"""Python World: neural action templates executed by a separate Python process."""

from pathlib import Path
import json
import subprocess
import sys

import numpy as np

from .curriculum import Task, curriculum_task
from .evaluator import Evaluation
from .population_world import PopulationCodeWorld
from .python_worker import render_python, PROGRAM_BUDGETS

TASKS = {"identity": (2, "Girdiyi geri ver", "solve(x) → x"),
         "constant_one": (1, "Her zaman 1 üret", "solve(x) → 1"),
         "constant_zero": (1, "Her zaman 0 üret", "solve(x) → 0"),
         "mixed": (2, "Karma görevler", "Görevi örneklerden çıkar"),
         "increment": (2, "Bir artır", "solve(x) → x + 1"),
         "decrement": (2, "Bir azalt", "solve(x) → x - 1"),
         "double": (2, "İki katını ver", "solve(x) → 2 * x"),
         "arithmetic": (2, "Aritmetik eğitimi", "Girdiyi ver / artır / azalt / iki kat")}
MIXED_KINDS = ("identity", "constant_one", "constant_zero")
ARITHMETIC_KINDS = ("identity", "increment", "decrement", "double")
NEW_KINDS = ARITHMETIC_KINDS[1:]
ALL_KINDS = MIXED_KINDS + NEW_KINDS
SCHEDULES = {"mixed": MIXED_KINDS, "arithmetic": ARITHMETIC_KINDS}
MIXED_SPLITS = {
    "train": ((-8, -6, -5, -2, 3, 4, 5, 6, 8, 10), (-9, -4, 0, 7, 21), (-101, -17, 2, 42, 257)),
    "heldout": ((-12, -10, -7, -3, 9, 11, 12, 15, 17, 23), (-19, -13, 0, 19, 31), (-257, -29, 29, 127, 511)),
}


def target_for(kind, x):
    if kind not in ALL_KINDS:
        raise ValueError("unknown task kind")
    return {"identity":x, "constant_one":1, "constant_zero":0,
            "increment":x+1, "decrement":x-1, "double":2*x}[kind]


class PythonEvaluator:
    def __init__(self, timeout=3.0, max_tokens=8):
        if type(max_tokens) is not int or max_tokens not in PROGRAM_BUDGETS:
            raise ValueError("invalid_program_budget")
        self.timeout = timeout
        self.limits = dict(max_stack=32, max_program_length=max_tokens)

    def evaluate(self, program, task, *, generation_limited=False, hidden=False):
        cases = task.hidden_tests if hidden else task.tests
        if not cases:
            raise ValueError("evaluation requires cases")
        failure = None
        try:
            render_python(program, self.limits["max_program_length"])
        except ValueError as error:
            failure = str(error)
        if generation_limited:
            failure = "generation_limit"
        if failure is None:
            try:
                worker = Path(__file__).with_name("python_worker.py")
                process = subprocess.run([sys.executable, "-I", "-S", "-B", str(worker)],
                                         input=json.dumps(dict(program=program, inputs=[x for x,_ in cases],
                                                               max_tokens=self.limits["max_program_length"])),
                                         capture_output=True, text=True, timeout=self.timeout)
                payload = json.loads(process.stdout)
                if process.returncode or "error" in payload:
                    failure = payload.get("error", "worker_error")
                else:
                    results = payload["results"]
            except subprocess.TimeoutExpired:
                failure = "timeout"
            except (OSError, ValueError, KeyError):
                failure = "worker_error"
        if failure is not None:
            results = [dict(status=failure, output=None, steps=0) for _ in cases]
        valid = all(r["status"] in ("ok", "no_output") for r in results)
        executable = all(r["status"] == "ok" for r in results)
        passed = sum(r["status"] == "ok" and r["output"] == target for r,(_,target) in zip(results,cases))
        fraction = passed/len(cases)
        success = passed == len(cases)
        status = next((r["status"] for r in results if r["status"] != "ok"), "ok")
        reward = 1.0 if success else (-1.0 if status == "timeout" else -0.75 if not valid else -0.1-0.4*(1-fraction))
        return Evaluation(valid, executable, passed, len(cases), fraction, 0.0, success, reward,
                          status, sum(r["steps"] for r in results), tuple(results))


class PythonCodeWorld(PopulationCodeWorld):
    def __init__(self, task_name="identity", *, evaluator=None, seed=7, split="train", max_tokens=8, require_output=False):
        if type(require_output) is not bool:
            raise ValueError('require_output must be boolean')
        self.require_output = require_output
        if type(max_tokens) is not int or max_tokens not in PROGRAM_BUDGETS:
            raise ValueError("invalid_program_budget")
        if task_name not in TASKS:
            raise ValueError("unknown Python task")
        if split not in MIXED_SPLITS:
            raise ValueError("unknown task split")
        self.task_name = task_name
        self.active_task = None if task_name in SCHEDULES or task_name in NEW_KINDS else task_name
        self.split = split
        self.task_rng = np.random.default_rng(seed)
        self._pending_kinds = []
        self._block_inputs = None
        stage = TASKS[task_name][0]
        # Keep the existing 29 sensory channels and trained population mapping.
        super().__init__(stage, max_tokens=8, evaluator=evaluator or PythonEvaluator(max_tokens=max_tokens))
        self.max_tokens = max_tokens
        if task_name not in SCHEDULES and task_name not in NEW_KINDS:
            task = curriculum_task(stage)
            if task_name == "constant_zero":
                task = Task(stage, task_name, *((tuple((x,0) for x,_ in pairs)) for pairs in (task.examples, task.tests, task.hidden_tests)))
            self.task = task

    def reset(self):
        completed = getattr(self, "evaluation", None) is not None
        super().reset()
        # Constructor and run_episode both reset: do not silently discard the
        # first scheduled task. Only a completed episode consumes a task.
        if (self.task_name in SCHEDULES or self.task_name in NEW_KINDS) and (self.active_task is None or completed):
            pool, tests, hidden = MIXED_SPLITS[self.split]
            if self.split == 'heldout' and self.task_name != 'mixed':
                tests = (-19, -13, 19, 31, 37)  # No overlap with any training inputs.
            if not self._pending_kinds:
                self._pending_kinds = self.task_rng.permutation(SCHEDULES.get(self.task_name,(self.task_name,))).tolist()
                self._block_inputs = self.task_rng.choice(pool, size=3, replace=False).tolist()
            self.active_task = self._pending_kinds.pop()
            pairs = [tuple((int(x), target_for(self.active_task, int(x))) for x in xs)
                     for xs in (self._block_inputs, tests, hidden)]
            self.task = Task(2, self.task_name+"/"+self.active_task, *pairs)

    @property
    def source(self):
        return render_python(self.program, self.max_tokens)

    def action_mask(self):
        mask=super().action_mask()
        # Optional grammar aid; depends only on generated tokens, never targets.
        # Budget exhaustion remains a failure; no completion is injected.
        if self.require_output and 'OUTPUT' not in self.program:
            mask[self.actions.index('STOP')]=False
        return mask

    def observe(self):
        features = np.zeros(self.observation_size, dtype=float)
        features[0] = 1
        features[1+self.task.stage] = 1
        for i,(x,y) in enumerate(self.task.examples):
            features[5+2*i] = x/(1+abs(x))
            features[6+2*i] = 0 if y is None else y/(1+abs(y))
        position = len(self.program)
        features[11+min(position,7)] = 1 if position<=7 else 1/(position-6)
        if self.program and self.program[-1] in self.actions:
            features[19+self.actions.index(self.program[-1])] = 1
        features[-2:] = self.previous_status, self.previous_reward
        return features
