import numpy as np

from flycore.flylang import FlyLangVM
from .curriculum import curriculum_task
from .evaluator import ProgramEvaluator


class CodeWorld:
    """Build one program token by token, then evaluate it on all training cases."""

    actions = FlyLangVM.ACTIONS

    def __init__(self, stage=1, *, max_tokens=12, evaluator=None):
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        self.task = curriculum_task(stage)
        self.max_tokens = max_tokens
        self.evaluator = evaluator or ProgramEvaluator(max_program_length=max_tokens)
        # Bias, task kind, three example pairs, token position and previous token.
        self.observation_size = 1 + 4 + 6 + max_tokens + len(self.actions)
        self.reset()

    def reset(self):
        self.program = []
        self.evaluation = None

    def observe(self):
        features = np.zeros(self.observation_size, dtype=float)
        features[0] = 1.0
        features[1 + self.task.stage] = 1.0
        for i, (x, y) in enumerate(self.task.examples):
            features[5 + 2 * i] = x / (1 + abs(x))
            features[6 + 2 * i] = 0.0 if y is None else y / (1 + abs(y))
        features[11 + min(len(self.program), self.max_tokens - 1)] = 1.0
        if self.program and self.program[-1] in self.actions:
            features[11 + self.max_tokens + self.actions.index(self.program[-1])] = 1.0
        return features

    def action_mask(self):
        """Optional syntax-only aid: suppress stack underflow/overflow.

        It uses neither task targets nor test results. STOP remains legal without
        an output, and token-budget exhaustion is still a possible failure.
        """
        if self.done():
            raise RuntimeError("episode has ended")
        depth = 0
        for token in self.program:
            if token in ("INPUT", "CONST_0", "CONST_1"):
                depth += 1
            elif token in ("ADD", "SUB", "MUL", "OUTPUT"):
                depth -= 1
        return np.array([
            depth < self.evaluator.limits["max_stack"] if token in ("INPUT", "CONST_0", "CONST_1")
            else depth >= 2 if token in ("ADD", "SUB", "MUL")
            else depth >= 1 if token == "OUTPUT" else True
            for token in self.actions
        ], dtype=bool)

    def step(self, action):
        if self.done():
            raise RuntimeError("episode has ended; reset before stepping")
        self.program.append(action)
        unknown = not isinstance(action, str) or action not in self.actions
        stopped = action == "STOP"
        exhausted = len(self.program) >= self.max_tokens
        if unknown or stopped or exhausted:
            self.evaluation = self.evaluator.evaluate(
                self.program, self.task,
                generation_limited=exhausted and not stopped and not unknown,
            )

    def reward(self):
        return 0.0 if self.evaluation is None else self.evaluation.reward

    def done(self):
        return self.evaluation is not None
