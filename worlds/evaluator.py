from dataclasses import dataclass
import math

from flycore.flylang import FlyLangVM
from .curriculum import Task


@dataclass(frozen=True)
class RewardConfig:
    valid_program: float = 0.05
    executable: float = 0.10
    per_test_fraction: float = 0.85
    output_proximity: float = 0.0
    full_success: float = 0.0
    timeout_penalty: float = -0.05
    invalid_penalty: float = 0.0
    stage0_valid: float = 0.1

    def __post_init__(self):
        if not all(math.isfinite(value) for value in vars(self).values()):
            raise ValueError("reward values must be finite")
        if min(self.valid_program, self.executable, self.per_test_fraction,
               self.output_proximity, self.full_success, self.stage0_valid) < 0:
            raise ValueError("positive reward components must be nonnegative")
        if self.timeout_penalty > 0 or self.invalid_penalty > 0:
            raise ValueError("penalties must be nonpositive")


@dataclass(frozen=True)
class Evaluation:
    valid: bool
    executable: bool
    tests_passed: int
    tests_total: int
    pass_fraction: float
    output_proximity: float
    success: bool
    reward: float
    status: str
    vm_steps: int
    results: tuple[dict, ...]


class ProgramEvaluator:
    def __init__(self, *, reward=None, max_steps=64, max_stack=32,
                 max_program_length=12, max_integer_bits=256):
        self.reward_config = reward or RewardConfig()
        self.limits = dict(max_steps=max_steps, max_stack=max_stack,
                           max_program_length=max_program_length, max_integer_bits=max_integer_bits)
        self.vm = FlyLangVM()
        # Validate sandbox limits before beginning a training run.
        self.vm.run([], **self.limits)

    def evaluate(self, program, task: Task, *, generation_limited=False, hidden=False):
        cases = task.hidden_tests if hidden else task.tests
        if not cases:
            raise ValueError("evaluation requires at least one test case")
        results = tuple(self.vm.run(program, input_value=x, **self.limits) for x, _ in cases)
        valid = all(r["syntax_valid"] and r["halted"] for r in results)
        executable = all(r["valid"] for r in results)
        passed = sum(
            r["halted"] and r["status"] in ("ok", "no_output") if task.stage == 0
            else r["valid"] and r["output"] == expected
            for r, (_, expected) in zip(results, cases)
        )
        status = next((r["status"] for r in results if r["status"] != "ok"), "ok")
        if any(r["status"] == "timeout" for r in results):
            status = "timeout"
        cfg = self.reward_config
        if generation_limited:
            valid, executable, passed, status = False, False, 0, "generation_limit"
        fraction = passed / len(cases)
        proximity = (sum(1 / (1 + abs(r["output"] - expected)) if r["valid"] else 0.0
                         for r, (_, expected) in zip(results, cases)) / len(cases)
                     if task.stage != 0 and not generation_limited else 0.0)
        if status in ("timeout", "generation_limit", "program_limit"):
            reward = cfg.timeout_penalty
        elif task.stage == 0 and valid:
            reward = cfg.stage0_valid
        else:
            reward = (cfg.valid_program * valid + cfg.executable * executable
                      + cfg.per_test_fraction * fraction + cfg.output_proximity * proximity
                      + cfg.full_success * (passed == len(cases)))
            if not valid:
                reward += cfg.invalid_penalty
        return Evaluation(valid, executable, passed, len(cases), fraction, proximity,
                          passed == len(cases), float(reward), status,
                          sum(r["steps"] for r in results), results)
