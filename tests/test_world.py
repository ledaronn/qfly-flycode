from dataclasses import replace

import numpy as np
import pytest

from flycore.flylang import FlyLangVM
from worlds import CodeWorld
from worlds.curriculum import curriculum_task
from worlds.evaluator import ProgramEvaluator, RewardConfig


@pytest.mark.parametrize("stage,program", [
    (0, ["STOP"]),
    (1, ["CONST_1", "OUTPUT", "STOP"]),
    (2, ["INPUT", "OUTPUT", "STOP"]),
    (3, ["INPUT", "CONST_1", "ADD", "OUTPUT", "STOP"]),
])
def test_curriculum_solution_on_training_and_hidden_cases(stage, program):
    evaluator = ProgramEvaluator()
    for hidden in (False, True):
        result = evaluator.evaluate(program, curriculum_task(stage), hidden=hidden)
        assert result.valid and result.success
        assert result.pass_fraction == 1
        assert result.reward == pytest.approx(0.1 if stage == 0 else 1.0)


def test_per_test_reward_and_missing_output_are_distinct():
    evaluator = ProgramEvaluator()
    partial = evaluator.evaluate(["CONST_1", "OUTPUT", "STOP"], curriculum_task(2))
    assert partial.tests_passed == 1
    assert partial.reward == pytest.approx(0.05 + 0.1 + 0.85 / 5)
    no_output = evaluator.evaluate(["STOP"], curriculum_task(2))
    assert no_output.valid and not no_output.executable and not no_output.success
    assert no_output.reward == 0.05
    invalid = evaluator.evaluate(["ADD", "STOP"], curriculum_task(2))
    assert not invalid.valid
    assert invalid.reward == 0.0


@pytest.mark.parametrize("program,limits,status", [
    (["STOP", "UNKNOWN"], {}, "invalid_instruction"),
    ([["INPUT"]], {}, "invalid_instruction"),
    (["ADD", "STOP"], {}, "stack_underflow"),
    (["OUTPUT", "STOP"], {}, "stack_underflow"),
    (["INPUT", "INPUT", "STOP"], {"max_stack": 1}, "stack_overflow"),
    (["INPUT", "OUTPUT", "STOP"], {"max_steps": 2}, "timeout"),
    (["INPUT", "OUTPUT", "STOP"], {"max_program_length": 2}, "program_limit"),
    (["INPUT", "INPUT", "MUL", "STOP"], {"max_integer_bits": 4}, "integer_limit"),
    (["INPUT", "OUTPUT"], {}, "missing_stop"),
])
def test_vm_rejects_invalid_and_resource_exhausting_programs(program, limits, status):
    result = FlyLangVM().run(program, input_value=7, **limits)
    assert not result["valid"]
    assert result["status"] == status


def test_stop_at_exact_step_limit_is_successful():
    assert FlyLangVM().run(["INPUT", "OUTPUT", "STOP"], max_steps=3)["valid"]


def test_world_terminal_reward_limits_and_reset():
    world = CodeWorld(stage=2, max_tokens=3)
    for token in ("INPUT", "OUTPUT"):
        world.step(token)
        assert not world.done()
        assert world.reward() == 0
    world.step("STOP")
    assert world.done() and world.evaluation.success
    with pytest.raises(RuntimeError):
        world.step("STOP")
    world.reset()
    for token in ("INPUT", "OUTPUT", "INPUT"):
        world.step(token)
    assert world.evaluation.status == "generation_limit"
    assert world.reward() == -0.05
    world.reset()
    world.step("UNKNOWN")
    assert world.evaluation.status == "invalid_instruction"


def test_hidden_tests_do_not_enter_observation_or_training_reward():
    world = CodeWorld(stage=2)
    original = world.observe()
    world.task = replace(world.task, hidden_tests=((1000, -1000),))
    np.testing.assert_array_equal(world.observe(), original)
    for token in ("INPUT", "OUTPUT", "STOP"):
        world.step(token)
    assert world.reward() == 1
    assert world.evaluator.evaluate(world.program, world.task, hidden=True).pass_fraction == 0


def test_timeout_and_invalid_penalties_are_independent():
    evaluator = ProgramEvaluator(reward=RewardConfig(invalid_penalty=-0.02), max_steps=1)
    assert evaluator.evaluate(["BAD"], curriculum_task(2)).reward == -0.02
    assert evaluator.evaluate(["INPUT", "STOP"], curriculum_task(2)).reward == -0.05


def test_proximity_shaping_prefers_near_misses_over_constant_partial_credit():
    evaluator = ProgramEvaluator(reward=RewardConfig(per_test_fraction=0.15, output_proximity=0.7))
    task = curriculum_task(3)
    constant = evaluator.evaluate(["CONST_1", "OUTPUT", "STOP"], task)
    identity = evaluator.evaluate(["INPUT", "OUTPUT", "STOP"], task)
    increment = evaluator.evaluate(["INPUT", "CONST_1", "ADD", "OUTPUT", "STOP"], task)
    assert constant.tests_passed == 1 and identity.tests_passed == 0
    assert constant.reward < identity.reward < increment.reward
    assert identity.output_proximity == 0.5
    assert increment.output_proximity == 1 and increment.reward == pytest.approx(1)
    assert not identity.success and increment.success


@pytest.mark.parametrize("program", [["STOP"], ["INPUT", "OUTPUT"], ["ADD", "STOP"], ["BAD"]])
def test_invalid_or_outputless_programs_receive_no_proximity_credit(program):
    result = ProgramEvaluator(reward=RewardConfig(output_proximity=0.7)).evaluate(program, curriculum_task(3))
    assert result.output_proximity == 0


def test_proximity_uses_only_selected_split_and_respects_generation_limit():
    task = curriculum_task(3)
    evaluator = ProgramEvaluator(reward=RewardConfig(per_test_fraction=0.15, output_proximity=0.7))
    program = ["INPUT", "OUTPUT", "STOP"]
    modified = replace(task, hidden_tests=((1000, -1000),))
    assert evaluator.evaluate(program, task) == evaluator.evaluate(program, modified)
    assert evaluator.evaluate(program, modified, hidden=True).output_proximity < 0.001
    limited = evaluator.evaluate(program, task, generation_limited=True)
    assert limited.output_proximity == 0 and limited.reward == -0.05
    assert evaluator.evaluate(["STOP"], curriculum_task(0)).output_proximity == 0


def test_full_success_bonus_requires_every_test_and_preserves_stage_zero():
    evaluator = ProgramEvaluator(reward=RewardConfig(
        per_test_fraction=0, output_proximity=0.15, full_success=0.7))
    task = curriculum_task(3)
    constant = evaluator.evaluate(["CONST_1", "OUTPUT", "STOP"], task)
    identity = evaluator.evaluate(["INPUT", "OUTPUT", "STOP"], task)
    correct = evaluator.evaluate(["INPUT", "CONST_1", "ADD", "OUTPUT", "STOP"], task)
    assert constant.reward == pytest.approx(0.15 + 0.15 * constant.output_proximity)
    assert identity.reward == pytest.approx(0.225)
    assert correct.reward == pytest.approx(1.0)
    assert evaluator.evaluate(["STOP"], curriculum_task(0)).reward == 0.1


def test_proximity_handles_large_integer_target_without_float_overflow():
    task = replace(curriculum_task(3), tests=((0, 10 ** 1000),))
    result = ProgramEvaluator(reward=RewardConfig(output_proximity=0.7)).evaluate(
        ["CONST_0", "OUTPUT", "STOP"], task)
    assert result.output_proximity == 0


@pytest.mark.parametrize("settings", [
    {"output_proximity": -0.1}, {"full_success": -0.1}, {"full_success": float("nan")},
])
def test_invalid_additional_reward_weights_are_rejected(settings):
    with pytest.raises(ValueError):
        RewardConfig(**settings)
