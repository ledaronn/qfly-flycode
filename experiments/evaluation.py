"""Evaluate an isolated copy; evaluation cannot change training RNG or weights."""

import copy

import numpy as np

from flycore.training import run_episode


def evaluate_policy(agent, world, episodes, *, seed, duration_ms=20.0, mask_actions=False):
    if type(episodes) is not int or episodes <= 0:
        raise ValueError("evaluation episodes must be positive")
    candidate, environment = copy.deepcopy(agent), copy.deepcopy(world)
    candidate.rng = np.random.default_rng(seed)
    successes, valid, hidden_passed, hidden_total, reward = 0, 0, 0, 0, 0.0
    for _ in range(episodes):
        run_episode(candidate, environment, duration_ms=duration_ms, mask_actions=mask_actions,
                    learn=False, max_actions=environment.max_tokens)
        result = environment.evaluation
        hidden = environment.evaluator.evaluate(environment.program, environment.task, hidden=True)
        successes += result.success
        valid += result.valid
        hidden_passed += hidden.tests_passed
        hidden_total += hidden.tests_total
        reward += result.reward
    summary = dict(episodes=episodes, success_rate=successes / episodes,
                   validity_rate=valid / episodes, mean_reward=reward / episodes,
                   hidden_test_accuracy=hidden_passed / hidden_total)
    if candidate.decoder_mode != "uniform":
        result = run_episode(candidate, environment, duration_ms=duration_ms, mask_actions=mask_actions,
                             learn=False, deterministic=True, max_actions=environment.max_tokens)
        hidden = environment.evaluator.evaluate(environment.program, environment.task, hidden=True)
        summary.update(greedy_program=list(result.actions), greedy_success=environment.evaluation.success,
                       greedy_hidden_accuracy=hidden.pass_fraction)
    return summary
