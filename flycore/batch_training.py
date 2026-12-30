"""Experimental on-policy batches for a frozen graph and unconstrained readout.

Weights and the advantage baseline stay fixed during collection. Gradients are
averaged per program, then clipped once. Warmup and the baseline EMA retain
episode units; readout.updates counts credited episodes, not optimizer steps.
Each train call flushes its final partial batch. Checkpoints between calls have
no pending gradients; identical continuation requires identical batch boundaries.
"""

from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .training import run_episode


def train_batched(agent, world, episodes, *, batch_size, duration_ms, telemetry_path,
                  max_actions, mask_actions):
    readout = agent.readout
    if readout is None or readout.max_policy_kl is not None or agent.rule.learning_rate != 0:
        raise ValueError("batch training requires a frozen graph and an unconstrained policy readout")
    path = Path(telemetry_path) if telemetry_path is not None else None
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with path.open("a", encoding="utf-8") if path else nullcontext() as handle:
        for start in range(0, episodes, batch_size):
            size = min(batch_size, episodes - start)
            gradient_sum = np.zeros_like(readout.weights)
            baseline = readout.baseline
            pending = []
            returns = []
            for offset in range(size):
                result = run_episode(agent, world, duration_ms=duration_ms, learn=False,
                                     max_actions=max_actions, mask_actions=mask_actions)
                advantage = result.reward - baseline
                returns.append(result.reward)
                entropy_bonus = (readout.warmup_entropy_bonus
                                 if readout.updates + offset < readout.warmup_updates
                                 else readout.entropy_bonus)
                gradient_sum += advantage * readout.eligibility + entropy_bonus * readout.entropy_gradient
                record = asdict(result)
                record.update(advantage=advantage, policy_loss=-advantage * readout.log_probability,
                              policy_entropy=readout.entropy_sum / readout.decisions,
                              entropy_bonus=entropy_bonus, batch_size=size,
                              optimizer_step_applied=False, weight_step_norm=0.0,
                              policy_constraint_active=False)
                if getattr(world, "evaluation", None) is not None:
                    evaluation = asdict(world.evaluation)
                    evaluation.pop("results")
                    record.update(evaluation)
                    record["task"] = world.task.name
                pending.append(record)
            gradient = gradient_sum / size
            norm = float(np.linalg.norm(gradient))
            gradient *= min(1.0, readout.max_gradient_norm / max(norm, 1e-12))
            step = readout.learning_rate * gradient
            readout.weights += step
            # Same episode-wise EMA clock, without changing rollout advantages.
            for reward in returns:
                readout.baseline += readout.baseline_rate * (reward - readout.baseline)
            readout.updates += size
            readout.reset()
            metrics = dict(batch_size=size, batch_gradient_norm=norm, optimizer_step_applied=True,
                           weight_step_norm=float(np.linalg.norm(step)), policy_constraint_active=False)
            pending[-1].update(metrics)
            agent.last_learning_metrics = metrics
            records.extend(pending)
            if handle is not None:
                for record in pending:
                    handle.write(json.dumps(record, allow_nan=False) + "\n")
                handle.flush()
    return records
