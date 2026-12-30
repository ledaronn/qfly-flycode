from dataclasses import asdict, dataclass
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Protocol, Sequence


class World(Protocol):
    actions: Sequence[str]
    observation_size: int

    def reset(self): ...
    def observe(self): ...
    def step(self, action): ...
    def reward(self) -> float: ...
    def done(self) -> bool: ...


@dataclass(frozen=True)
class EpisodeResult:
    episode: int
    actions: tuple[str, ...]
    reward: float
    steps: int
    simulation_steps: int
    spikes: int


def run_episode(agent, world: World, *, duration_ms=20.0, learn=True, max_actions=64,
                mask_actions=False, deterministic=False):
    """The sole observation -> simulation -> action -> reward training loop."""
    if type(max_actions) is not int or max_actions <= 0:
        raise ValueError("max_actions must be a positive integer")
    if learn and deterministic:
        raise ValueError("deterministic decoding is evaluation-only")
    if tuple(agent.actions) != tuple(world.actions) or agent.observation_size != world.observation_size:
        raise ValueError("agent and world observation/action spaces must match")
    world.reset()
    agent.reset()
    actions, reward = [], 0.0
    while not world.done():
        if len(actions) >= max_actions:
            raise RuntimeError("world did not terminate within max_actions")
        agent.inject_observation(world.observe())
        agent.simulate(duration_ms)
        mask = world.action_mask() if mask_actions else None
        action = agent.decode_action(mask, deterministic=deterministic)
        world.step(action)
        value = world.reward()
        if learn:
            agent.apply_reward(value)
        reward += value
        actions.append(action)
    if learn:
        agent.finish_episode(reward)
    agent.episodes_completed += 1
    return EpisodeResult(agent.episodes_completed, tuple(actions), reward, len(actions),
                         agent.simulation_steps, agent.spikes)


def train(agent, world, episodes, *, duration_ms=20.0, learn=True, telemetry_path=None,
          max_actions=64, mask_actions=False, batch_size=1):
    if type(episodes) is not int or episodes <= 0:
        raise ValueError("episodes must be a positive integer")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if batch_size > 1 and learn and agent.learning_enabled:
        from .batch_training import train_batched
        return train_batched(agent, world, episodes, batch_size=batch_size,
                             duration_ms=duration_ms, telemetry_path=telemetry_path,
                             max_actions=max_actions, mask_actions=mask_actions)
    records = []
    path = Path(telemetry_path) if telemetry_path is not None else None
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") if path else nullcontext() as handle:
        for _ in range(episodes):
            result = run_episode(agent, world, duration_ms=duration_ms, learn=learn,
                                 max_actions=max_actions, mask_actions=mask_actions)
            record = asdict(result)
            record.update(agent.last_learning_metrics)
            # Optional task telemetry keeps the loop usable by other world adapters.
            if getattr(world, "evaluation", None) is not None:
                evaluation = asdict(world.evaluation)
                evaluation.pop("results")
                record.update(evaluation)
                record["task"] = world.task.name
            records.append(record)
            if handle is not None:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
                handle.flush()
    return records
