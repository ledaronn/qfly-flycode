from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    stage: int
    name: str
    examples: tuple[tuple[int, int | None], ...]
    tests: tuple[tuple[int, int | None], ...]
    hidden_tests: tuple[tuple[int, int | None], ...]


def curriculum_task(stage: int) -> Task:
    """Fixed, reproducible curriculum; hidden cases never enter observations/rewards."""
    if type(stage) is not int or stage not in range(4):
        raise ValueError("supported curriculum stages are 0 through 3")
    names = ("valid_program", "constant_one", "identity", "increment")

    def cases(inputs):
        return tuple((x, None if stage == 0 else 1 if stage == 1 else x if stage == 2 else x + 1)
                     for x in inputs)

    return Task(stage, names[stage], cases((-2, 0, 3)),
                cases((-4, 0, 1, 7, 21)), cases((-11, -1, 2, 9, 42)))
