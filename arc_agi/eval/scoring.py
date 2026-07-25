"""Official-style ARC exact-match scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from arc_agi.models import ArcTask, Grid


@dataclass(frozen=True)
class TaskScore:
    task_id: str
    passed: bool
    solved_tests: int
    total_tests: int


def exact_match(prediction: Grid, expected: Grid) -> bool:
    """Return true only when shape and every cell match."""

    return prediction == expected


def score_task(task: ArcTask, attempts: Sequence[Sequence[Grid]]) -> TaskScore:
    """Score a task; each test is solved if any supplied attempt exactly matches."""

    if len(attempts) != len(task.test):
        raise ValueError("attempt groups must match the number of test examples")
    solved = 0
    for example, test_attempts in zip(task.test, attempts, strict=True):
        if example.output is None:
            raise ValueError(f"task {task.task_id} has no test output and cannot be scored")
        if any(exact_match(prediction, example.output) for prediction in test_attempts):
            solved += 1
    total = len(task.test)
    return TaskScore(task.task_id, solved == total, solved, total)
