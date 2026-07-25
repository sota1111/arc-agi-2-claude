"""Replaceable agent interface and multi-task evaluation harness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from arc_agi.eval.scoring import TaskScore, score_task
from arc_agi.models import ArcTask, Grid


class Agent(Protocol):
    """An agent returns one or more candidate grids for each test example."""

    def solve(self, task: ArcTask) -> Sequence[Sequence[Grid]]:
        """Return candidate attempts grouped by test example."""
        ...


class IdentityAgent:
    """Dummy agent that echoes each test input as its sole attempt."""

    def solve(self, task: ArcTask) -> Sequence[Sequence[Grid]]:
        return tuple((example.input,) for example in task.test)


@dataclass(frozen=True)
class EvaluationResult:
    scores: tuple[TaskScore, ...]

    @property
    def passed_tasks(self) -> int:
        return sum(score.passed for score in self.scores)

    @property
    def total_tasks(self) -> int:
        return len(self.scores)

    @property
    def accuracy(self) -> float:
        return self.passed_tasks / self.total_tasks if self.total_tasks else 0.0


def evaluate_agent(agent: Agent, tasks: Sequence[ArcTask]) -> EvaluationResult:
    """Evaluate an agent over tasks using task-level pass/fail."""

    return EvaluationResult(tuple(score_task(task, agent.solve(task)) for task in tasks))
