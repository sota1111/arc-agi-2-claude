"""Two-stage screen/confirm candidate gate with Wilson confidence bounds."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Sequence

from arc_agi.eval.harness import Agent, EvaluationResult, evaluate_agent
from arc_agi.models import ArcTask


@dataclass(frozen=True)
class GateConfig:
    screen_size: int
    screen_min_accuracy: float
    confirm_size: int
    confirm_min_lower_bound: float
    z_score: float = 1.96

    def __post_init__(self) -> None:
        if self.screen_size <= 0 or self.confirm_size < self.screen_size:
            raise ValueError("confirm_size must be at least the positive screen_size")
        if not 0 <= self.screen_min_accuracy <= 1:
            raise ValueError("screen_min_accuracy must be between 0 and 1")
        if not 0 <= self.confirm_min_lower_bound <= 1:
            raise ValueError("confirm_min_lower_bound must be between 0 and 1")
        if self.z_score <= 0:
            raise ValueError("z_score must be positive")


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    stage: str
    screen: EvaluationResult
    confirm: EvaluationResult | None
    confirm_lower_bound: float | None


def wilson_lower_bound(successes: int, total: int, z_score: float = 1.96) -> float:
    """Calculate the lower endpoint of a Wilson score interval."""

    if total <= 0:
        return 0.0
    proportion = successes / total
    z_squared = z_score * z_score
    denominator = 1 + z_squared / total
    centre = proportion + z_squared / (2 * total)
    margin = z_score * sqrt(
        proportion * (1 - proportion) / total + z_squared / (4 * total * total)
    )
    return (centre - margin) / denominator


def run_screen_confirm(
    agent: Agent, tasks: Sequence[ArcTask], config: GateConfig
) -> GateDecision:
    """Screen on a prefix, then confirm on a larger prefix and its CI lower bound."""

    if len(tasks) < config.confirm_size:
        raise ValueError("not enough tasks for configured confirm_size")
    screen = evaluate_agent(agent, tasks[: config.screen_size])
    if screen.accuracy < config.screen_min_accuracy:
        return GateDecision(False, "screen", screen, None, None)
    confirm = evaluate_agent(agent, tasks[: config.confirm_size])
    lower_bound = wilson_lower_bound(
        confirm.passed_tasks, confirm.total_tasks, config.z_score
    )
    return GateDecision(
        lower_bound >= config.confirm_min_lower_bound,
        "confirm",
        screen,
        confirm,
        lower_bound,
    )
