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


@dataclass(frozen=True)
class ComparisonGateDecision:
    """Candidate-versus-identity screen/confirm promotion result."""

    passed: bool
    stage: str
    candidate: GateDecision
    baseline: GateDecision
    reason: str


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
    return max(0.0, (centre - margin) / denominator)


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


def run_comparison_gate(
    candidate_agent: Agent,
    baseline_agent: Agent,
    tasks: Sequence[ArcTask],
    config: GateConfig,
) -> ComparisonGateDecision:
    """Promote after a screen win, or a screen tie resolved on the fixed confirm set.

    The screen and confirm cohorts are deterministic prefixes fixed by ``GateConfig``.
    A screen loss is terminal. A tie is not: both agents are evaluated on the full
    confirm cohort so improvements outside the screen remain observable.
    """

    candidate = run_screen_confirm(candidate_agent, tasks, config)
    baseline = run_screen_confirm(baseline_agent, tasks, config)
    if candidate.screen.accuracy < baseline.screen.accuracy:
        return ComparisonGateDecision(
            False,
            "screen",
            candidate,
            baseline,
            "candidate scored below identity during screen",
        )
    if candidate.screen.accuracy == baseline.screen.accuracy:
        candidate = _confirm_after_screen(
            candidate_agent, tasks, config, candidate.screen
        )
        baseline = _confirm_after_screen(
            baseline_agent, tasks, config, baseline.screen
        )
    if candidate.confirm is None or candidate.confirm_lower_bound is None:
        return ComparisonGateDecision(
            False, "confirm", candidate, baseline, "candidate did not reach confirm"
        )
    baseline_accuracy = (
        baseline.confirm.accuracy if baseline.confirm is not None else baseline.screen.accuracy
    )
    passed = candidate.passed and candidate.confirm_lower_bound > baseline_accuracy
    reason = (
        "candidate confirm Wilson lower bound exceeds identity accuracy"
        if passed
        else "candidate confirm Wilson lower bound does not exceed identity accuracy"
    )
    return ComparisonGateDecision(passed, "confirm", candidate, baseline, reason)


def _confirm_after_screen(
    agent: Agent,
    tasks: Sequence[ArcTask],
    config: GateConfig,
    screen: EvaluationResult,
) -> GateDecision:
    """Evaluate the preconfigured confirm prefix without reapplying screen cutoff."""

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
