"""Scoring, agent evaluation, and screen/confirm gates."""

from .gate import (
    ComparisonGateDecision,
    GateConfig,
    GateDecision,
    run_comparison_gate,
    run_screen_confirm,
)
from .harness import Agent, EvaluationResult, IdentityAgent, evaluate_agent
from .scoring import TaskScore, exact_match, score_task

__all__ = [
    "Agent",
    "ComparisonGateDecision",
    "EvaluationResult",
    "GateConfig",
    "GateDecision",
    "IdentityAgent",
    "TaskScore",
    "evaluate_agent",
    "exact_match",
    "run_comparison_gate",
    "run_screen_confirm",
    "score_task",
]
