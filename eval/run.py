"""CLI for the rule baseline and identity comparison gate."""

from __future__ import annotations

import argparse
import json

from agents import RuleBasedAgent, SynthesisBasedAgent
from arc_agi.data import load_tasks
from arc_agi.eval import GateConfig, IdentityAgent, run_comparison_gate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks")
    parser.add_argument(
        "--agent", choices=("rule-based", "synthesis"), default="rule-based"
    )
    parser.add_argument("--screen-size", type=int, default=20)
    parser.add_argument("--confirm-size", type=int)
    parser.add_argument("--screen-min-accuracy", type=float, default=0.0)
    parser.add_argument("--confirm-min-lower-bound", type=float, default=0.0)
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    confirm_size = args.confirm_size or len(tasks)
    decision = run_comparison_gate(
        SynthesisBasedAgent() if args.agent == "synthesis" else RuleBasedAgent(),
        IdentityAgent(),
        tasks,
        GateConfig(
            screen_size=args.screen_size,
            screen_min_accuracy=args.screen_min_accuracy,
            confirm_size=confirm_size,
            confirm_min_lower_bound=args.confirm_min_lower_bound,
        ),
    )
    candidate_confirm = decision.candidate.confirm
    baseline_confirm = decision.baseline.confirm
    print(
        json.dumps(
            {
                "passed": decision.passed,
                "stage": decision.stage,
                "reason": decision.reason,
                "screen": {
                    "candidate_passed": decision.candidate.screen.passed_tasks,
                    "identity_passed": decision.baseline.screen.passed_tasks,
                    "tasks": decision.candidate.screen.total_tasks,
                },
                "confirm": None
                if candidate_confirm is None
                else {
                    "candidate_passed": candidate_confirm.passed_tasks,
                    "identity_passed": (
                        baseline_confirm.passed_tasks
                        if baseline_confirm is not None
                        else decision.baseline.screen.passed_tasks
                    ),
                    "tasks": candidate_confirm.total_tasks,
                    "candidate_wilson_lower_bound": decision.candidate.confirm_lower_bound,
                },
            },
            indent=2,
        )
    )
    return 0 if decision.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
