from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from arc_agi.data import TaskFormatError, load_task, load_tasks
from agents import RuleBasedAgent
from arc_agi.eval import (
    GateConfig,
    IdentityAgent,
    evaluate_agent,
    run_comparison_gate,
    run_screen_confirm,
    score_task,
)
from arc_agi.models import ArcExample, ArcTask

FIXTURES = Path(__file__).parent / "fixtures"


class LoaderTests(unittest.TestCase):
    def test_loads_task_and_directory_in_order(self) -> None:
        tasks = load_tasks(FIXTURES)
        self.assertEqual(["identity-1", "identity-2"], [task.task_id for task in tasks])
        self.assertEqual(((1, 0), (0, 1)), tasks[0].train[0].input)

    def test_rejects_non_rectangular_grid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(
                json.dumps(
                    {
                        "train": [{"input": [[1], [1, 2]], "output": [[1]]}],
                        "test": [{"input": [[1]]}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(TaskFormatError, "rectangular"):
                load_task(path)


class ScoringTests(unittest.TestCase):
    def test_any_attempt_can_solve_test(self) -> None:
        task = load_task(FIXTURES / "identity-1.json")
        expected = task.test[0].output
        self.assertIsNotNone(expected)
        assert expected is not None
        score = score_task(task, [(((9,),), expected)])
        self.assertTrue(score.passed)

    def test_wrong_shape_is_not_exact_match(self) -> None:
        task = load_task(FIXTURES / "identity-1.json")
        score = score_task(task, [(((2, 2),),)])
        self.assertFalse(score.passed)


class HarnessTests(unittest.TestCase):
    def test_identity_agent_runs_end_to_end_without_faults(self) -> None:
        result = evaluate_agent(IdentityAgent(), load_tasks(FIXTURES))
        self.assertEqual(2, result.passed_tasks)
        self.assertEqual(1.0, result.accuracy)

    def test_screen_confirm_passes_using_wilson_lower_bound(self) -> None:
        decision = run_screen_confirm(
            IdentityAgent(),
            load_tasks(FIXTURES),
            GateConfig(
                screen_size=1,
                screen_min_accuracy=1.0,
                confirm_size=2,
                confirm_min_lower_bound=0.3,
                z_score=1.0,
            ),
        )
        self.assertTrue(decision.passed)
        self.assertEqual("confirm", decision.stage)
        self.assertIsNotNone(decision.confirm_lower_bound)

    def test_screen_failure_skips_confirm(self) -> None:
        class WrongAgent:
            def solve(self, task):
                return tuple(((((9,),)),) for _ in task.test)

        decision = run_screen_confirm(
            WrongAgent(),
            load_tasks(FIXTURES),
            GateConfig(1, 1.0, 2, 0.0),
        )
        self.assertFalse(decision.passed)
        self.assertEqual("screen", decision.stage)
        self.assertIsNone(decision.confirm)


class RuleBasedAgentTests(unittest.TestCase):
    def test_selects_rotation_and_returns_two_attempts(self) -> None:
        task = ArcTask(
            "rotate",
            (ArcExample(((1, 2), (3, 4)), ((3, 1), (4, 2))),),
            (ArcExample(((5, 6), (7, 8)), ((7, 5), (8, 6))),),
        )
        attempts = RuleBasedAgent().solve(task)
        self.assertEqual(2, len(attempts[0]))
        self.assertIn(task.test[0].output, attempts[0])

    def test_learns_colour_mapping(self) -> None:
        task = ArcTask(
            "colour",
            (ArcExample(((1, 0), (0, 1)), ((2, 0), (0, 2))),),
            (ArcExample(((0, 1), (1, 0)), ((0, 2), (2, 0))),),
        )
        self.assertTrue(score_task(task, RuleBasedAgent().solve(task)).passed)

    def test_comparison_gate_promotes_significant_rotation_improvement(self) -> None:
        tasks = tuple(
            ArcTask(
                f"rotate-{index}",
                (ArcExample(((1, 2), (3, 4)), ((3, 1), (4, 2))),),
                (
                    ArcExample(
                        ((index + 1, 0), (2, 3)),
                        ((2, index + 1), (3, 0)),
                    ),
                ),
            )
            for index in range(16)
        )
        decision = run_comparison_gate(
            RuleBasedAgent(),
            IdentityAgent(),
            tasks,
            GateConfig(6, 0.0, 16, 0.0),
        )
        self.assertTrue(decision.passed)
        self.assertEqual("confirm", decision.stage)


if __name__ == "__main__":
    unittest.main()
