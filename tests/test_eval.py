from __future__ import annotations

import json
import os
import subprocess
import sys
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

    def test_comparison_gate_resolves_zero_screen_tie_on_fixed_confirm_set(
        self,
    ) -> None:
        tasks = tuple(
            ArcTask(
                f"task-{index}",
                (ArcExample(((index,),), ((index + 1,),)),),
                (ArcExample(((index,),), ((index + 1,),)),),
            )
            for index in range(6)
        )

        class LateImprovementAgent:
            def solve(self, task):
                value = int(task.task_id.removeprefix("task-"))
                output = ((value + 1,),) if value >= 2 else ((99,),)
                return ((output,),)

        decision = run_comparison_gate(
            LateImprovementAgent(),
            IdentityAgent(),
            tasks,
            GateConfig(
                screen_size=2,
                screen_min_accuracy=0.5,
                confirm_size=6,
                confirm_min_lower_bound=0.0,
                z_score=1.0,
            ),
        )

        self.assertEqual(0, decision.candidate.screen.passed_tasks)
        self.assertEqual(0, decision.baseline.screen.passed_tasks)
        self.assertIsNotNone(decision.candidate.confirm)
        self.assertIsNotNone(decision.baseline.confirm)
        assert decision.candidate.confirm is not None
        assert decision.baseline.confirm is not None
        self.assertEqual(4, decision.candidate.confirm.passed_tasks)
        self.assertEqual(0, decision.baseline.confirm.passed_tasks)
        self.assertTrue(decision.passed)
        self.assertEqual("confirm", decision.stage)

    def test_comparison_gate_does_not_confirm_a_screen_loss(self) -> None:
        tasks = load_tasks(FIXTURES)

        class WrongAgent:
            def solve(self, task):
                return (((((9,),)),),) * len(task.test)

        decision = run_comparison_gate(
            WrongAgent(),
            IdentityAgent(),
            tasks,
            GateConfig(1, 0.5, 2, 0.0),
        )

        self.assertFalse(decision.passed)
        self.assertEqual("screen", decision.stage)
        self.assertIsNone(decision.candidate.confirm)


class KaggleSubmissionTests(unittest.TestCase):
    def test_main_is_exec_compatible_and_emits_rule_based_submission(self) -> None:
        repository = Path(__file__).parents[1]
        source = (repository / "main.py").read_text(encoding="utf-8")
        challenges = {
            "rotate": {
                "train": [
                    {
                        "input": [[1, 2], [3, 4]],
                        "output": [[3, 1], [4, 2]],
                    }
                ],
                "test": [{"input": [[5, 6], [7, 8]]}],
            },
            "colour": {
                "train": [
                    {
                        "input": [[1, 0], [0, 1]],
                        "output": [[2, 0], [0, 2]],
                    }
                ],
                "test": [{"input": [[0, 1], [1, 0]]}],
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            challenge_path = root / "challenges.json"
            output_path = root / "nested" / "submission.json"
            challenge_path.write_text(json.dumps(challenges), encoding="utf-8")
            environment = {
                **os.environ,
                "ARC_CHALLENGES_PATH": str(challenge_path),
                "ARC_SUBMISSION_PATH": str(output_path),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            command = (
                "source = __import__('sys').stdin.read(); "
                "scope = {'__name__': '__main__'}; "
                "exec(compile(source, '<kaggle-exec>', 'exec'), scope)"
            )
            result = subprocess.run(
                [sys.executable, "-c", command],
                input=source,
                text=True,
                cwd=root,
                env=environment,
                capture_output=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("__file__", source)
            submission = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(
                submission["rotate"][0]["attempt_1"], [[7, 5], [8, 6]]
            )
            self.assertEqual(
                submission["colour"][0]["attempt_1"], [[0, 2], [2, 0]]
            )
            for attempts in submission.values():
                self.assertEqual(set(attempts[0]), {"attempt_1", "attempt_2"})


if __name__ == "__main__":
    unittest.main()
