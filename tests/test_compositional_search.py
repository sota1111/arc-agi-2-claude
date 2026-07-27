from __future__ import annotations

import unittest

from agents import RuleBasedAgent
from arc_agi.eval import score_task
from arc_agi.models import ArcExample, ArcTask
from arc_agi.panels import infer_panels, split_panels


class CompositionalSearchTests(unittest.TestCase):
    def test_depth_two_crop_then_rotate_golden(self) -> None:
        task = ArcTask(
            "crop-rotate",
            (
                ArcExample(
                    ((0, 1, 2, 0), (0, 3, 4, 0), (0, 0, 0, 0)),
                    ((3, 1), (4, 2)),
                ),
            ),
            (
                ArcExample(
                    ((0, 5, 6, 0), (0, 7, 8, 0), (0, 0, 0, 0)),
                    ((7, 5), (8, 6)),
                ),
            ),
        )
        attempts = RuleBasedAgent().solve(task)
        self.assertTrue(score_task(task, attempts).passed)
        self.assertEqual(2, len(attempts[0]))

    def test_splits_three_equal_vertical_panels(self) -> None:
        grid = (
            (1, 0, 9, 1, 0, 9, 2, 0),
            (0, 1, 9, 0, 1, 9, 0, 2),
        )
        self.assertEqual(3, len(split_panels(grid)))

    def test_selects_unique_panel(self) -> None:
        grid = (
            (1, 0, 9, 1, 0, 9, 2, 0),
            (0, 1, 9, 0, 1, 9, 0, 2),
        )
        self.assertEqual(((2, 0), (0, 2)), infer_panels(grid, "unique"))

    def test_cellwise_xor_across_three_panels(self) -> None:
        grid = (
            (1, 0, 9, 0, 0, 9, 0, 2),
            (0, 0, 9, 3, 0, 9, 0, 0),
        )
        self.assertEqual(((1, 2), (3, 0)), infer_panels(grid, "xor"))

    def test_agent_learns_majority_panel_family(self) -> None:
        task = ArcTask(
            "majority-panel",
            (
                ArcExample(
                    (
                        (1, 0, 9, 2, 0, 9, 1, 0),
                        (0, 1, 9, 0, 2, 9, 0, 1),
                    ),
                    ((1, 0), (0, 1)),
                ),
            ),
            (
                ArcExample(
                    (
                        (3, 0, 9, 3, 0, 9, 4, 0),
                        (0, 3, 9, 0, 3, 9, 0, 4),
                    ),
                    ((3, 0), (0, 3)),
                ),
            ),
        )
        self.assertTrue(score_task(task, RuleBasedAgent().solve(task)).passed)


if __name__ == "__main__":
    unittest.main()
