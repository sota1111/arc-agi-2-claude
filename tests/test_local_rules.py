"""Tests for the object/neighbourhood rewrite class and depth-3 search (SOT-2351)."""

from __future__ import annotations

import unittest

from agents import RuleBasedAgent
from agents.rule_based import _crop_nonzero, _rotate
from arc_agi.eval import score_task
from arc_agi.local_rules import (
    apply_local_rule,
    apply_object_recolour,
    learn_local_rule,
    learn_object_recolour,
)
from arc_agi.models import ArcExample, ArcTask
from arc_agi.search import bounded_depth_three, bounded_depth_two


class LocalRuleTests(unittest.TestCase):
    def test_learns_and_generalises_isolated_pixel_denoise(self) -> None:
        source = (
            (0, 0, 0, 0),
            (0, 5, 0, 0),
            (0, 0, 0, 0),
            (0, 5, 5, 0),
        )
        target = (
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            (0, 5, 5, 0),
        )
        table = learn_local_rule([(source, target)], radius=1)
        self.assertIsNotNone(table)
        assert table is not None
        # An interior isolated 5 elsewhere is removed; a connected pair is kept.
        test_input = (
            (0, 0, 0, 0),
            (0, 0, 5, 0),
            (0, 0, 0, 0),
            (0, 5, 5, 0),
        )
        test_expected = (
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            (0, 5, 5, 0),
        )
        self.assertEqual(test_expected, apply_local_rule(test_input, table, radius=1))

    def test_returns_none_on_inconsistent_local_rule(self) -> None:
        # Same neighbourhood window maps to two different outputs across pairs.
        pair_a = (((0, 0, 0), (0, 4, 0), (0, 0, 0)), ((0, 0, 0), (0, 1, 0), (0, 0, 0)))
        pair_b = (((0, 0, 0), (0, 4, 0), (0, 0, 0)), ((0, 0, 0), (0, 2, 0), (0, 0, 0)))
        self.assertIsNone(learn_local_rule([pair_a, pair_b], radius=1))

    def test_returns_none_when_shape_changes(self) -> None:
        source = ((1, 2), (3, 4))
        target = ((1, 2, 0), (3, 4, 0))
        self.assertIsNone(learn_local_rule([(source, target)], radius=1))

    def test_agent_solves_denoise_task_via_local_rule(self) -> None:
        task = ArcTask(
            "denoise",
            (
                ArcExample(
                    ((0, 0, 0, 0), (0, 5, 0, 0), (0, 0, 0, 0), (0, 5, 5, 0)),
                    ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 5, 5, 0)),
                ),
            ),
            (
                ArcExample(
                    ((0, 0, 0, 0), (0, 0, 5, 0), (0, 0, 0, 0), (0, 5, 5, 0)),
                    ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 5, 5, 0)),
                ),
            ),
        )
        self.assertTrue(score_task(task, RuleBasedAgent().solve(task)).passed)


class ObjectRecolourTests(unittest.TestCase):
    def test_learns_recolour_by_area_rank(self) -> None:
        source = ((2, 2, 0, 3), (2, 2, 0, 0))
        target = ((8, 8, 0, 4), (8, 8, 0, 0))  # largest object -> 8, smallest -> 4
        mapping = learn_object_recolour(
            [(source, target)],
            connectivity=4,
            mode="same_color",
            feature="cell_count_rank",
        )
        self.assertIsNotNone(mapping)
        assert mapping is not None
        test_input = ((0, 7, 0, 0), (6, 6, 6, 0))  # smallest=single, largest=triple
        recoloured = apply_object_recolour(
            test_input,
            mapping,
            connectivity=4,
            mode="same_color",
            feature="cell_count_rank",
        )
        self.assertEqual(((0, 4, 0, 0), (8, 8, 8, 0)), recoloured)

    def test_returns_none_when_background_changes(self) -> None:
        source = ((1, 0), (0, 0))
        target = ((2, 0), (0, 9))  # a background cell changed -> not a pure recolour
        self.assertIsNone(
            learn_object_recolour(
                [(source, target)],
                connectivity=4,
                mode="same_color",
                feature="area",
            )
        )


class DepthThreeSearchTests(unittest.TestCase):
    def test_depth_three_reaches_three_stage_program(self) -> None:
        grid = ((0, 0, 0, 0), (0, 1, 2, 0), (0, 0, 3, 0), (0, 0, 0, 0))
        target = _rotate(_rotate(_crop_nonzero(grid)))  # crop -> rot90 -> rot90
        primitives = (_crop_nonzero, _rotate)
        pairs = [(grid, target)]

        depth_two = bounded_depth_two(primitives, pairs)
        self.assertFalse(
            any(program(grid) == target for program in depth_two),
            "target must be unreachable at depth two for this primitive set",
        )
        depth_three = bounded_depth_three(primitives, pairs)
        self.assertTrue(any(program(grid) == target for program in depth_three))

    def test_depth_three_respects_candidate_limit(self) -> None:
        # Identity-heavy primitives make every composition train-consistent; the
        # candidate cap must bound the returned program count deterministically.
        identity = lambda g: g  # noqa: E731 - test-local primitive
        primitives = (identity, _rotate)
        pairs = [(((1, 2), (3, 4)), ((1, 2), (3, 4)))]
        programs = bounded_depth_three(
            primitives, pairs, beam_width=8, candidate_limit=4, node_budget=100
        )
        self.assertLessEqual(len(programs), 4)


class DeterminismTests(unittest.TestCase):
    def test_solve_is_deterministic(self) -> None:
        task = ArcTask(
            "denoise",
            (
                ArcExample(
                    ((0, 0, 0, 0), (0, 5, 0, 0), (0, 0, 0, 0), (0, 5, 5, 0)),
                    ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 5, 5, 0)),
                ),
            ),
            (
                ArcExample(
                    ((0, 0, 0, 0), (0, 0, 5, 0), (0, 0, 0, 0), (0, 5, 5, 0)),
                    None,
                ),
            ),
        )
        agent = RuleBasedAgent()
        self.assertEqual(agent.solve(task), agent.solve(task))


if __name__ == "__main__":
    unittest.main()
