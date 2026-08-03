"""Unit tests for the external-mechanism DSL ensemble + augmentation voting (SOT-2352)."""

from __future__ import annotations

import unittest

from agents.ensemble_agent import EnsembleAgent
from arc_agi.ensemble import predict, synthesize
from arc_agi.eval import score_task
from arc_agi.models import ArcExample, ArcTask


def _pair(inp, out):
    return (tuple(tuple(r) for r in inp), tuple(tuple(r) for r in out))


class SynthesisTests(unittest.TestCase):
    def test_geometry_rotation(self) -> None:
        pairs = [
            _pair(((1, 2), (3, 4)), ((3, 1), (4, 2))),
            _pair(((5, 6), (7, 8)), ((7, 5), (8, 6))),
        ]
        progs = synthesize(pairs)
        self.assertTrue(progs)
        self.assertTrue(any(p(pairs[0][0]) == pairs[0][1] for p in progs))

    def test_mirror_layout_fractal(self) -> None:
        # output is a 2x2 mirror tiling of the input (D4 layout).
        g = ((1, 0), (0, 2))
        out = (
            (1, 0, 0, 1),
            (0, 2, 2, 0),
            (0, 2, 2, 0),
            (1, 0, 0, 1),
        )
        pairs = [_pair(g, out)]
        progs = synthesize(pairs)
        self.assertTrue(any(p(g) == out for p in progs))

    def test_symmetry_repair_fills_occlusion(self) -> None:
        # 9 is the occlusion colour; the grid is L-R mirror symmetric.
        inp = ((1, 2, 9, 1), (3, 4, 4, 3))
        out = ((1, 2, 2, 1), (3, 4, 4, 3))
        pairs = [_pair(inp, out)]
        progs = synthesize(pairs)
        self.assertTrue(any(p(inp) == out for p in progs))

    def test_periodic_completion(self) -> None:
        # period (1, 2); 9 marks missing cells to reconstruct.
        inp = ((1, 2, 9, 2, 1, 9),)
        out = ((1, 2, 1, 2, 1, 2),)
        pairs = [_pair(inp, out)]
        progs = synthesize(pairs)
        self.assertTrue(any(p(inp) == out for p in progs))

    def test_keep_largest_object(self) -> None:
        inp = ((1, 0, 0), (1, 0, 2), (1, 0, 0))
        out = ((1, 0, 0), (1, 0, 0), (1, 0, 0))
        pairs = [
            _pair(inp, out),
            _pair(((3, 0, 4), (3, 0, 0), (3, 0, 0)), ((3, 0, 0), (3, 0, 0), (3, 0, 0))),
        ]
        progs = synthesize(pairs)
        self.assertTrue(any(p(inp) == out for p in progs))


class AgentTests(unittest.TestCase):
    def test_predict_is_deterministic(self) -> None:
        train = [
            _pair(((1, 2), (3, 4)), ((3, 1), (4, 2))),
            _pair(((5, 6), (7, 8)), ((7, 5), (8, 6))),
        ]
        test_input = ((9, 8), (7, 6))
        first = predict(train, test_input)
        second = predict(train, test_input)
        self.assertEqual(first, second)
        self.assertEqual(2, len(first))

    def test_agent_solves_rotation_task(self) -> None:
        task = ArcTask(
            "rot",
            (
                ArcExample(((1, 2), (3, 4)), ((3, 1), (4, 2))),
                ArcExample(((5, 6), (7, 8)), ((7, 5), (8, 6))),
            ),
            (ArcExample(((1, 1), (2, 3)), ((2, 1), (3, 1))),),
        )
        self.assertTrue(score_task(task, EnsembleAgent().solve(task)).passed)

    def test_agent_falls_back_to_identity_when_unsolvable(self) -> None:
        # No train-consistent program: agent must not crash and returns grids.
        task = ArcTask(
            "noise",
            (ArcExample(((1, 2),), ((7, 3, 5),)),),
            (ArcExample(((4, 4),)),),
        )
        attempts = EnsembleAgent().solve(task)
        self.assertEqual(1, len(attempts))
        self.assertEqual(2, len(attempts[0]))

    def test_variants_are_stable_on_solvable_task(self) -> None:
        task = ArcTask(
            "rot",
            (
                ArcExample(((1, 2), (3, 4)), ((3, 1), (4, 2))),
                ArcExample(((5, 6), (7, 8)), ((7, 5), (8, 6))),
            ),
            (ArcExample(((1, 1), (2, 3)), ((2, 1), (3, 1))),),
        )
        for variant in range(4):
            self.assertTrue(
                score_task(task, EnsembleAgent(variant=variant).solve(task)).passed
            )


if __name__ == "__main__":
    unittest.main()
