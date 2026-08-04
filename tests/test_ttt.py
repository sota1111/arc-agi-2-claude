"""Tests for the per-task test-time-training augmentation + voting core (SOT-2391).

These cover the pure-Python half of the TTT recipe (no torch): the dihedral-8 and
colour augmentation algebra and its exact inverse, the leave-one-out training
record construction, the majority vote, and an end-to-end *exec-compatible* decode
simulation that drives the exact Kaggle parser with a stub generator — proving the
mechanism recovers the right grid and preserves the identity floor with no GPU.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from arc_agi.models import ArcExample, ArcTask
from arc_agi.sft import grid_to_text
from arc_agi.synth import generate_task
from arc_agi.ttt import (
    DIHEDRAL,
    DIHEDRAL_NAMES,
    Augmentation,
    color_permutation,
    inference_prompts,
    make_augmentations,
    ttt_records,
    vote,
)
import random

ROOT = Path(__file__).parents[1]
SUBMISSION_SCRIPT = ROOT / "kaggle" / "kernel" / "submission.py"


def load_submission_module():
    spec = importlib.util.spec_from_file_location("kaggle_submission", SUBMISSION_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _grids():
    yield ((1, 2, 3), (4, 5, 6))            # non-square 2x3
    yield ((1, 2), (3, 4), (5, 6))          # non-square 3x2
    yield ((0, 1, 0), (2, 0, 3), (0, 4, 0))  # square 3x3
    yield ((7,),)                            # 1x1


class DihedralTests(unittest.TestCase):
    def test_eight_distinct_named_symmetries(self) -> None:
        self.assertEqual(len(DIHEDRAL), 8)
        self.assertEqual(len(set(DIHEDRAL_NAMES)), 8)

    def test_forward_inverse_round_trip(self) -> None:
        for name, (forward, inverse) in DIHEDRAL.items():
            for grid in _grids():
                self.assertEqual(inverse(forward(grid)), grid, name)
                # dimensions must be preserved after a round trip
                self.assertEqual(len(inverse(forward(grid))), len(grid), name)

    def test_rot90_rot270_are_mutual_inverses(self) -> None:
        rot90, _ = DIHEDRAL["rot90"]
        rot270, _ = DIHEDRAL["rot270"]
        for grid in _grids():
            self.assertEqual(rot270(rot90(grid)), grid)
            self.assertEqual(rot90(rot270(grid)), grid)


class ColourTests(unittest.TestCase):
    def test_permutation_round_trips_and_fixes_background(self) -> None:
        rng = random.Random(3)
        for _ in range(20):
            forward, inverse = color_permutation(rng)
            self.assertEqual(forward.get(0, 0), 0)  # background untouched
            self.assertEqual(inverse.get(0, 0), 0)
            for color in range(1, 10):
                self.assertEqual(inverse[forward[color]], color)

    def test_augmentation_forward_invert_round_trip(self) -> None:
        augs = make_augmentations(12, seed=7)
        for aug in augs:
            for grid in _grids():
                self.assertEqual(aug.invert(aug.forward(grid)), grid, aug.name)

    def test_make_augmentations_first_is_clean_identity(self) -> None:
        augs = make_augmentations(5, seed=1)
        self.assertEqual(len(augs), 5)
        first = augs[0]
        self.assertEqual(first.dihedral, "identity")
        grid = ((1, 2), (3, 4))
        self.assertEqual(first.forward(grid), grid)  # no colour change either


class RecordTests(unittest.TestCase):
    def setUp(self) -> None:
        self.kernel = load_submission_module()

    def test_leave_one_out_records_parse_through_kernel(self) -> None:
        task = generate_task(5)  # 3 train pairs by default
        augs = make_augmentations(4, seed=2)
        records = ttt_records(task, augs)
        # one record per (augmentation, train pair)
        self.assertEqual(len(records), 4 * len(task.train))
        for record in records:
            self.assertIn("Test output:", record["prompt"])
            parsed = self.kernel._text_to_grid(record["completion"])
            self.assertIsNotNone(parsed)

    def test_single_pair_task_still_produces_records(self) -> None:
        task = ArcTask(
            task_id="one",
            train=(ArcExample(((1, 2), (3, 4)), ((4, 3), (2, 1))),),
            test=(ArcExample(((5, 6), (7, 8)), ((8, 7), (6, 5))),),
        )
        records = ttt_records(task, make_augmentations(2, seed=0))
        self.assertEqual(len(records), 2)  # 2 augs x 1 pair

    def test_inference_prompts_one_per_augmentation(self) -> None:
        task = generate_task(9)
        augs = make_augmentations(6, seed=4)
        prompts = inference_prompts(task, task.test[0].input, augs)
        self.assertEqual(len(prompts), 6)
        for aug, prompt in prompts:
            self.assertIsInstance(prompt, str)
            self.assertTrue(prompt.endswith("Test output:"))


class VoteTests(unittest.TestCase):
    def test_majority_wins(self) -> None:
        a = ((1, 1), (1, 1))
        b = ((2, 2), (2, 2))
        self.assertEqual(vote([a, b, a]), a)

    def test_ties_broken_by_earliest(self) -> None:
        a = ((1,),)
        b = ((2,),)
        self.assertEqual(vote([a, b]), a)
        self.assertEqual(vote([b, a]), b)

    def test_all_none_returns_none(self) -> None:
        self.assertIsNone(vote([None, None]))

    def test_ignores_none_entries(self) -> None:
        a = ((3,),)
        self.assertEqual(vote([None, a, None]), a)


class ExecCompatDecodeTests(unittest.TestCase):
    """Drive the full augment -> (stub) generate -> parse -> invert -> vote path.

    No torch/GPU: a stub generator returns the *correct* augmented target grid in
    the kernel's grid-text format, so a faithful pipeline must recover the true
    output after inversion and voting.  Mirrors what ``eval/ttt_agent.py`` does at
    runtime through the exact kernel parser.
    """

    def setUp(self) -> None:
        self.kernel = load_submission_module()

    def _decode_with_stub(self, task, test_example, augs, stub):
        prompts = inference_prompts(task, test_example.input, augs)
        candidates = []
        for aug, prompt in prompts:
            completion = stub(aug, prompt)
            parsed = self.kernel._text_to_grid(completion)
            candidates.append(aug.invert(parsed) if parsed is not None else None)
        voted = vote(candidates)
        identity = tuple(tuple(int(v) for v in row) for row in test_example.input)
        if voted is None:
            return (identity,)
        return (voted, identity)

    def test_oracle_stub_recovers_true_output(self) -> None:
        # rot180 is a self-labelling transform: output = rot180(input).  A stub
        # that returns the augmented target must invert+vote back to the truth.
        task = generate_task(3)
        augs = make_augmentations(6, seed=5)
        for test in task.test:
            true_output = test.output
            assert true_output is not None

            def oracle(aug, _prompt, _out=true_output):
                return grid_to_text(aug.forward(_out))

            attempts = self._decode_with_stub(task, test, augs, oracle)
            self.assertEqual(attempts[0], true_output)
            # identity floor retained as the second attempt
            self.assertEqual(attempts[-1], tuple(tuple(r) for r in test.input))

    def test_decode_failure_falls_back_to_identity(self) -> None:
        task = generate_task(4)
        augs = make_augmentations(4, seed=6)
        for test in task.test:
            attempts = self._decode_with_stub(
                task, test, augs, lambda _a, _p: "no grid here"
            )
            identity = tuple(tuple(int(v) for v in row) for row in test.input)
            self.assertEqual(attempts, (identity,))


if __name__ == "__main__":
    unittest.main()
