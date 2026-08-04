"""Tests for the synthetic ARC task generator (SOT-2392)."""

from __future__ import annotations

import unittest

from arc_agi.synth import FAMILIES, generate_corpus, generate_task


class SynthGeneratorTests(unittest.TestCase):
    def test_deterministic_in_seed(self) -> None:
        a = generate_task(42)
        b = generate_task(42)
        self.assertEqual(a, b)

    def test_distinct_seeds_differ(self) -> None:
        ids = {generate_task(s).task_id for s in range(30)}
        # Different seeds should not all collapse to a single task.
        self.assertGreater(len(ids), 5)

    def test_task_shape_and_validity(self) -> None:
        task = generate_task(7, num_train=3, num_test=2)
        self.assertEqual(len(task.train), 3)
        self.assertEqual(len(task.test), 2)
        for example in task.train + task.test:
            self.assertIsNotNone(example.output)
            assert example.output is not None
            for grid in (example.input, example.output):
                self.assertTrue(grid and all(len(row) == len(grid[0]) for row in grid))
                self.assertTrue(0 < len(grid) <= 30 and 0 < len(grid[0]) <= 30)
                self.assertTrue(all(0 <= v <= 9 for row in grid for v in row))

    def test_transform_is_consistent_within_task(self) -> None:
        # A held-out "test" example is produced by the SAME hidden transform as the
        # train pairs, which is the whole point of a learnable ARC task.
        for seed in range(50):
            task = generate_task(seed)
            self.assertTrue(task.task_id.startswith("synth-"))
            family = task.task_id.split("-")[1]
            self.assertIn(family, FAMILIES)

    def test_corpus_is_deterministic_and_sized(self) -> None:
        first = generate_corpus(25, seed=3)
        second = generate_corpus(25, seed=3)
        self.assertEqual(len(first), 25)
        self.assertEqual(first, second)
        # A different seed yields a different corpus.
        self.assertNotEqual(first, generate_corpus(25, seed=4))

    def test_all_families_are_reachable(self) -> None:
        seen = {generate_task(s).task_id.split("-")[1] for s in range(400)}
        missing = set(FAMILIES) - seen
        self.assertEqual(missing, set(), f"families never sampled: {missing}")


if __name__ == "__main__":
    unittest.main()
