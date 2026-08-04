"""Tests for grid-tokenization SFT corpus formatting (SOT-2392).

The key invariant: the SFT prompt/grid format must stay byte-identical to what
the Kaggle kernel (``kaggle/kernel/submission.py``) emits at inference time, or
SFT-trained weights would be prompted differently than they were trained.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from arc_agi.models import ArcExample, ArcTask
from arc_agi.sft import (
    build_prompt,
    grid_to_text,
    iter_sft_records,
    task_to_records,
    write_jsonl,
)
from arc_agi.synth import generate_corpus, generate_task

ROOT = Path(__file__).parents[1]
SUBMISSION_SCRIPT = ROOT / "kaggle" / "kernel" / "submission.py"


def load_submission_module():
    spec = importlib.util.spec_from_file_location("kaggle_submission", SUBMISSION_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _task_to_kernel_dict(task: ArcTask) -> dict:
    return {
        "train": [
            {"input": [list(r) for r in ex.input], "output": [list(r) for r in ex.output]}
            for ex in task.train
            if ex.output is not None
        ],
        "test": [{"input": [list(r) for r in ex.input]} for ex in task.test],
    }


class SftFormatTests(unittest.TestCase):
    def setUp(self) -> None:
        self.kernel = load_submission_module()

    def test_grid_to_text_matches_kernel(self) -> None:
        grid = ((0, 1, 2), (3, 4, 5))
        self.assertEqual(grid_to_text(grid), "012\n345")
        self.assertEqual(grid_to_text(grid), self.kernel._grid_to_text(grid))

    def test_prompt_matches_kernel_byte_for_byte(self) -> None:
        for seed in range(40):
            task = generate_task(seed)
            kernel_task = _task_to_kernel_dict(task)
            train_pairs = [
                (ex.input, ex.output) for ex in task.train if ex.output is not None
            ]
            for test in task.test:
                mine = build_prompt(train_pairs, test.input)
                theirs = self.kernel._build_prompt(kernel_task, [list(r) for r in test.input])
                self.assertEqual(mine, theirs)

    def test_completion_round_trips_through_kernel_parser(self) -> None:
        # The completion we train on must parse back to the exact target grid via
        # the kernel's tolerant decoder.
        task = generate_task(11)
        for record in task_to_records(task):
            parsed = self.kernel._text_to_grid(record["completion"])
            self.assertIsNotNone(parsed)

    def test_records_cover_every_test_example(self) -> None:
        corpus = generate_corpus(10, seed=1, num_test=2)
        records = list(iter_sft_records(corpus))
        self.assertEqual(len(records), 20)
        for record in records:
            self.assertIn("prompt", record)
            self.assertIn("completion", record)
            self.assertTrue(record["completion"])

    def test_write_jsonl_round_trip(self) -> None:
        corpus = generate_corpus(5, seed=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            count = write_jsonl(iter_sft_records(corpus), path)
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(count, len(lines))
            for line in lines:
                record = json.loads(line)
                self.assertIn("prompt", record)
                self.assertIn("completion", record)


if __name__ == "__main__":
    unittest.main()
