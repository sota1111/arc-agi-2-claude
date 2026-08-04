"""SOT-2390 — offline GPU/LLM foundation for the Kaggle champion kernel.

These tests exercise the weight-bearing plumbing WITHOUT a GPU or real weights:

* the grid <-> token I/O round-trips and rejects malformed model output,
* a stub ``generate`` proves the end-to-end decode path assembles a valid
  ``submission.json`` (attempt_1 = model grid, attempt_2 = identity floor),
* with no model (every verifiable environment here) the kernel is
  byte-identical to the identity champion — including under an exec-compatible
  simulation with no ``__file__``, no repo import, and an unstable cwd.
"""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).parents[1]
SUBMISSION_SCRIPT = ROOT / "kaggle" / "kernel" / "submission.py"

CHALLENGES = {
    "rotate": {
        "train": [{"input": [[1, 2], [3, 4]], "output": [[3, 1], [4, 2]]}],
        "test": [{"input": [[5, 6], [7, 8]]}],
    }
}


def load_submission_module():
    spec = importlib.util.spec_from_file_location("kaggle_submission", SUBMISSION_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load Kaggle submission module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GridTokenIOTest(unittest.TestCase):
    def setUp(self):
        self.module = load_submission_module()

    def test_grid_text_round_trip(self):
        grid = [[0, 1, 2], [3, 4, 5]]
        text = self.module._grid_to_text(grid)
        self.assertEqual(text, "012\n345")
        self.assertEqual(self.module._text_to_grid(text), grid)

    def test_text_to_grid_tolerates_fences_and_prose(self):
        text = "Here is the answer:\n```\n78\n56\n```\nDone."
        self.assertEqual(self.module._text_to_grid(text), [[7, 8], [5, 6]])

    def test_text_to_grid_rejects_ragged_or_empty(self):
        self.assertIsNone(self.module._text_to_grid("12\n345"))
        self.assertIsNone(self.module._text_to_grid("no digits here"))
        self.assertIsNone(self.module._text_to_grid(""))
        self.assertIsNone(self.module._text_to_grid(None))

    def test_prompt_contains_train_and_test(self):
        prompt = self.module._build_prompt(CHALLENGES["rotate"], [[5, 6], [7, 8]])
        self.assertIn("12\n34", prompt)  # example input
        self.assertIn("31\n42", prompt)  # example output
        self.assertIn("56\n78", prompt)  # test input


class StubModelDecodeTest(unittest.TestCase):
    def setUp(self):
        self.module = load_submission_module()

    def test_stub_generator_populates_attempt_1_with_identity_floor(self):
        def stub_generate(prompt):
            # A model that "solves" the rotation, returned as text.
            return "31\n42"

        submission = self.module.build_submission(CHALLENGES, generate=stub_generate)
        self.assertEqual(submission["rotate"][0]["attempt_1"], [[3, 1], [4, 2]])
        # attempt_2 stays identity => identity floor preserved even if wrong.
        self.assertEqual(submission["rotate"][0]["attempt_2"], [[5, 6], [7, 8]])

    def test_malformed_model_output_falls_back_to_identity(self):
        def bad_generate(prompt):
            return "not a grid at all"

        submission = self.module.build_submission(CHALLENGES, generate=bad_generate)
        self.assertEqual(submission["rotate"][0]["attempt_1"], [[5, 6], [7, 8]])
        self.assertEqual(submission["rotate"][0]["attempt_2"], [[5, 6], [7, 8]])

    def test_out_of_range_colour_from_model_is_rejected(self):
        # digit '9' is valid; a colour out of 0-9 cannot be produced as a single
        # digit, but a >30 dimension must be rejected.
        wide = "\n".join("1" * 31 for _ in range(2))

        def wide_generate(prompt):
            return wide

        submission = self.module.build_submission(CHALLENGES, generate=wide_generate)
        self.assertEqual(submission["rotate"][0]["attempt_1"], [[5, 6], [7, 8]])


class IdentityNonRegressionTest(unittest.TestCase):
    def setUp(self):
        self.module = load_submission_module()

    def test_no_model_is_byte_identical_identity(self):
        # generate=None forces the identity path (no GPU / no weights).
        submission = self.module.build_submission(CHALLENGES, generate=None)
        self.assertEqual(
            submission,
            {"rotate": [{"attempt_1": [[5, 6], [7, 8]], "attempt_2": [[5, 6], [7, 8]]}]},
        )

    def test_default_load_model_returns_none_without_gpu(self):
        # No GPU / no /kaggle/input model in this environment.
        self.assertIsNone(self.module._load_model())

    def test_arc_disable_llm_forces_identity(self):
        previous = os.environ.get("ARC_DISABLE_LLM")
        os.environ["ARC_DISABLE_LLM"] = "1"
        try:
            self.assertIsNone(self.module._load_model())
        finally:
            if previous is None:
                os.environ.pop("ARC_DISABLE_LLM", None)
            else:
                os.environ["ARC_DISABLE_LLM"] = previous

    def test_exec_compatible_simulation_writes_identity_submission(self):
        source = SUBMISSION_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("__file__", source)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            challenge_path = root / "challenges.json"
            output_path = root / "nested" / "submission.json"
            challenge_path.write_text(json.dumps(CHALLENGES), encoding="utf-8")
            environment = {
                **os.environ,
                "ARC_CHALLENGES_PATH": str(challenge_path),
                "ARC_SUBMISSION_PATH": str(output_path),
                "ARC_DISABLE_LLM": "1",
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
            submission = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(
                submission,
                {
                    "rotate": [
                        {"attempt_1": [[5, 6], [7, 8]], "attempt_2": [[5, 6], [7, 8]]}
                    ]
                },
            )


if __name__ == "__main__":
    unittest.main()
