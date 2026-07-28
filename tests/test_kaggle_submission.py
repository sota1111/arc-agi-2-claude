"""Contract tests for the dedicated Kaggle champion kernel."""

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


def load_submission_module():
    spec = importlib.util.spec_from_file_location("kaggle_submission", SUBMISSION_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load Kaggle submission module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class KaggleSubmissionTest(unittest.TestCase):
    def test_cycle4_decision_matches_registry_and_identity_kernel(self):
        registry = json.loads((ROOT / "registry.json").read_text(encoding="utf-8"))
        decision = json.loads(
            (ROOT / "docs" / "cycle4-champion-decision.json").read_text(
                encoding="utf-8"
            )
        )

        self.assertFalse(decision["candidate"]["promoted"])
        self.assertTrue(decision["candidate"]["prototype_reverted"])
        self.assertEqual(decision["candidate"]["confirm_passed"], 0)
        self.assertEqual(decision["candidate"]["confirm_tasks"], 120)
        self.assertEqual(decision["champion"], registry["champion"])
        self.assertEqual(decision["champion"], "identity")
        self.assertEqual(decision["submission"]["status"], "skipped")
        self.assertEqual(decision["submission"]["existing_submission_ref"], "55016869")

    def test_build_submission_matches_identity_champion_schema(self):
        module = load_submission_module()
        challenges = {
            "task": {
                "train": [{"input": [[1]], "output": [[2]]}],
                "test": [{"input": [[3, 0], [0, 3]]}],
            }
        }

        self.assertEqual(
            module.build_submission(challenges),
            {
                "task": [
                    {
                        "attempt_1": [[3, 0], [0, 3]],
                        "attempt_2": [[3, 0], [0, 3]],
                    }
                ]
            },
        )

    def test_script_exec_writes_submission_json(self):
        challenges = {
            "task": {
                "train": [{"input": [[1]], "output": [[1]]}],
                "test": [{"input": [[7]]}],
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            challenge_path = Path(directory) / "challenges.json"
            output_path = Path(directory) / "submission.json"
            challenge_path.write_text(json.dumps(challenges), encoding="utf-8")
            environment = {
                **os.environ,
                "ARC_CHALLENGES_PATH": str(challenge_path),
                "ARC_SUBMISSION_PATH": str(output_path),
            }

            subprocess.run(
                [sys.executable, str(SUBMISSION_SCRIPT)],
                check=True,
                cwd="/",
                env=environment,
                capture_output=True,
                text=True,
            )

            self.assertEqual(
                json.loads(output_path.read_text(encoding="utf-8")),
                {
                    "task": [
                        {"attempt_1": [[7]], "attempt_2": [[7]]}
                    ]
                },
            )


if __name__ == "__main__":
    unittest.main()
