"""SOT-2431 — per-task LoRA TTT integrated into the exec-compatible kernel.

Two things are proven here without a GPU:

* **byte-sync drift-guard** — the augmentation algebra, leave-one-out records,
  inference prompts and majority vote that ``kaggle/kernel/submission.py`` now
  carries are byte-identical to the reference ``arc_agi/ttt.py`` (so the pillar
  shipped inside the Kaggle artifact is the same mechanism the eval measures);
* **solver decode path** — the kernel's ``_TttSolver`` drives
  augment -> (stub) decode -> parse -> invert -> vote and preserves the identity
  floor, and with no GPU / weights the kernel degrades to ``None`` (identity).
"""

from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path

from arc_agi.sft import grid_to_text
from arc_agi.synth import generate_task
from arc_agi.ttt import (
    inference_prompts,
    make_augmentations,
    ttt_records,
    vote,
)


ROOT = Path(__file__).parents[1]
SUBMISSION_SCRIPT = ROOT / "kaggle" / "kernel" / "submission.py"


def load_submission_module():
    spec = importlib.util.spec_from_file_location("kaggle_submission", SUBMISSION_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _kernel_task(task) -> dict:
    """Convert an ``ArcTask`` to the JSON challenge-dict the kernel consumes."""
    return {
        "train": [
            {"input": [list(r) for r in ex.input], "output": [list(r) for r in ex.output]}
            for ex in task.train
            if ex.output is not None
        ],
        "test": [{"input": [list(r) for r in ex.input]} for ex in task.test],
    }


def _sample_grids():
    yield ((1, 2, 3), (4, 5, 6))
    yield ((1, 2), (3, 4), (5, 6))
    yield ((0, 1, 0), (2, 0, 3), (0, 4, 0))
    yield ((7,),)


class AugmentationDriftGuard(unittest.TestCase):
    """Kernel-ported augmentations match arc_agi/ttt.py exactly."""

    def setUp(self) -> None:
        self.kernel = load_submission_module()

    def test_dihedral_table_matches(self) -> None:
        self.assertEqual(self.kernel._DIHEDRAL_NAMES, tuple(self.kernel._DIHEDRAL))
        self.assertEqual(len(self.kernel._DIHEDRAL), 8)

    def test_make_augmentations_forward_invert_match_reference(self) -> None:
        ref = make_augmentations(12, seed=7)
        got = self.kernel._make_augmentations(12, seed=7)
        self.assertEqual(len(ref), len(got))
        for ref_aug, got_aug in zip(ref, got):
            self.assertEqual(ref_aug.name, got_aug.name)
            for grid in _sample_grids():
                self.assertEqual(ref_aug.forward(grid), got_aug.forward(grid), got_aug.name)
                self.assertEqual(got_aug.invert(got_aug.forward(grid)), grid, got_aug.name)
                # forward output must be byte-identical to the reference frame
                self.assertEqual(
                    grid_to_text(got_aug.forward(grid)),
                    grid_to_text(ref_aug.forward(grid)),
                )

    def test_first_augmentation_is_clean_identity(self) -> None:
        augs = self.kernel._make_augmentations(5, seed=1)
        self.assertEqual(augs[0].dihedral, "identity")
        grid = ((1, 2), (3, 4))
        self.assertEqual(augs[0].forward(grid), grid)


class RecordAndPromptDriftGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.kernel = load_submission_module()

    def test_ttt_records_byte_identical(self) -> None:
        task = generate_task(5)
        ref = ttt_records(task, make_augmentations(4, seed=2))
        got = self.kernel._ttt_records(_kernel_task(task), self.kernel._make_augmentations(4, seed=2))
        self.assertEqual(ref, got)
        self.assertEqual(len(got), 4 * len(task.train))

    def test_inference_prompts_byte_identical(self) -> None:
        task = generate_task(9)
        test_input = task.test[0].input
        ref = inference_prompts(task, test_input, make_augmentations(6, seed=4))
        got = self.kernel._inference_prompts(
            _kernel_task(task),
            [list(r) for r in test_input],
            self.kernel._make_augmentations(6, seed=4),
        )
        self.assertEqual([p for _, p in ref], [p for _, p in got])
        for _, prompt in got:
            self.assertTrue(prompt.endswith("Test output:"))

    def test_single_pair_task_still_produces_records(self) -> None:
        task = {
            "train": [{"input": [[1, 2], [3, 4]], "output": [[4, 3], [2, 1]]}],
            "test": [{"input": [[5, 6], [7, 8]]}],
        }
        records = self.kernel._ttt_records(task, self.kernel._make_augmentations(2, seed=0))
        self.assertEqual(len(records), 2)  # 2 augs x 1 pair

    def test_vote_matches_reference(self) -> None:
        a, b = ((1, 1), (1, 1)), ((2, 2), (2, 2))
        self.assertEqual(self.kernel._vote([a, b, a]), vote([a, b, a]))
        self.assertEqual(self.kernel._vote([None, b]), vote([None, b]))
        self.assertIsNone(self.kernel._vote([None, None]))


# Identity-labelling task: output == input, so the true output of the test case
# is its own input.  An echo decoder that returns the prompt's (augmented) test
# input must invert+vote back to the true output through every augmentation.
_IDENTITY_TASK = {
    "train": [{"input": [[1, 2], [3, 4]], "output": [[1, 2], [3, 4]]}],
    "test": [{"input": [[5, 6], [7, 8]]}],
}


class SolverDecodePathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.kernel = load_submission_module()

    def test_echo_decoder_recovers_true_output_via_vote(self) -> None:
        module = self.kernel

        def echo(prompt):
            # The last digit block of the prompt is the augmented test input.
            grid = module._text_to_grid(prompt)
            return module._grid_to_text(grid)

        solver = module._TttSolver(lambda task: echo)
        submission = module.build_submission({"t": _IDENTITY_TASK}, solver=solver)
        # attempt_1 recovered through augment -> decode -> invert -> vote
        self.assertEqual(submission["t"][0]["attempt_1"], [[5, 6], [7, 8]])
        # attempt_2 stays the identity floor
        self.assertEqual(submission["t"][0]["attempt_2"], [[5, 6], [7, 8]])

    def test_decode_failure_falls_back_to_identity_floor(self) -> None:
        module = self.kernel
        solver = module._TttSolver(lambda task: (lambda prompt: "no grid here"))
        submission = module.build_submission({"t": _IDENTITY_TASK}, solver=solver)
        self.assertEqual(submission["t"][0]["attempt_1"], [[5, 6], [7, 8]])
        self.assertEqual(submission["t"][0]["attempt_2"], [[5, 6], [7, 8]])

    def test_oversized_decode_falls_back_to_identity_floor(self) -> None:
        module = self.kernel
        oversized = "\n".join("1" * 31 for _ in range(2))
        solver = module._TttSolver(lambda task: (lambda prompt: oversized))
        submission = module.build_submission({"t": _IDENTITY_TASK}, solver=solver)
        self.assertEqual(submission["t"][0]["attempt_1"], [[5, 6], [7, 8]])

    def test_reset_is_called_after_each_task(self) -> None:
        module = self.kernel
        calls = {"reset": 0}

        def reset():
            calls["reset"] += 1

        solver = module._TttSolver(
            lambda task: (lambda prompt: "no grid"), reset=reset
        )
        module.build_submission({"a": _IDENTITY_TASK, "b": _IDENTITY_TASK}, solver=solver)
        self.assertEqual(calls["reset"], 2)


class SolverLoaderFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.kernel = load_submission_module()

    def test_load_ttt_solver_none_without_gpu(self) -> None:
        # No GPU / no /kaggle/input base weights in this environment.
        self.assertIsNone(self.kernel._load_ttt_solver())

    def test_arc_disable_llm_forces_none(self) -> None:
        previous = os.environ.get("ARC_DISABLE_LLM")
        os.environ["ARC_DISABLE_LLM"] = "1"
        try:
            self.assertIsNone(self.kernel._load_ttt_solver())
        finally:
            if previous is None:
                os.environ.pop("ARC_DISABLE_LLM", None)
            else:
                os.environ["ARC_DISABLE_LLM"] = previous

    def test_default_build_submission_is_identity_without_gpu(self) -> None:
        # No solver, no generate -> byte-identical identity champion.
        submission = self.kernel.build_submission({"t": _IDENTITY_TASK})
        self.assertEqual(
            submission["t"][0],
            {"attempt_1": [[5, 6], [7, 8]], "attempt_2": [[5, 6], [7, 8]]},
        )


class ConfigEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        self.kernel = load_submission_module()

    def test_env_overrides_budget_knobs(self) -> None:
        overrides = {
            "ARC_TTT_STEPS": "7",
            "ARC_TTT_TRAIN_AUG": "3",
            "ARC_TTT_INFER_AUG": "2",
            "ARC_TTT_MAX_NEW_TOKENS": "128",
            "ARC_TTT_LORA_R": "8",
            "ARC_TTT_GRAD_CKPT": "0",
        }
        previous = {k: os.environ.get(k) for k in overrides}
        os.environ.update(overrides)
        try:
            config = self.kernel._TttConfig()
            self.assertEqual(config.ttt_steps, 7)
            self.assertEqual(config.num_train_aug, 3)
            self.assertEqual(config.num_infer_aug, 2)
            self.assertEqual(config.max_new_tokens, 128)
            self.assertEqual(config.lora_r, 8)
            self.assertFalse(config.grad_checkpoint)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_defaults_mirror_ttt_agent(self) -> None:
        config = self.kernel._TttConfig()
        self.assertEqual(config.ttt_steps, 32)
        self.assertEqual(config.num_train_aug, 8)
        self.assertEqual(config.num_infer_aug, 6)
        self.assertEqual(config.max_new_tokens, 640)
        self.assertTrue(config.grad_checkpoint)


if __name__ == "__main__":
    unittest.main()
