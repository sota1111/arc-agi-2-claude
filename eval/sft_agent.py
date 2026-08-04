"""LLM agent that evaluates the SFT base through the exact Kaggle decode path.

This wraps ``kaggle/kernel/submission.py`` so the SFT-base-vs-identity gate
measures precisely what Kaggle would run: same prompt template, same tolerant
grid parser, same identity floor as ``attempt_2``.  Kept out of ``arc_agi``/tests
because it may import torch/transformers via the kernel loader.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable, Sequence

from arc_agi.models import ArcTask, Grid

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_SCRIPT = ROOT / "kaggle" / "kernel" / "submission.py"


def load_kernel():
    spec = importlib.util.spec_from_file_location("kaggle_submission", SUBMISSION_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load Kaggle submission module")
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


def _to_grid(rows) -> Grid:
    return tuple(tuple(int(v) for v in row) for row in rows)


class SftAgent:
    """Agent that decodes each test input with the kernel + offline model.

    ``generate`` is the callable returned by ``submission._load_model``.  When it
    is ``None`` the agent is byte-identical to identity, so a missing model or GPU
    degrades to the incumbent champion rather than crashing the gate.
    """

    def __init__(self, generate: Callable[[str], str] | None, kernel=None) -> None:
        self._generate = generate
        self._kernel = kernel or load_kernel()

    def solve(self, task: ArcTask) -> Sequence[Sequence[Grid]]:
        kernel_task = _task_to_kernel_dict(task)
        attempts: list[tuple[Grid, ...]] = []
        for example in task.test:
            test_input = [list(r) for r in example.input]
            prediction = self._kernel._llm_attempt(kernel_task, test_input, self._generate)
            identity = _to_grid(example.input)
            if prediction is None:
                attempts.append((identity,))
            else:
                # Mirror the submission: attempt_1 = model, attempt_2 = identity floor.
                attempts.append((_to_grid(prediction), identity))
        return tuple(attempts)


def build_generate(model_dir: str | None, kernel=None):
    """Build a ``generate`` callable from an offline model dir (or ``None``)."""

    import os

    kernel = kernel or load_kernel()
    if not model_dir:
        return None, kernel
    os.environ["ARC_LLM_MODEL_DIR"] = model_dir
    os.environ.pop("ARC_DISABLE_LLM", None)
    return kernel._load_model(), kernel
