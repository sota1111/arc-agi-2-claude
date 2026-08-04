"""Offline, exec-compatible ARC Prize 2026 submission entry point.

This file is intentionally self-contained: Kaggle may execute its contents
without module-path globals, a stable working directory, network access, or
an installed copy of this repository.

SOT-2390 weight-bearing foundation
----------------------------------
This kernel is the ``code_file`` uploaded by ``kernel-metadata.json`` and is the
only artifact Kaggle executes.  To make the weight-bearing rung (per-task LoRA
test-time training, SOT-2391 / SOT-2392) possible it now carries an *offline*
open-weight LLM loader:

* ``kernel-metadata.json`` enables GPU and bundles the model as a ``model_sources``
  entry (Qwen2.5-7B-Instruct, Apache-2.0), staged read-only under ``/kaggle/input``.
* ``_load_model`` searches ``/kaggle/input`` for that model and returns a
  ``generate(prompt) -> str`` callable, or ``None`` when torch/transformers, a GPU,
  or the weights are unavailable.
* Grid <-> token I/O (``_grid_to_text`` / ``_text_to_grid``) plus ``_llm_attempt``
  decode a single task end-to-end.

Safety invariant (identity non-regression): when no model is loadable — every
environment we can verify here, and any GPU-less Kaggle run — the kernel emits
*byte-identical* identity output (input repeated in both attempts), matching the
incumbent champion (registry.json ``champion=identity``, public 0/120).  Even when
a model IS loaded, ``attempt_2`` stays identity, so the identity floor is preserved
as a lower bound.  This Issue is foundation only and never submits (parent SOT-2388
owns submission).
"""

import glob
import json
import os


DEFAULT_CHALLENGE_PATHS = (
    "/kaggle/input/arc-prize-2026/arc-agi_test_challenges.json",
    "/kaggle/input/arc-prize-2026/arc-agi_test_challenges/arc-agi_test_challenges.json",
)
DEFAULT_OUTPUT_PATH = "/kaggle/working/submission.json"

# Sentinel distinguishing "caller did not pass a generator" (load one) from an
# explicit ``None`` (force identity).  Keeps ``build_submission(challenges)``
# backward compatible with the identity-champion contract test.
_UNSET = object()

# Maximum grid dimension the decoder will accept back from the model.  ARC grids
# are bounded at 30x30; anything larger is treated as a decode failure.
_MAX_GRID_DIM = 30


def _challenge_path():
    override = os.environ.get("ARC_CHALLENGES_PATH")
    if override:
        return override
    for candidate in DEFAULT_CHALLENGE_PATHS:
        if os.path.isfile(candidate):
            return candidate
    matches = sorted(
        glob.glob("/kaggle/input/**/arc-agi_test_challenges.json", recursive=True)
    )
    if matches:
        return matches[0]
    raise FileNotFoundError(
        "arc-agi_test_challenges.json was not found under /kaggle/input"
    )


def _validate_grid(grid, task_id, example):
    if not isinstance(grid, list) or not grid or not all(
        isinstance(row, list) and row for row in grid
    ):
        raise ValueError(f"{task_id} {example} must be a non-empty grid")
    width = len(grid[0])
    if any(len(row) != width for row in grid):
        raise ValueError(f"{task_id} {example} must be rectangular")
    if any(
        not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 9
        for row in grid
        for value in row
    ):
        raise ValueError(f"{task_id} {example} contains an invalid colour")


def _is_valid_grid(grid):
    """Non-raising predicate form of :func:`_validate_grid` for model output."""
    try:
        _validate_grid(grid, "model", "output")
    except ValueError:
        return False
    return (
        len(grid) <= _MAX_GRID_DIM
        and len(grid[0]) <= _MAX_GRID_DIM
    )


# --------------------------------------------------------------------------- #
# Grid <-> token I/O (minimal, deterministic).                                 #
# --------------------------------------------------------------------------- #
def _grid_to_text(grid):
    """Serialise a grid as newline-separated rows of contiguous colour digits."""
    return "\n".join("".join(str(value) for value in row) for row in grid)


def _text_to_grid(text):
    """Parse a model completion back into a grid, or ``None`` on any failure.

    Robust to markdown fences and surrounding prose: it keeps the *last*
    contiguous block of lines that are purely digits and share a common width.
    """
    if not isinstance(text, str):
        return None
    blocks = []
    current = []
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        if line and all(character.isdigit() for character in line):
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    if not blocks:
        return None
    block = blocks[-1]
    width = len(block[0])
    if width == 0 or any(len(line) != width for line in block):
        return None
    grid = [[int(character) for character in line] for line in block]
    return grid if _is_valid_grid(grid) else None


def _build_prompt(task, test_input):
    """Build a minimal instruction prompt from the train pairs + one test input."""
    lines = [
        "You are solving an ARC (Abstraction and Reasoning Corpus) task.",
        "Each grid is written as rows of digits 0-9 (one row per line).",
        "Infer the transformation from the training examples and apply it to the",
        "test input. Reply with ONLY the output grid as rows of digits.",
        "",
    ]
    for index, example in enumerate(task["train"], start=1):
        lines.append(f"Example {index} input:")
        lines.append(_grid_to_text(example["input"]))
        lines.append(f"Example {index} output:")
        lines.append(_grid_to_text(example["output"]))
        lines.append("")
    lines.append("Test input:")
    lines.append(_grid_to_text(test_input))
    lines.append("Test output:")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Offline model loading (exec-compatible, GPU-gated, safe-fallback).           #
# --------------------------------------------------------------------------- #
def _model_dirs():
    """Yield candidate offline model directories staged under /kaggle/input.

    ``ARC_LLM_MODEL_DIR`` overrides the search (used by tests / manual runs).
    A directory qualifies when it contains a Hugging Face ``config.json``.
    """
    override = os.environ.get("ARC_LLM_MODEL_DIR")
    if override:
        if os.path.isfile(os.path.join(override, "config.json")):
            yield override
        return
    for config in sorted(
        glob.glob("/kaggle/input/**/config.json", recursive=True)
    ):
        yield os.path.dirname(config)


def _load_model():
    """Return a ``generate(prompt) -> str`` callable, or ``None`` if unavailable.

    Never raises: any missing dependency, missing GPU, missing weights, or load
    error collapses to ``None`` so the caller falls back to identity.  Honours
    ``ARC_DISABLE_LLM`` to force the identity path regardless of environment.
    """
    if os.environ.get("ARC_DISABLE_LLM"):
        return None
    try:
        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
        )
    except Exception:
        return None
    try:
        if not torch.cuda.is_available():
            return None
    except Exception:
        return None

    model_dir = next(iter(_model_dirs()), None)
    if model_dir is None:
        return None

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        model.eval()
    except Exception:
        return None

    max_new_tokens = int(os.environ.get("ARC_LLM_MAX_NEW_TOKENS", "1024"))

    def generate(prompt):
        try:
            if hasattr(tokenizer, "apply_chat_template"):
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                text = prompt
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            generated = output[0][inputs["input_ids"].shape[1]:]
            return tokenizer.decode(generated, skip_special_tokens=True)
        except Exception:
            return ""

    return generate


def _llm_attempt(task, test_input, generate):
    """Decode one test input with the model, returning a valid grid or ``None``."""
    if generate is None:
        return None
    try:
        completion = generate(_build_prompt(task, test_input))
    except Exception:
        return None
    return _text_to_grid(completion)


def _solve(task, generate=None):
    attempts = []
    for test in task["test"]:
        identity = test["input"]
        # registry.json intentionally keeps identity as the incumbent champion.
        # attempt_2 is always the identity prediction so the identity floor is
        # preserved as a lower bound even when the model guesses wrong.
        prediction = _llm_attempt(task, identity, generate)
        if prediction is None:
            # No model / decode failure -> byte-identical identity champion.
            attempts.append({"attempt_1": identity, "attempt_2": identity})
        else:
            attempts.append({"attempt_1": prediction, "attempt_2": identity})
    return attempts


def build_submission(challenges, generate=_UNSET):
    if generate is _UNSET:
        generate = _load_model()
    if not isinstance(challenges, dict):
        raise ValueError("challenge document must be an object keyed by task_id")
    submission = {}
    for task_id, task in challenges.items():
        if not isinstance(task, dict):
            raise ValueError(f"{task_id} must be an object")
        train = task.get("train")
        tests = task.get("test")
        if not isinstance(train, list) or not train:
            raise ValueError(f"{task_id} must contain at least one training pair")
        if not isinstance(tests, list) or not tests:
            raise ValueError(f"{task_id} must contain at least one test case")
        for index, example in enumerate(train):
            if not isinstance(example, dict) or "input" not in example or "output" not in example:
                raise ValueError(f"{task_id} train[{index}] must contain input and output")
            _validate_grid(example["input"], task_id, f"train[{index}].input")
            _validate_grid(example["output"], task_id, f"train[{index}].output")
        for index, example in enumerate(tests):
            if not isinstance(example, dict) or "input" not in example:
                raise ValueError(f"{task_id} test[{index}] must contain input")
            _validate_grid(example["input"], task_id, f"test[{index}].input")
        submission[task_id] = _solve(task, generate)
    return submission


def main():
    generate = _load_model()
    with open(_challenge_path(), encoding="utf-8") as challenge_file:
        challenges = json.load(challenge_file)
    output_path = os.environ.get("ARC_SUBMISSION_PATH", DEFAULT_OUTPUT_PATH)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as submission_file:
        json.dump(
            build_submission(challenges, generate),
            submission_file,
            separators=(",", ":"),
        )
    mode = "llm" if generate is not None else "identity"
    print(f"wrote {len(challenges)} tasks to {output_path} (mode={mode})")


if __name__ == "__main__":
    main()
