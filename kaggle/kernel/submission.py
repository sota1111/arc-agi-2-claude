"""Offline, exec-compatible ARC Prize 2026 submission entry point.

This file is intentionally self-contained: Kaggle may execute its contents
without module-path globals, a stable working directory, network access, or
an installed copy of this repository.

SOT-2390 weight-bearing foundation
----------------------------------
This kernel is the ``code_file`` uploaded by ``kernel-metadata.json`` and is the
only artifact Kaggle executes.  To make the weight-bearing rung possible it
carries an *offline* open-weight LLM loader:

* ``kernel-metadata.json`` enables GPU and bundles the model as a ``model_sources``
  entry (Qwen2.5-7B-Instruct, Apache-2.0), staged read-only under ``/kaggle/input``.
* ``_load_model`` searches ``/kaggle/input`` for that model and returns a
  ``generate(prompt) -> str`` callable, or ``None`` when torch/transformers, a GPU,
  or the weights are unavailable.
* Grid <-> token I/O (``_grid_to_text`` / ``_text_to_grid``) plus ``_llm_attempt``
  decode a single task end-to-end (the SOT-2390 single-shot greedy path, retained
  for the offline-loader tests).

SOT-2431 score-bearing pillar (per-task LoRA TTT)
-------------------------------------------------
The score-bearing pillar of the ARC-Prize winning recipe — *per-task* test-time
training — is now integrated into the artifact Kaggle actually runs.  For each
task the kernel (when a GPU + offline base weights are available):

1. resets a **fresh** LoRA adapter on the offline base;
2. expands that task's train demos with label-preserving augmentations
   (dihedral-8 grid symmetries + colour permutations) and fine-tunes the adapter
   for a few steps on the leave-one-out records (``_ttt_records``);
3. decodes the test input under several augmentations, parses each completion
   with the exact kernel parser (``_text_to_grid``), inverts the augmentation, and
   majority-votes the candidates (``_vote``) into ``attempt_1``;
4. unloads the adapter so the next task starts from the un-adapted base.

The augmentation algebra / records / prompts / vote below are byte-synced with
``arc_agi/ttt.py`` (drift-guarded by ``tests/test_ttt_kernel_sync.py``) and the
prompt format is byte-synced with ``arc_agi/sft.py`` / the SOT-2390 kernel prompt,
so the TTT training data and the submission-time decode share one exact format.

TTT budget knobs are environment-controlled (``ARC_TTT_STEPS`` /
``ARC_TTT_TRAIN_AUG`` / ``ARC_TTT_INFER_AUG`` / ``ARC_TTT_MAX_NEW_TOKENS`` /
``ARC_TTT_TASK_TIMEOUT`` / ...).  SOT-2432 calibrated the defaults for the
selected compute-optimal open-weight tier (Qwen3-4B class, Apache-2.0) so that
240 tasks x (per-task TTT + augmentation decode) fit the Kaggle L4x4 / 12h budget
with margin; the derivation is recorded in ``docs/ai/ttt-compute-budget.{md,json}``.
A per-task wall-clock timeout (``ARC_TTT_TASK_TIMEOUT``, default 150s) hard-caps
each task: when TTT + decode overruns the budget the kernel abandons ``attempt_1``
and falls back to the identity floor for that task, so even if *every* task times
out the run still finishes inside 12h (240 x 150s = 10h) without regressing below
identity.

Safety invariant (identity non-regression): when no base model is loadable — every
environment we can verify here, and any GPU-less Kaggle run — the kernel emits
*byte-identical* identity output (input repeated in both attempts), matching the
incumbent champion (registry.json ``champion=identity``, public 0/120).  Even when
a model IS loaded, ``attempt_2`` stays identity, so the identity floor is preserved
as a lower bound.  This Issue integrates the pillar but never submits (parent
SOT-2429 owns submission).
"""

import gc
import glob
import json
import os
import random
import time


DEFAULT_CHALLENGE_PATHS = (
    "/kaggle/input/arc-prize-2026/arc-agi_test_challenges.json",
    "/kaggle/input/arc-prize-2026/arc-agi_test_challenges/arc-agi_test_challenges.json",
)
DEFAULT_OUTPUT_PATH = "/kaggle/working/submission.json"

# Sentinel distinguishing "caller did not pass a generator/solver" (load one) from
# an explicit ``None`` (force identity / the single-decode path).  Keeps
# ``build_submission(challenges)`` backward compatible with the identity-champion
# contract test.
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


def _build_prompt_pairs(train_pairs, test_input):
    """Build the kernel's instruction prompt from explicit train pairs.

    Byte-synced with ``arc_agi.sft.build_prompt`` (same header, ordering, blank
    lines and trailing ``Test output:`` cue) so per-task TTT training records and
    submission-time inference share one exact format.
    """
    lines = [
        "You are solving an ARC (Abstraction and Reasoning Corpus) task.",
        "Each grid is written as rows of digits 0-9 (one row per line).",
        "Infer the transformation from the training examples and apply it to the",
        "test input. Reply with ONLY the output grid as rows of digits.",
        "",
    ]
    for index, (source, target) in enumerate(train_pairs, start=1):
        lines.append(f"Example {index} input:")
        lines.append(_grid_to_text(source))
        lines.append(f"Example {index} output:")
        lines.append(_grid_to_text(target))
        lines.append("")
    lines.append("Test input:")
    lines.append(_grid_to_text(test_input))
    lines.append("Test output:")
    return "\n".join(lines)


def _build_prompt(task, test_input):
    """Build a minimal instruction prompt from the train pairs + one test input."""
    train_pairs = [(example["input"], example["output"]) for example in task["train"]]
    return _build_prompt_pairs(train_pairs, test_input)


# --------------------------------------------------------------------------- #
# Per-task TTT augmentation algebra (byte-synced with arc_agi/ttt.py).          #
# Ported self-contained so the score-bearing pillar ships inside the artifact   #
# Kaggle executes; tests/test_ttt_kernel_sync.py drift-guards the equivalence.  #
# --------------------------------------------------------------------------- #
def _as_grid(grid):
    return tuple(tuple(int(value) for value in row) for row in grid)


def _identity(grid):
    return grid


def _flip_h(grid):
    """Mirror left-right (reverse each row)."""
    return tuple(tuple(reversed(row)) for row in grid)


def _flip_v(grid):
    """Mirror top-bottom (reverse row order)."""
    return tuple(reversed(grid))


def _rot180(grid):
    return tuple(tuple(reversed(row)) for row in reversed(grid))


def _rot90(grid):
    """Rotate clockwise 90 degrees."""
    return tuple(
        tuple(grid[r][c] for r in range(len(grid) - 1, -1, -1))
        for c in range(len(grid[0]))
    )


def _rot270(grid):
    """Rotate counter-clockwise 90 degrees (inverse of ``_rot90``)."""
    return tuple(
        tuple(row[c] for row in grid)
        for c in range(len(grid[0]) - 1, -1, -1)
    )


def _transpose(grid):
    """Reflect across the main diagonal."""
    return tuple(tuple(row[c] for row in grid) for c in range(len(grid[0])))


def _anti_transpose(grid):
    """Reflect across the anti-diagonal (own inverse)."""
    h, w = len(grid), len(grid[0])
    return tuple(
        tuple(grid[h - 1 - j][w - 1 - i] for j in range(h))
        for i in range(w)
    )


# name -> (forward, inverse).  rot90/rot270 are mutual inverses; the rest are
# involutions (their own inverse).
_DIHEDRAL = {
    "identity": (_identity, _identity),
    "rot90": (_rot90, _rot270),
    "rot180": (_rot180, _rot180),
    "rot270": (_rot270, _rot90),
    "flip_h": (_flip_h, _flip_h),
    "flip_v": (_flip_v, _flip_v),
    "transpose": (_transpose, _transpose),
    "anti_transpose": (_anti_transpose, _anti_transpose),
}
_DIHEDRAL_NAMES = tuple(_DIHEDRAL)


def _apply_color(grid, mapping):
    return tuple(tuple(mapping.get(value, value) for value in row) for row in grid)


def _color_permutation(rng, keep_background=True):
    """Return a (forward, inverse) colour bijection.

    With ``keep_background`` (default) colour 0 is fixed and 1-9 are permuted.
    """
    colors = list(range(1, 10)) if keep_background else list(range(10))
    shuffled = colors[:]
    rng.shuffle(shuffled)
    forward = {src: dst for src, dst in zip(colors, shuffled)}
    inverse = {dst: src for src, dst in zip(colors, shuffled)}
    return forward, inverse


class _Augmentation:
    """A composed (colour ∘ dihedral) grid augmentation with an exact inverse."""

    def __init__(self, dihedral, color_forward, color_inverse):
        self.dihedral = dihedral
        self.color_forward = color_forward
        self.color_inverse = color_inverse

    @property
    def name(self):
        return self.dihedral

    def forward(self, grid):
        transform, _ = _DIHEDRAL[self.dihedral]
        return _apply_color(transform(_as_grid(grid)), self.color_forward)

    def invert(self, grid):
        """Undo ``forward``: reverse the colour map, then the dihedral op."""
        _, inverse = _DIHEDRAL[self.dihedral]
        return inverse(_apply_color(_as_grid(grid), self.color_inverse))


def _make_augmentations(count, seed, keep_background=True):
    """Build ``count`` deterministic augmentations.

    The first is always the identity view (dihedral=identity, no colour change);
    the rest cycle the dihedral group with a fresh colour permutation each.
    """
    if count <= 0:
        return []
    rng = random.Random(seed)
    identity_map = {c: c for c in range(10)}
    augs = [_Augmentation("identity", dict(identity_map), dict(identity_map))]
    for index in range(1, count):
        dihedral = _DIHEDRAL_NAMES[index % len(_DIHEDRAL_NAMES)]
        forward, inverse = _color_permutation(rng, keep_background=keep_background)
        augs.append(_Augmentation(dihedral, forward, inverse))
    return augs


def _train_pairs(task):
    return [
        (_as_grid(example["input"]), _as_grid(example["output"]))
        for example in task["train"]
        if example.get("output") is not None
    ]


def _ttt_records(task, augmentations):
    """Leave-one-out per-task SFT records over the augmented train demonstrations."""
    records = []
    for aug in augmentations:
        aug_pairs = [(aug.forward(i), aug.forward(o)) for i, o in _train_pairs(task)]
        if not aug_pairs:
            continue
        for held in range(len(aug_pairs)):
            demos = [pair for index, pair in enumerate(aug_pairs) if index != held]
            if not demos:  # single-pair task: show the pair as its own demonstration
                demos = [aug_pairs[held]]
            query_input, query_output = aug_pairs[held]
            records.append(
                {
                    "prompt": _build_prompt_pairs(demos, query_input),
                    "completion": _grid_to_text(query_output),
                }
            )
    return records


def _inference_prompts(task, test_input, augmentations):
    """Build one decode prompt per augmentation for a single test input."""
    prompts = []
    for aug in augmentations:
        aug_pairs = [(aug.forward(i), aug.forward(o)) for i, o in _train_pairs(task)]
        aug_input = aug.forward(test_input)
        prompts.append((aug, _build_prompt_pairs(aug_pairs, aug_input)))
    return prompts


def _vote(grids):
    """Majority vote over candidate grids; earliest candidate breaks ties.

    ``None`` entries (decode failures) are ignored.  Returns ``None`` only when
    every candidate failed to decode.
    """
    counts = {}
    first_seen = {}
    for index, grid in enumerate(grids):
        if grid is None:
            continue
        counts[grid] = counts.get(grid, 0) + 1
        first_seen.setdefault(grid, index)
    if not counts:
        return None
    return max(counts, key=lambda key: (counts[key], -first_seen[key]))


def _to_lists(grid):
    """Convert a tuple-of-tuples grid back to the JSON list-of-lists form."""
    return [list(row) for row in grid]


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


# --------------------------------------------------------------------------- #
# Per-task LoRA TTT engine (GPU-gated, safe-fallback) + prompt-only solver.     #
# --------------------------------------------------------------------------- #
def _env_int(name, default):
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name, default):
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


class _TttConfig:
    """Per-task TTT budget, environment-controlled with calibrated defaults.

    SOT-2432 calibrated these defaults for the selected compute-optimal tier
    (Qwen3-4B class) so 240 tasks fit the Kaggle L4x4 / 12h budget with margin;
    see ``docs/ai/ttt-compute-budget.{md,json}``.  ``eval/ttt_agent.py``'s
    ``TttConfig`` mirrors the same budget knobs for the offline screen/confirm eval.
    """

    def __init__(self):
        self.seed = _env_int("ARC_TTT_SEED", 0)
        self.lora_r = _env_int("ARC_TTT_LORA_R", 16)
        self.lr = _env_float("ARC_TTT_LR", 1e-4)
        self.ttt_steps = _env_int("ARC_TTT_STEPS", 24)
        self.batch_size = _env_int("ARC_TTT_BATCH", 1)
        self.num_train_aug = _env_int("ARC_TTT_TRAIN_AUG", 8)
        self.num_infer_aug = _env_int("ARC_TTT_INFER_AUG", 4)
        self.max_seq_len = _env_int("ARC_TTT_MAX_SEQ_LEN", 768)
        self.max_new_tokens = _env_int("ARC_TTT_MAX_NEW_TOKENS", 768)
        # Per-task wall-clock hard cap (seconds).  <=0 disables the timeout.  When
        # a task's TTT + decode overruns this budget the solver abandons attempt_1
        # and falls back to the identity floor, guaranteeing the whole 240-task run
        # finishes inside the Kaggle 12h wall even in the worst case.
        self.per_task_timeout = _env_float("ARC_TTT_TASK_TIMEOUT", 150.0)
        self.grad_checkpoint = os.environ.get("ARC_TTT_GRAD_CKPT", "1") not in (
            "0",
            "false",
            "no",
            "off",
            "",
        )


class _TttSolver:
    """Augment -> (per-task trained) decode -> parse -> invert -> vote per task.

    ``decode_for_task(task) -> generate(prompt) -> str`` yields the decoder for one
    task (the GPU engine trains a fresh per-task LoRA before returning it; tests
    inject a stub decoder to exercise the vote path without a GPU).  ``reset`` (when
    given) is called after each task to unload that task's adapter.  ``attempt_1``
    is the voted prediction; ``attempt_2`` is always the identity floor, so the
    pillar can only add solves above identity, never regress below it.

    A per-task wall-clock budget (``config.per_task_timeout``) bounds each task:
    the elapsed clock is measured from just before ``decode_for_task`` (so a slow
    per-task LoRA train counts against the budget too), and once the budget is
    exceeded the remaining decodes are skipped and ``attempt_1`` falls back to the
    identity floor.  ``time_fn`` is injectable so the timeout is deterministically
    testable without a real GPU.
    """

    def __init__(self, decode_for_task, reset=None, config=None, time_fn=None):
        self._decode_for_task = decode_for_task
        self._reset = reset
        self.config = config or _TttConfig()
        self._time_fn = time_fn or time.monotonic

    def solve(self, task):
        timeout = self.config.per_task_timeout
        start = self._time_fn()

        def over_budget():
            return timeout > 0 and (self._time_fn() - start) >= timeout

        generate = self._decode_for_task(task)
        infer_augs = _make_augmentations(
            self.config.num_infer_aug, seed=self.config.seed + 1
        )
        attempts = []
        for test in task["test"]:
            identity = test["input"]
            # If training (or an earlier test) already blew the per-task budget,
            # emit the identity floor without spending more decode time.
            if over_budget():
                attempts.append({"attempt_1": identity, "attempt_2": identity})
                continue
            candidates = []
            budget_hit = False
            for aug, prompt in _inference_prompts(task, identity, infer_augs):
                if over_budget():
                    budget_hit = True
                    break
                try:
                    completion = generate(prompt)
                except Exception:
                    completion = ""
                parsed = _text_to_grid(completion)
                candidates.append(aug.invert(parsed) if parsed is not None else None)
            # A task that ran out of budget mid-decode is abandoned to the identity
            # floor rather than voting on an incomplete candidate set.
            voted = None if budget_hit else _vote(candidates)
            if voted is None:
                attempts.append({"attempt_1": identity, "attempt_2": identity})
            else:
                attempts.append({"attempt_1": _to_lists(voted), "attempt_2": identity})
        if self._reset is not None:
            self._reset()
        return attempts


class _GpuTttEngine:
    """GPU half of the TTT recipe: fresh per-task LoRA over the offline base.

    Mirrors ``eval/ttt_agent.py``.  Any missing dependency / GPU / weights leaves
    ``ok`` false so ``_load_ttt_solver`` returns ``None`` and the kernel falls back
    to the identity floor.  Heavy imports (torch/transformers/peft) stay inside the
    methods so the module still loads (and stays identity) without them.
    """

    def __init__(self, base_dir, config):
        self.config = config
        self._torch = None
        self._tokenizer = None
        self._base = None
        self._model = None
        self.ok = False
        self._load(base_dir)

    def _load(self, base_dir):
        try:
            import torch  # type: ignore
            from transformers import (  # type: ignore
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except Exception:
            return
        try:
            if not torch.cuda.is_available():
                return
        except Exception:
            return
        try:
            torch.manual_seed(self.config.seed)
            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(
                base_dir, local_files_only=True
            )
            if self._tokenizer.pad_token_id is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            self._base = AutoModelForCausalLM.from_pretrained(
                base_dir,
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                device_map="cuda",
            )
            self.ok = True
        except Exception:
            self._base = None
            self._tokenizer = None

    # -- per-task LoRA training ------------------------------------------------
    def _encode(self, record):
        tok = self._tokenizer
        if hasattr(tok, "apply_chat_template") and tok.chat_template:
            prompt_text = tok.apply_chat_template(
                [{"role": "user", "content": record["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_text = record["prompt"]
        completion_text = record["completion"] + tok.eos_token
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        completion_ids = tok(completion_text, add_special_tokens=False)["input_ids"]
        max_len = self.config.max_seq_len
        input_ids = (prompt_ids + completion_ids)[:max_len]
        labels = ([-100] * len(prompt_ids) + completion_ids)[:max_len]
        return input_ids, labels

    def _collate(self, batch):
        torch = self._torch
        pad_id = self._tokenizer.pad_token_id
        width = max(len(ids) for ids, _ in batch)
        input_ids, labels, attention = [], [], []
        for ids, lab in batch:
            pad = width - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            labels.append(lab + [-100] * pad)
            attention.append([1] * len(ids) + [0] * pad)
        return (
            torch.tensor(input_ids),
            torch.tensor(labels),
            torch.tensor(attention),
        )

    def _train_on_task(self, task):
        """Attach a fresh LoRA adapter and fine-tune it on augmented train demos."""
        torch = self._torch
        from peft import LoraConfig, get_peft_model  # type: ignore

        train_augs = _make_augmentations(self.config.num_train_aug, seed=self.config.seed)
        records = _ttt_records(task, train_augs)
        encoded = [self._encode(r) for r in records]
        encoded = [e for e in encoded if any(v != -100 for v in e[1])]

        lora_cfg = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_r * 2,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(self._base, lora_cfg)
        if not encoded:
            return model  # nothing to train on; decode with the un-adapted base
        model.config.use_cache = False
        if self.config.grad_checkpoint:
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        model.train()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=self.config.lr
        )

        # Reserve most of the per-task budget for training but leave headroom for
        # decode, so training alone can never consume the whole per-task timeout
        # (the solver-level timeout then guards the decode phase).  <=0 disables.
        timeout = self.config.per_task_timeout
        train_deadline = (
            time.monotonic() + max(1.0, timeout * 0.6) if timeout > 0 else None
        )

        rng = torch.Generator().manual_seed(self.config.seed)
        step = 0
        while step < self.config.ttt_steps:
            order = torch.randperm(len(encoded), generator=rng).tolist()
            for start in range(0, len(order), self.config.batch_size):
                batch = [encoded[i] for i in order[start : start + self.config.batch_size]]
                input_ids, labels, attention = self._collate(batch)
                input_ids = input_ids.to(model.device)
                labels = labels.to(model.device)
                attention = attention.to(model.device)
                out = model(input_ids=input_ids, attention_mask=attention, labels=labels)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                optimizer.zero_grad()
                step += 1
                if step >= self.config.ttt_steps:
                    break
            if train_deadline is not None and time.monotonic() >= train_deadline:
                break  # per-task budget nearly spent; stop training, decode with what we have
        return model

    def _generate(self, model, prompt):
        torch = self._torch
        tok = self._tokenizer
        try:
            if hasattr(tok, "apply_chat_template") and tok.chat_template:
                text = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                text = prompt
            inputs = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=False,
                )
            generated = output[0][inputs["input_ids"].shape[1] :]
            return tok.decode(generated, skip_special_tokens=True)
        except Exception:
            return ""

    # -- solver protocol -------------------------------------------------------
    def decode_for_task(self, task):
        model = self._train_on_task(task)
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass
        model.config.use_cache = True
        model.eval()
        self._model = model

        def generate(prompt):
            return self._generate(model, prompt)

        return generate

    def reset(self):
        """Unload the per-task LoRA adapter, restoring the un-adapted base."""
        model = self._model
        if model is None:
            return
        try:
            self._base = model.unload()
        except Exception:
            self._base = getattr(model, "base_model", self._base)
        self._model = None
        gc.collect()
        try:
            self._torch.cuda.empty_cache()
        except Exception:
            pass


def _load_ttt_solver():
    """Return a per-task LoRA TTT ``_TttSolver``, or ``None`` if unavailable.

    Never raises: missing torch/transformers/peft, no GPU, or no offline base
    weights collapses to ``None`` so the caller falls back to the single-decode /
    identity path.  Honours ``ARC_DISABLE_LLM``.
    """
    if os.environ.get("ARC_DISABLE_LLM"):
        return None
    base_dir = next(iter(_model_dirs()), None)
    if base_dir is None:
        return None
    engine = _GpuTttEngine(base_dir, _TttConfig())
    if not engine.ok:
        return None
    return _TttSolver(engine.decode_for_task, reset=engine.reset, config=engine.config)


def _solve(task, generate=None, solver=None):
    if solver is not None:
        return solver.solve(task)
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


def build_submission(challenges, generate=_UNSET, solver=_UNSET):
    # Prefer the score-bearing per-task TTT solver; fall back to the SOT-2390
    # single-decode path; both degrade to the byte-identical identity champion
    # when no GPU / weights are available.  An explicit ``generate`` or ``solver``
    # (tests) overrides autoloading and is honoured verbatim.
    if solver is _UNSET:
        solver = _load_ttt_solver() if generate is _UNSET else None
    if generate is _UNSET:
        generate = None if solver is not None else _load_model()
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
        submission[task_id] = _solve(task, generate=generate, solver=solver)
    return submission


def main():
    solver = _load_ttt_solver()
    generate = None if solver is not None else _load_model()
    with open(_challenge_path(), encoding="utf-8") as challenge_file:
        challenges = json.load(challenge_file)
    output_path = os.environ.get("ARC_SUBMISSION_PATH", DEFAULT_OUTPUT_PATH)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as submission_file:
        json.dump(
            build_submission(challenges, generate=generate, solver=solver),
            submission_file,
            separators=(",", ":"),
        )
    if solver is not None:
        mode = "ttt"
    elif generate is not None:
        mode = "llm"
    else:
        mode = "identity"
    print(f"wrote {len(challenges)} tasks to {output_path} (mode={mode})")


if __name__ == "__main__":
    main()
