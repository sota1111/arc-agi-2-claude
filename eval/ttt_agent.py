"""Per-task LoRA test-time-training agent (SOT-2391), heavy-dep runnable.

This is the GPU half of the TTT recipe whose pure-Python algebra lives in
``arc_agi/ttt.py``.  For each ARC task it:

1. attaches a **fresh** LoRA adapter to the offline SFT base (reset per task);
2. fine-tunes it for a few steps on that task's train demonstrations, expanded by
   the dihedral-8 + colour augmentations (leave-one-out records from
   ``arc_agi.ttt.ttt_records``);
3. decodes each test input under several augmentations, parses each completion
   with the **exact Kaggle parser** (``submission._text_to_grid``), inverts the
   augmentation, and majority-votes the candidates;
4. unloads the adapter so the next task starts from the un-adapted base.

``attempt_1`` is the voted prediction (when any augmentation decoded a valid grid),
``attempt_2`` is always the identity floor — mirroring ``submission._solve`` so the
mechanism can only ever *add* solves above identity, never regress below it.  With
no GPU / no base dir it degrades to identity, so the gate records a tie rather than
crashing.  Heavy imports (torch/transformers/peft) stay out of ``arc_agi``/tests.
"""

from __future__ import annotations

import gc
import os
from typing import Sequence

from arc_agi.models import ArcTask, Grid
from arc_agi.ttt import (
    Augmentation,
    inference_prompts,
    make_augmentations,
    ttt_records,
    vote,
)
from eval.sft_agent import load_kernel


def _to_grid(rows) -> Grid:
    return tuple(tuple(int(v) for v in row) for row in rows)


class TttConfig:
    def __init__(
        self,
        *,
        lora_r: int = 16,
        lr: float = 1e-4,
        ttt_steps: int = 32,
        batch_size: int = 1,
        num_train_aug: int = 8,
        num_infer_aug: int = 6,
        max_seq_len: int = 768,
        max_new_tokens: int = 640,
        grad_checkpoint: bool = True,
        seed: int = 0,
    ) -> None:
        self.lora_r = lora_r
        self.lr = lr
        self.ttt_steps = ttt_steps
        self.batch_size = batch_size
        self.num_train_aug = num_train_aug
        self.num_infer_aug = num_infer_aug
        self.max_seq_len = max_seq_len
        self.max_new_tokens = max_new_tokens
        self.grad_checkpoint = grad_checkpoint
        self.seed = seed


class TttAgent:
    """Agent implementing per-task LoRA TTT over the offline SFT base.

    ``base_dir`` is the merged SFT-base model directory (SOT-2392 output) or any
    HF causal-LM dir.  ``None`` (or an unavailable GPU) makes the agent
    byte-identical to identity so the screen->confirm gate degrades to a tie.
    """

    def __init__(self, base_dir: str | None, config: TttConfig | None = None, kernel=None) -> None:
        self.config = config or TttConfig()
        self._kernel = kernel or load_kernel()
        self._cache: dict[str, tuple] = {}
        self._enabled = False
        self._base = None
        self._tokenizer = None
        if base_dir and not os.environ.get("ARC_DISABLE_LLM"):
            self._try_load(base_dir)

    # -- loading ---------------------------------------------------------------
    def _try_load(self, base_dir: str) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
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
            self._tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
            if self._tokenizer.pad_token_id is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            self._base = AutoModelForCausalLM.from_pretrained(
                base_dir,
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                device_map="cuda",
            )
            self._enabled = True
        except Exception:
            self._base = None
            self._tokenizer = None

    # -- per-task LoRA training ------------------------------------------------
    def _encode(self, record: dict[str, str]):
        tok = self._tokenizer
        assert tok is not None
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

    def _train_on_task(self, task: ArcTask):
        """Attach a fresh LoRA adapter and fine-tune it on augmented train demos.

        Returns the peft-wrapped model to decode with (and later unload).
        """

        torch = self._torch
        from peft import LoraConfig, get_peft_model

        train_augs = make_augmentations(self.config.num_train_aug, seed=self.config.seed)
        records = ttt_records(task, train_augs)
        encoded = [self._encode(r) for r in records]
        encoded = [e for e in encoded if any(v != -100 for v in e[1])]

        lora_cfg = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_r * 2,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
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
        return model

    def _generate(self, model, prompt: str) -> str:
        torch = self._torch
        tok = self._tokenizer
        assert tok is not None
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

    def _reset(self, model) -> None:
        """Unload the per-task LoRA adapter, restoring the un-adapted base."""

        try:
            self._base = model.unload()
        except Exception:
            # As a fallback keep whatever base we have; a fresh get_peft_model next
            # task re-initialises the adapter regardless.
            self._base = getattr(model, "base_model", self._base)
        gc.collect()
        try:
            self._torch.cuda.empty_cache()
        except Exception:
            pass

    # -- Agent protocol --------------------------------------------------------
    def solve(self, task: ArcTask) -> Sequence[Sequence[Grid]]:
        if task.task_id in self._cache:
            return self._cache[task.task_id]
        if not self._enabled:
            result = tuple((_to_grid(ex.input),) for ex in task.test)
            self._cache[task.task_id] = result
            return result

        model = self._train_on_task(task)
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass
        model.config.use_cache = True
        model.eval()
        infer_augs = make_augmentations(self.config.num_infer_aug, seed=self.config.seed + 1)

        attempts: list[tuple[Grid, ...]] = []
        for example in task.test:
            candidates: list[Grid | None] = []
            for aug, prompt in inference_prompts(task, example.input, infer_augs):
                completion = self._generate(model, prompt)
                parsed = self._kernel._text_to_grid(completion)
                candidates.append(aug.invert(parsed) if parsed is not None else None)
            voted = vote(candidates)
            identity = _to_grid(example.input)
            if voted is None:
                attempts.append((identity,))
            else:
                attempts.append((_to_grid(voted), identity))

        self._reset(model)
        result = tuple(attempts)
        self._cache[task.task_id] = result
        return result
