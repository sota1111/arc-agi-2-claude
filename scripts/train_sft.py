#!/usr/bin/env python3
"""Synthetic-ARC grid-tokenization SFT trainer (SOT-2392).

Fine-tunes an open-weight causal LM on the synthetic ARC corpus so it learns the
Kaggle kernel's grid I/O format and a vocabulary of canonical ARC transforms —
the "SFT base" the winning recipe test-time-trains on top of (SOT-2391).

Design notes
------------
* Heavy deps (torch/transformers/peft) are imported here, NOT in ``arc_agi`` or
  ``tests``, so the lint/typecheck/unit gates stay dependency-free and offline.
* Training uses the SAME chat-templated prompt the kernel emits at inference
  (``submission._build_prompt`` -> ``apply_chat_template``), with the prompt
  tokens masked so loss falls only on the target grid completion.
* The trained LoRA adapter is MERGED into the base and saved as a full model dir
  so ``submission._load_model`` (``AutoModelForCausalLM.from_pretrained(dir,
  local_files_only=True)``) can load it offline.  Upload that dir as a Kaggle
  dataset and add it to ``kernel-metadata.json`` ``model_sources`` — see
  ``docs/ai/synthetic-sft-base.md``.

Kaggle-scale run uses Qwen2.5-7B-Instruct (the kernel's ``model_sources`` tier,
L4x4/24GB).  The default here is Qwen2.5-0.5B-Instruct so the pipeline validates
end-to-end on a single 12-24GB GPU; ``--model`` swaps the tier.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Make ``arc_agi`` importable when run from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc_agi.sft import iter_sft_records  # noqa: E402
from arc_agi.synth import generate_corpus  # noqa: E402


def _templated_prompt(tokenizer, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def _encode(tokenizer, record, max_seq_len):
    """Return (input_ids, labels) with the prompt masked to -100."""

    prompt_text = _templated_prompt(tokenizer, record["prompt"])
    completion_text = record["completion"] + tokenizer.eos_token
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + completion_ids)[:max_seq_len]
    labels = ([-100] * len(prompt_ids) + completion_ids)[:max_seq_len]
    return input_ids, labels


def _collate(batch, pad_id):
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", required=True, help="output dir for the merged SFT base")
    parser.add_argument("--num-tasks", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--no-grad-checkpoint", action="store_true")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--full-finetune", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full epoch(s)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train_sft] device={device} model={args.model}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = list(iter_sft_records(generate_corpus(args.num_tasks, seed=args.seed)))
    encoded = [_encode(tokenizer, r, args.max_seq_len) for r in records]
    encoded = [e for e in encoded if any(v != -100 for v in e[1])]
    print(f"[train_sft] corpus tasks={args.num_tasks} sft_records={len(encoded)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    model.config.use_cache = False
    if not args.no_grad_checkpoint:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if not args.full_finetune:
        from peft import LoraConfig, get_peft_model

        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    pad_id = tokenizer.pad_token_id

    rng = torch.Generator().manual_seed(args.seed)
    step = 0
    for epoch in range(args.epochs):
        order = torch.randperm(len(encoded), generator=rng).tolist()
        for start in range(0, len(order), args.batch_size):
            batch = [encoded[i] for i in order[start : start + args.batch_size]]
            input_ids, labels, attention = _collate(batch, pad_id)
            input_ids, labels, attention = (
                input_ids.to(device),
                labels.to(device),
                attention.to(device),
            )
            out = model(input_ids=input_ids, attention_mask=attention, labels=labels)
            (out.loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                optimizer.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f"[train_sft] epoch={epoch} step={step} loss={out.loss.item():.4f}", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break

    print(f"[train_sft] trained steps={step}; merging + saving to {args.out}", flush=True)
    if not args.full_finetune:
        model = model.merge_and_unload()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"[train_sft] DONE saved merged SFT base to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
