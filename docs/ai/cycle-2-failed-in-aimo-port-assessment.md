# Cycle-2 — `failed-in-aimo` notebook port assessment (arc-agi-2-claude)

Reference: <https://www.kaggle.com/code/koushikrudra/failed-in-aimo>
Lineage: **claude** · champion: **identity** (unchanged) · Kaggle submission: **none this cycle**

## What the reference notebook actually is

`failed-in-aimo` is a **weight-bearing, GPU test-time-training (TTT) pipeline**:

- **Base solver** (`arc_solver.py`, `starter.py`): a fine-tuned **Qwen-family ~4B** model run with
  **unsloth** LoRA TTT, `mp.spawn` across **4× L4 GPUs**, plus a beam/augmentation decoder
  (`arc_decoder.py`, `score_full_probmul_3` / `score_kgmon` selection over many stochastic guesses).
- **Leg C pre-pass** (`arc_induction_v2.py`): a **Qwen2.5-Coder-7B** samples DSL programs, which are
  verified in a torch-free AST-whitelisted sandbox against **all** train pairs; verified outputs
  pre-empt `attempt_1` via a **monotonic two-attempt merge** (base candidate demoted to `attempt_2`).

Every score-bearing component is the **model weights**. The deterministic scaffolding (verification
sandbox, monotonic merge, guess-ranking selection) only *ranks/verifies* candidates that the LLM
produces — it generates nothing on its own.

## Why it does not port to the claude lineage

The claude Kaggle kernel is deliberately **offline, CPU, no imported weights**
(`kaggle/kernel/kernel-metadata.json`: `enable_gpu: false`, `enable_internet: false`,
`model_sources: []`). Running the notebook's mechanism would require enabling GPU, attaching multi-GB
fine-tuned weights as a dataset, and pulling in the torch/unsloth/transformers stack — i.e. replacing
the lineage's architecture, not improving it. Per the established lesson, a public notebook is only
portable when its score lives in **portable tape** (parameters/config a CPU solver can reuse), not in
**GPU weights**. Here the score lives entirely in the weights → **non-portable**.

The notebook's only *portable* residue — verified-induction DSL search with a monotonic two-attempt
merge — is **already implemented** in this repo (`main.py` `_solve`, `agents/rule_based.py`
`_select_programs`: train-consistent program search emitting two attempts).

## Fresh local reproduction (ARC-AGI-2 public evaluation split, 120 tasks)

Measured this cycle against `arcprize/ARC-AGI-2` `data/evaluation` (exact-grid match, either attempt):

| Solver | eval (public 120) | training split |
| --- | --- | --- |
| identity (champion) | **0/120** | — |
| `main.py` DSL two-attempt | **0/120** (attempt_1 exact hits 0/167 tests) | — |
| `agents.RuleBasedAgent` (full DSL + objects + panels + depth-2) | **0/120** | **10/200** |

`RuleBasedAgent` solves 10/200 training tasks — it is a **live, general** solver, not a no-op — yet it
lands on **0/120** eval. This reproduces the canonical ARC-AGI-2 train→eval generalization gap and the
cycle-1 conclusion (SOT-2348): the pure-Python program-synthesis + test-time-augmentation branch is
**exhausted** on the evaluation split. The notebook's portable residue offers nothing this branch does
not already have.

## Decision

- **Non-promotion.** No candidate beats identity on the evaluation cohort; champion stays **identity**.
- **No new artifact.** `main.py` is unchanged, so its fingerprint is identical to the 2026-07-29 /
  2026-07-26 public=0.00 submissions — resubmitting is a no-op.
- **No submission this cycle.** Independently, today's shared ARC daily cap (1/day, `alternate` mode)
  is already consumed by the **gpt** lineage (ref 55206361, 2026-08-03 08:00 UTC), so no submission
  slot remains today regardless.

## Next rung (unchanged from cycle-1)

The only unexhausted rung remains **weight-bearing** TTT / LLM-guided induction with fine-tuned weights
imported as an **offline Kaggle dataset** and exec-compatible CPU/GPU inference — a materially larger
port that changes the lineage's compute profile. The `failed-in-aimo` notebook is one concrete
instance of that rung, but it needs GPU + imported weights the current claude kernel forbids. Target
`mode` is left unchanged (ladder not fully exhausted).
