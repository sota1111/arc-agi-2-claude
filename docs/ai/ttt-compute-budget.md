# TTT compute-budget calibration — compute-optimal 4B tier for L4x4 / 12h / 240 tasks

**Issue:** SOT-2432 (child of SOT-2429; prereq SOT-2431 integrated the per-task LoRA TTT
pillar into `kaggle/kernel/submission.py`).
**Deliverable:** select the compute-optimal open-weight tier and calibrate the TTT/decode
budget so 240 tasks fit the Kaggle ARC-Prize-2026 runtime with margin. **No submission**
(the parent SOT-2429 owns submission); **champion = identity, unchanged**.

## Kaggle constraint
`L4 x4`, `12h` wall-clock, **240 tasks** (120 semi-private + 120 private). A uniform split
is **180 s/task**. `enable_internet=false` ⇒ the model must ship as an offline
`model_sources` entry.

## Selected tier — Qwen3-4B (Apache-2.0)

`model_sources: qwen-lm/qwen-3/transformers/4b`

| Criterion | Qwen3-4B | prior Qwen2.5-7B |
| --- | --- | --- |
| ARC-Prize-2025 evidence | **NVARC winner = 4B** fine-tuned + TTT + synthetic, private 24% @ ~$0.20/task under tight compute | 7B not compute-optimal for L4x4/12h |
| License | **Apache-2.0** (commercially permissive) | Apache-2.0 |
| bf16 size | **≈8 GB** | ≈14 GB |
| Loads on 12 GB dev GPU (child-3) | **yes** — real local screen/confirm possible | no |

**Why 4B, not 7B:** the ARC Prize 2025 winner (NVARC, Sorokin & Puget, NVIDIA KGM) reached
private **24%** with a fine-tuned **4B** + test-time training + synthetic data at ~$0.20/task
under exactly this tight-compute regime. 4B also fits the 12 GB dev GPU in bf16 (~8 GB), so
child-3 (SOT-2433) can take a **real** local score; 7B (~14 GB bf16) cannot load on the dev GPU
(this was SOT-2391's 0.5B-proxy "wall = scale" limitation).

**Fallbacks:** `unsloth/gemma-3-4b-it` (Gemma license; cached locally) if the Qwen3-4B Kaggle
slug is unavailable; `Qwen2.5-3B` (Qwen Research License, non-commercial — less preferred).
Child-3 must **confirm the exact Kaggle variation slug** at load time —
`qwen-lm/qwen-3/transformers/4b` is best-effort from the Kaggle Models handle convention
(the account `qwen-lm/qwen-3` is confirmed; the framework/variation suffix is not machine-verified).

## Calibrated budget (defaults in `_TttConfig` / `eval/ttt_agent.py`)

| Knob | Env var | SOT-2431 default | **SOT-2432** | Rationale |
| --- | --- | --- | --- | --- |
| TTT steps | `ARC_TTT_STEPS` | 32 | **24** | diminishing returns past ~20-40 per-task LoRA steps; cheaper train |
| train augs | `ARC_TTT_TRAIN_AUG` | 8 | **8** | dataset variety; does not multiply decode cost |
| infer augs | `ARC_TTT_INFER_AUG` | 6 | **4** | dominant decode multiplier; majority vote still robust at 4 |
| max new tokens | `ARC_TTT_MAX_NEW_TOKENS` | 640 | **768** | covers larger legitimate grids; timeout bounds pathological decodes |
| **per-task timeout** | `ARC_TTT_TASK_TIMEOUT` | — (new) | **150 s** | hard wall-clock cap ⇒ over-budget task abandons `attempt_1` → identity |

The engine additionally caps *training* at `0.6 × timeout` (`_GpuTttEngine._train_on_task`
breaks the step loop at the deadline) so training alone can never eat the whole per-task budget,
leaving headroom for decode.

## Measurement (real GPU) + extrapolation

**Measured** (drove the actual kernel `_GpuTttEngine`/`_TttSolver` over real synthetic ARC
tasks; RTX 3080 Ti 12 GB, `Qwen2.5-0.5B-Instruct` bf16 — the largest fully-offline-cached proxy,
same proxy family as SOT-2391):

- per-step train **≈0.075 s/step** (0.0769 @ steps=32, 0.0721 @ steps=24 — compute-bound, stable).
- per-decode wall-clock **0.74–4.04 s** across runs — **dominated by tokens emitted before EOS,
  not by params**: an under-trained per-task adapter rambles to the `max_new_tokens` cap. *This
  variance is the empirical justification for both the token cap and the per-task timeout.*

**Extrapolation to Qwen3-4B on L4** (params 4B/0.5B ≈ 8.2×; L4 compute ≈ 1.3× the 3080 Ti,
conservative; decode anchored to published ~35 tok/s for a 4B bf16 model on L4 — the 0.5B decode
rate is overhead-dominated and not a clean bandwidth proxy):

| Phase | Estimate (per task) |
| --- | --- |
| Train (24 steps × ~0.80 s) | **~20 s** |
| Decode typical (out 120-260 tok @ 35 tok/s × 4 augs) | **~14-30 s** |
| Decode worst (cap 768 tok × 4 augs) | ~88 s |
| **Per-task typical** | **~34-50 s** |
| Per-task worst (no timeout) | ~108 s |
| Per-task **hard cap** | **150 s** |

**240-task budget on a single GPU (conservative sequential):**

| Scenario | Total | vs 12 h |
| --- | --- | --- |
| Typical (~45 s/task) | **~3.0 h** | 25% of budget |
| Worst realistic (~108 s/task) | ~7.2 h | 60% |
| **Absolute worst — every task times out at 150 s** | 240 × 150 = 36000 s = **10.0 h** | **< 12 h (≥ 2 h margin)** |

**Guarantee:** even if *every* task hits the 150 s timeout, the run finishes in **10 h** on a
single GPU, leaving ≥ 2 h for model load (~2-4 min), I/O and warm-up. `L4x4` gives up to **4×**
additional headroom if tasks are sharded across the 4 GPUs (future optimization; not required to
fit the budget). NVARC's 4B+TTT at ~3 min/task ($0.20/task) corroborates feasibility.

## Identity-floor safety
`attempt_2` is always the identity prediction; on a per-task timeout `attempt_1` also falls back
to identity. The pillar can therefore only *add* solves above identity, never regress below the
incumbent champion (`registry.json` `champion=identity`, public 0/120). Proven deterministically
(fake clock, no GPU) by `tests/test_ttt_kernel_sync.py::SolverTimeoutTests`.
