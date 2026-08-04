# Offline GPU / open-weight LLM foundation (SOT-2390)

Foundation for the **weight-bearing rung** of the cycle-2 escalation ladder
(per-task LoRA test-time training — SOT-2391, synthetic-grid SFT — SOT-2392).
Both children are `blockedBy` this Issue and start once this base lands.

This Issue is **infrastructure only**: it does not target a score improvement and
makes **no Kaggle submission** (submission stays with the parent SOT-2388 resume
run). Its sole deliverable is: *the champion kernel can enable GPU, bundle an
offline open-weight LLM, load it exec-compatibly, decode one task, and — when no
model/GPU is present — remain byte-identical to the identity champion*.

## Why the previous "GPU weights = non-portable" verdict is retired

Cycle-1 (SOT-2348) and the earlier `failed-in-aimo` port concluded GPU weights
were non-portable. That verdict was made under `enable_gpu=false` /
`model_sources=[]` — the kernel literally could not load weights. This Issue
removes that premise: the kernel now enables GPU and stages the model offline as a
Kaggle `model_sources` entry, which is exactly how the ARC Prize 2025 winners
(NVARC / Architects, ARC-AGI-2 private ~24 %) shipped Qwen-class weights.

## Model selection

| Field | Choice | Rationale |
| --- | --- | --- |
| Model | **Qwen2.5-7B-Instruct** | Qwen2.5 is the base family the 2025 ARC winners fine-tuned; strong grid/JSON following; per-task LoRA-friendly. |
| Kaggle source | `qwen-lm/qwen2.5/transformers/7b-instruct` | Official Kaggle Models mirror, attachable offline via `model_sources`. |
| License | **Apache-2.0** | Qwen2.5 0.5B/1.5B/**7B**/14B/32B are Apache-2.0 (commercial use permitted). Note: the 3B and 72B variants use the non-Apache Qwen license, so 7B is the largest Apache-2.0 tier that still fits an L4. |
| Size (bf16) | ~15 GB | Fits a single L4 (24 GB) with room for a per-task LoRA + KV cache; leaves 3 of the 4 L4s free for augmentation/voting parallelism. |
| Hardware budget | Kaggle **L4 × 4 / 12 h**, offline | 7B bf16 greedy decode of ~120 eval tasks is comfortably inside 12 h; 4 GPUs allow data-parallel TTT across tasks. |
| Internet | disabled (`enable_internet=false`) | All weights are staged read-only under `/kaggle/input`; `local_files_only=True` on load. |

Escalation choices considered and deferred:
* **Qwen2.5-3B** — smaller/cheaper but *non-Apache* (Qwen license) → rejected to
  keep the base permissive.
* **Qwen2.5-14B/32B** — Apache-2.0 but heavier; 14B bf16 (~28 GB) needs sharding
  across two L4s and shrinks the per-task TTT budget. Revisit only if 7B saturates.
* **Qwen3-4B** — the actual 2025-winner base, but the Kaggle mirror/licensing was
  less settled at authoring time; 7B-Instruct is the safe, Apache-2.0 starting
  point. Swapping the `model_sources` slug is the only change needed to trial it.

## Kernel changes

* `kaggle/kernel/kernel-metadata.json` — `enable_gpu: true`, `model_sources:
  ["qwen-lm/qwen2.5/transformers/7b-instruct"]`, `enable_internet` stays `false`.
* `kaggle/kernel/submission.py` (the uploaded `code_file`; self-contained because
  Kaggle executes only this file, offline, cwd-independent, no repo import):
  * `_load_model()` — import-guarded (`torch`/`transformers`), GPU-gated
    (`torch.cuda.is_available()`), searches `/kaggle/input/**/config.json` for the
    weights, loads bf16 `device_map="auto"`, returns a `generate(prompt) -> str`
    callable. **Any** failure (no deps, no GPU, no weights, load error) returns
    `None`. `ARC_DISABLE_LLM=1` forces `None`; `ARC_LLM_MODEL_DIR` overrides the
    search (tests / manual runs).
  * `_grid_to_text` / `_text_to_grid` — minimal, deterministic grid↔token I/O;
    the decoder tolerates markdown fences/prose, keeps the last consistent digit
    block, and rejects ragged/oversized/invalid grids.
  * `_solve(task, generate)` — `attempt_1` = decoded grid when valid, else
    identity; **`attempt_2` is always identity**, preserving the identity floor
    even when the model guesses wrong.

## Identity non-regression (safety invariant)

In every environment we can verify here — and in any GPU-less Kaggle run — no
model loads, so the kernel emits **byte-identical identity output** (input in both
attempts), exactly matching the incumbent champion (registry `champion=identity`,
public 0/120). Verified by `tests/test_offline_llm_loader.py`:
exec-compatible simulation (no `__file__`, unstable cwd, `exec(compile(...))`) →
identity submission; `_load_model()` → `None` without a GPU; stub-`generate`
injection proves the decode plumbing assembles a valid submission with the model
grid in `attempt_1` and identity in `attempt_2`; malformed/oversized model output
falls back to identity.

## What is intentionally NOT here

No TTT, no LoRA, no synthetic SFT, no voting, no constrained grid-token decoding —
those are SOT-2391 / SOT-2392. This Issue proves only that a model *can be read
and can decode one task into a valid `submission.json`*, with the identity floor
never broken. **No Kaggle submission is made from this Issue.**
