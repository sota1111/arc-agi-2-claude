# Synthetic-ARC grid SFT base (SOT-2392)

Cycle-2 child-3 of [arc-agi-2-claude] SOT-2388. Builds the **second pillar** of the
ARC-Prize-2025 winning recipe — a *synthetic-data-driven SFT base* — on top of the
offline GPU LLM loader shipped by child-1 (SOT-2390, PR #19). Child-2 (SOT-2391,
per-task LoRA TTT) is the complementary test-time-adaptation pillar that rides on
this base.

## Why this rung

Cycle-1 (SOT-2350/2351/2352) and the failed-in-aimo assessment proved the
pure-Python program-synthesis branch is **exhausted** on the ARC-AGI-2 evaluation
split: every candidate hit `0/120 == identity` because a general solver overfits
train and does not transfer to the novel eval split. The only unexhausted rung is
**weight-bearing test-time training**, whose winning form is `synthetic-ARC SFT
base → per-task TTT`. A raw general LLM is weak at reading/writing colour grids, so
without a grid-tokenization SFT base the TTT front-stage has no foundation to adapt.

## Pipeline (all pure-Python except the trainer)

| Component | File | Gated? |
| --- | --- | --- |
| Synthetic ARC task generator | `arc_agi/synth.py` | lint+typecheck+unit |
| Grid-tokenization SFT corpus formatter | `arc_agi/sft.py` | lint+typecheck+unit |
| SFT trainer (LoRA→merged base) | `scripts/train_sft.py` | runnable (heavy deps) |
| SFT-base vs identity gate agent | `eval/sft_agent.py` | runnable |
| Screen→confirm gate runner | `eval/run_sft.py` | runnable |

### 1. Synthetic generator (`arc_agi/synth.py`)

Deterministic in a seed. Each task samples **one hidden transform** and applies it
to several random grids → train pairs (shared rule) + held-out test pairs with
*known* outputs. 15 canonical ARC transform families:

`flip_h, flip_v, rot90, rot180, rot270, transpose, tile_h, tile_v, tile_grid,
gravity_down` (static) and `color_perm, color_swap, translate_wrap, border, scale`
(parametric). `generate_corpus(n, seed=...)` is byte-reproducible.

### 2. Grid-tokenization SFT corpus (`arc_agi/sft.py`)

Emits `{"prompt", "completion"}` records whose prompt is **byte-identical** to the
kernel's `submission._build_prompt` and whose completion is the target grid in the
kernel's `submission._grid_to_text` format. `tests/test_sft.py` asserts this match
against the live kernel module (drift guard) and that every completion round-trips
through the kernel's tolerant `_text_to_grid` parser. This guarantees SFT-trained
weights are prompted at inference exactly as they were trained.

### 3. Trainer (`scripts/train_sft.py`)

LoRA SFT on the chat-templated prompt with the prompt tokens masked (loss only on
the grid completion), then **merge-and-unload** into a full model dir so
`submission._load_model` (`AutoModelForCausalLM.from_pretrained(dir,
local_files_only=True)`) loads it offline. Memory-tuned for a single 12–24 GB GPU:
`use_cache=False`, gradient checkpointing, grad-accum (the 151 k-vocab logits are
the memory hog).

```
python scripts/train_sft.py --model Qwen/Qwen2.5-7B-Instruct --out sft-base \
    --num-tasks 50000 --epochs 2        # Kaggle-scale (L4x4/24GB)
python scripts/train_sft.py --out sft-base-0.5b --num-tasks 5000 --epochs 2
    # local pipeline validation (Qwen2.5-0.5B-Instruct, fits one 12GB GPU)
```

## Offline weight packaging (Kaggle)

1. Train → merged model dir (`config.json` + tokenizer + safetensors).
2. Upload the dir as a **Kaggle dataset** (private, offline).
3. Add its slug to `kaggle/kernel/kernel-metadata.json` `model_sources`
   (`enable_internet=false` stays). The kernel already searches `/kaggle/input/**`
   for a `config.json` and loads it GPU-gated with an identity safe-fallback
   (SOT-2390). No kernel code change is needed to swap the base weights — only the
   `model_sources` entry.

The Kaggle-scale base is **Qwen2.5-7B-Instruct** (Apache-2.0, the largest tier
fitting a single L4 under L4×4/12 h). The local run uses **Qwen2.5-0.5B-Instruct**
(same family/template) purely to validate the pipeline end-to-end; the 0.5B result
is a **lower-bound proxy**, not the Kaggle artifact.

## Evaluation (screen→confirm vs identity)

Measured end-to-end (real weights, not a stub): a merged synthetic-SFT base was
trained (`scripts/train_sft.py`, Qwen2.5-0.5B-Instruct proxy, 3000 synthetic tasks
→ 2888 SFT records, 2 epochs LoRA r=16 merge-and-unload on a single 12 GB GPU) and
scored through the exact Kaggle decode path (`eval/sft_agent.py` → the kernel's
`_llm_attempt`/`_build_prompt`/`_text_to_grid`, greedy, `max_new_tokens=1024`).

### Real ARC-AGI-2 public-evaluation split (the promotion gate, pin `f3283f72…`)

Dataset: arcprize/ARC-AGI-2 `data/evaluation`, commit
`f3283f727488ad98fe575ea6a5ac981e4a188e49`, 120 tasks (167 test inputs).
Result (`docs/ai/synthetic-sft-base-evaluation.json`):

| Stage | candidate (SFT base) | identity | outcome |
| --- | --- | --- | --- |
| screen (20) | 0/20 | 0/20 | tie → proceed to confirm |
| confirm (120) | **0/120** (Wilson LB 0.0) | 0/120 | **not > identity → non-promotion** |

The SFT base's decoded grids never exactly match a held-out ARC-AGI-2 eval output,
so `attempt_1` (model) ties the `attempt_2` identity floor: candidate 0/120 ==
identity 0/120. Sign-stable with the whole cycle-1 lineage (SOT-2350/2351/2352) and
the failed-in-aimo assessment: the ARC-AGI-2 train→eval generalization wall is not
crossed by an SFT *base alone*.

### Why this is expected, and what it establishes

The ARC-Prize-2025 winning recipe is `synthetic-grid-SFT base → per-task LoRA TTT`.
This Issue delivers **only the first pillar**; the score-bearing adaptation is the
per-task test-time training of child-2 (SOT-2391). A base that has merely learned
the grid I/O format and a vocabulary of canonical transforms is not expected to
*solve* novel eval puzzles without that per-task adaptation — and it does not. The
value delivered here is the **validated, reusable SFT foundation** (generator →
byte-format-locked corpus → trainer → offline-loadable merged weights → gate)
that SOT-2391's TTT rides on, plus this honest measurement of the base's
stand-alone contribution (zero, as anticipated).

The 0.5B run is a **lower-bound pipeline proxy**; the Kaggle artifact tier is
Qwen2.5-7B-Instruct (§ "Offline weight packaging"). A larger base could raise the
number, but the mechanism gap (no per-task adaptation) is architectural, not scale,
so the base-alone rung stays non-promoting pending SOT-2391.

## Decision

**Non-promotion.** `registry.json` champion stays `identity` (unchanged; no
solver/kernel edit was made — the SFT pipeline is additive infrastructure, nothing
to revert). No Kaggle submission (submission is owned by the parent SOT-2388 resume
run). The reusable SFT pipeline + this eval record are retained; `experiment_ledger.jsonl`
gets the axis result. Next rung: SOT-2391 per-task LoRA TTT on top of this base.
