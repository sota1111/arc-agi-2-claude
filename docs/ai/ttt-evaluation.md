# Per-task LoRA test-time-training evaluation (SOT-2391)

Cycle-2 child-2 of [arc-agi-2-claude] SOT-2388. Ports the **score-bearing pillar**
of the ARC-Prize-2025 winning recipe — *per-task* test-time training (TTT) — on top
of the offline GPU loader (SOT-2390, PR #19) and the synthetic-ARC SFT base
(SOT-2392, PR #20), then runs the strict screen→confirm-vs-identity promotion gate
on the ARC-AGI-2 public evaluation split.

## Result: non-promotion (0/120 == identity)

Real end-to-end GPU run (not a stub), `arcprize/ARC-AGI-2` pin
`f3283f727488ad98fe575ea6a5ac981e4a188e49`, split `evaluation` (120 tasks):

| stage | candidate (TTT) | identity | outcome |
| --- | --- | --- | --- |
| screen (20) | 0/20 | 0/20 | tie → proceed to confirm |
| confirm (120) | **0/120** | 0/120 | Wilson LB 0.0 → **REJECT** |

Machine-readable: [`ttt-evaluation.json`](./ttt-evaluation.json). Wall-clock 7 780 s
(~130 min) for the full per-task-trained 120-task run on a single 12 GB GPU
(RTX 3080 Ti). Config: SFT base `Qwen2.5-0.5B-Instruct` proxy (SOT-2392 merged base),
`ttt_steps=32`, `num_train_aug=8`, `num_infer_aug=6`, `lora_r=16`, `lr=1e-4`,
`max_new_tokens=768`, greedy decode.

Per the acceptance gate (`candidate > identity(0/120)` promotes; a `0/120` tie does
not), this is a **non-promotion**: `registry.json` champion stays `identity`, and no
solver/kernel edit was made, so there is nothing to revert. The TTT pipeline is
retained as a validated, reusable, exec-compatible deliverable.

## What was built (retained deliverable)

| Component | File | Gated? |
| --- | --- | --- |
| TTT augmentation algebra (dihedral-8 + colour, exact inverses), leave-one-out records, voting | `arc_agi/ttt.py` | lint+typecheck+unit |
| Per-task LoRA TTT agent (fresh adapter per task → fine-tune → augmented decode → invert → vote) | `eval/ttt_agent.py` | runnable (heavy deps) |
| Screen→confirm-vs-identity gate runner | `eval/run_ttt.py` | runnable |
| Augmentation/round-trip/voting/exec-compat unit tests | `tests/test_ttt.py` | lint+typecheck+unit |

The full recipe is implemented and **exec-compatible**: prompts and completions are
built with `arc_agi.sft.build_prompt`/`grid_to_text`, which `tests/test_sft.py`
drift-guards to be byte-identical to the Kaggle kernel (`submission._build_prompt` /
`_grid_to_text`), and every decoded completion is parsed with the kernel's own
tolerant `submission._text_to_grid`. `attempt_2` is always the identity floor, so the
mechanism can only ever add solves above identity, never regress below it. A
GPU-free stub-generator test (`ExecCompatDecodeTests`) proves the augment → generate →
parse → invert → vote path recovers the true grid on a self-labelling transform.

### Recipe faithfully reproduced

1. **Per-task LoRA reset** — a fresh `get_peft_model` adapter is attached per task and
   `unload()`-ed afterwards, so each puzzle is adapted from the un-adapted SFT base.
2. **Demonstration augmentation** — the task's train pairs are expanded by the
   dihedral-8 grid symmetries × colour permutations, as leave-one-out
   `{prompt, completion}` records in the kernel's exact grid-token format.
3. **Short-step fine-tune** — LoRA fine-tuned for a few dozen steps per task.
4. **Constrained grid-token decode + augmentation voting** — each test input is
   decoded under several augmentations; completions are parsed only when they form a
   valid ARC grid (`_text_to_grid` enforces rectangularity, colours 0-9, ≤30×30), each
   candidate is inverse-mapped to the un-augmented frame, and a majority vote picks
   `attempt_1`.

## Interpretation — the wall is now scale, not the mechanism

Cycle-1 (SOT-2350/2351/2352) and the SFT-base-alone run (SOT-2392) concluded that the
pure-Python program-synthesis + augmentation-voting branch was exhausted and that the
**missing pillar was per-task test-time training**. This Issue closes that question
decisively: the pillar is now implemented, exec-compatible, and *runs* — and the full
`SFT base → per-task TTT → augmentation voting` recipe still lands **0/120 == identity**
on the ARC-AGI-2 evaluation split, sign-stable with every earlier candidate.

So the mechanism gap is closed and the evidence shifts. With TTT present and still at
0/120, the remaining gap at the **offline compute budget available here** is model
capacity: this run used the `Qwen2.5-0.5B-Instruct` proxy on a single 12 GB GPU, two
orders of magnitude below the ~7 B model on 4×L4 the NVARC/Architects recipe uses to
reach ARC-AGI-2 private 24 %. A 0.5 B model reading/writing 30×30 colour grids after a
few dozen LoRA steps does not acquire the abstraction the eval split demands.

**Next rung** = model scale on the weight-bearing rung: run the *same* TTT pipeline with
the `Qwen2.5-7B-Instruct` tier already wired into `kernel-metadata.json` `model_sources`
inside the Kaggle L4×4/24 GB environment (or a stronger offline SFT base), rather than
more local tuning at 0.5 B on a 12 GB dev GPU. This is an environment/scale rung, not a
new-mechanism rung — the mechanism is done and reusable.

## Reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -m eval.run_ttt <ARC-AGI-2>/data/evaluation \
    --base-dir <SFT_BASE_DIR> \
    --screen-size 20 --confirm-size 120 \
    --ttt-steps 32 --num-train-aug 8 --num-infer-aug 6 \
    --max-new-tokens 768 --out docs/ai/ttt-evaluation.json
```

No Kaggle submission is made from this Issue (submission is owned by the parent
SOT-2388 resume run); `registry.json` champion remains `identity`.
