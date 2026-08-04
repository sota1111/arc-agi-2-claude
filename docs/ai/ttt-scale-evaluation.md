# TTT scale evaluation — integrated 4B-tier per-task LoRA TTT vs identity (screen→confirm gate)

**Issue:** SOT-2433 (child-3 of SOT-2429; prereqs SOT-2431 integrated the TTT pillar into
`kaggle/kernel/submission.py`, SOT-2432 selected the Qwen3-4B tier + calibrated the L4x4/12h/240-task
budget). **Cycle 3, SCALE rung — the正念場.** **Result: non-promotion (0/120 == identity).**
**Champion = identity, unchanged. No Kaggle submission** (submission is owned by parent SOT-2429).

## What was tested

Load the compute-optimal open-weight tier selected in SOT-2432 — **Qwen3-4B-Instruct** (Apache-2.0,
`Qwen3ForCausalLM`, bf16 ≈8 GB, offline at `/home/vscode/.arc-models/qwen3-4b`) — and score the
integrated per-task LoRA TTT kernel through the **submission-identical decode path** against the
**ARC-AGI-2 public-evaluation split** (pin `f3283f727488ad98fe575ea6a5ac981e4a188e49`, 120 tasks /
167 test inputs), using the SOT-2432-calibrated budget, under the shared
**screen→confirm-vs-identity** promotion gate (same gate every child in this cycle uses).

The 4B tier is the crux of the SCALE hypothesis: SOT-2391 ran the *identical* per-task LoRA TTT recipe
on a **0.5B** proxy and scored **0/120**, concluding the remaining wall was **model scale**, not a
missing mechanism. This run raises the scale ~8× on a real GPU to test that conclusion directly (7B
could not load on the 12 GB dev GPU; 4B ≈8 GB bf16 can — the whole reason 4B was chosen in SOT-2432).

## Result

| Stage | Candidate (4B TTT) | Identity | Outcome |
| --- | --- | --- | --- |
| Screen (20) | **0/20** | 0/20 | tie → proceed to confirm |
| Confirm (120) | **0/120** | 0/120 | Wilson LB **0.0** |

**Gate: NOT passed** — `candidate confirm Wilson lower bound does not exceed identity accuracy`.

- **Real GPU end-to-end run** (not a stub): `mode=ttt`, base = Qwen3-4B, RTX 3080 Ti 12 GB, bf16,
  greedy decode. **Elapsed 8292.2 s (~138 min)** for the 120-task confirm cohort.
- **Budget (SOT-2432):** `ttt_steps=24, num_train_aug=8, num_infer_aug=4, lora_r=16, lr=1e-4,`
  `max_new_tokens=768, max_seq_len=768, seed=0`.
- **Decode path = submission-identical:** dihedral-8 + colour augmentation prompts
  (`arc_agi.ttt.inference_prompts`), the exact Kaggle parser (`submission._text_to_grid`),
  augmentation inversion + majority `vote`; `attempt_1` = voted grid, `attempt_2` = identity floor
  (the mechanism can only *add* solves above identity, never regress below it).

Raw run output: `docs/ai/ttt-scale-evaluation.raw.json`; curated result:
`docs/ai/ttt-scale-evaluation.json`.

## Interpretation

Scaling the base tier from 0.5B (SOT-2391) to 4B (~8× params) with the identical integrated per-task
LoRA TTT pillar and submission-identical decode **still yields 0/120 == identity**. The mechanism
(SOT-2431) is proven to run end-to-end at 4B, but a **plain 4B instruct base + per-task LoRA TTT does
not cross the ARC-AGI-2 train→eval generalization wall** at the offline compute budget available.

This is **sign-stable** with every prior weight-bearing and rule-based rung:

- cycle-1 DSL: SOT-2350 / SOT-2351 / SOT-2352 — 0/120;
- failed-in-aimo GPU-weights port — non-portable, 0-contribution;
- SFT-base-alone SOT-2392 — 0/120;
- 0.5B per-task TTT SOT-2391 — 0/120;
- **4B per-task TTT SOT-2433 — 0/120 (this run).**

**Why 4B is not enough:** the SOT-2432 tier rationale anchored the *feasibility* of a real 4B local
score on the NVARC ARC-Prize-2025 winner (private 24% on ARC-AGI-**1**). But that result used a **4B
fine-tuned on large synthetic ARC corpora** (the SFT pillar) *plus* TTT — not a plain instruct base.
Here the base is raw `Qwen3-4B-Instruct` (no ARC SFT — the SOT-2392 SFT pipeline only produced a 0.5B
proxy base), so the per-task LoRA adapter must bridge the entire ARC-AGI-2 generalization gap from an
un-specialized base in a few dozen steps, which it does not. **The binding constraint at this budget is
the ARC-specialized *base* (large synthetic-ARC SFT at the 4B tier), not the TTT mechanism nor a
further scale bump within loadable tiers.**

## Decision

- **Non-promotion.** `registry.json` champion stays `identity` (untouched). No solver/kernel change was
  made on this branch (the TTT kernel + eval harness were merged in SOT-2431/SOT-2432), so there is
  **nothing to revert**; `docs/ai/ttt-scale-evaluation.*` + the ledger entry are retained.
- **No Kaggle submission** (owned by parent SOT-2429; the shared ARC daily slot is not spent on a
  0/120-EV artifact).

## Next rung (for the parent SOT-2429 to weigh)

The mechanism ladder (DSL → SFT-base → per-task TTT → 4B scale) is now empirically walked and all rungs
are 0/120. The remaining un-tried lever inside the winning recipe is a **large synthetic-ARC SFT of the
4B base itself** (the pillar SOT-2392 only prototyped at 0.5B) before per-task TTT — i.e. the base must
be ARC-specialized, not a raw instruct model. That is a substantially heavier training rung (multi-hour
4B SFT on a large synthetic corpus) and an **external-knowledge / data-scale** escalation, not a local
tuning tweak. If the parent judges that rung out of the current offline-compute envelope, the escalation
ladder for this competition is effectively exhausted and `mode: maintain` becomes the correct call —
but that mode decision belongs to the parent aggregation (SOT-2429), not this leaf child.
