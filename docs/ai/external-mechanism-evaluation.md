# SOT-2352 external-mechanism port evaluation

**Result: non-promotion (champion stays `identity`; no Kaggle submission).**

This cycle (arc-agi-2-claude, parent SOT-2348, child-3) is the **external-knowledge**
rung of the escalation ladder. SOT-2350 diagnosed the champion's 0/120 evaluation
score as a *pure coverage gap*; SOT-2351 added an object/neighbourhood-rewrite
primitive that raised eval `train_fit` 0→4 but stayed 0/120 because exact windowed
lookup tables **overfit**. Per the SOT-2351 next-rung note, this cycle imports a
*more general* proven mechanism (parametric structural DSL, not memorised tables)
and combines it with test-time augmentation voting to directly attack that
overfitting. It was measured under the screen→confirm-vs-identity gate, did not beat
identity across three augmentation-subset variants, and is therefore reverted with
this evidence retained.

Dataset: [`arcprize/ARC-AGI-2`](https://github.com/arcprize/ARC-AGI-2) at
`f3283f727488ad98fe575ea6a5ac981e4a188e49` (120 eval / 1000 train tasks).

## Mechanism ported (with sources)

Two proven ARC-AGI mechanisms, both **re-implemented from scratch** in
exec-compatible pure Python (no I/O, globals, `__file__`/cwd assumptions, network,
or third-party deps):

1. **Diverse-primitive DSL + bounded compositional search.**
   Source: **Icecuber (Johan Sokrates Wind), 1st place of the 2020 ARC Kaggle
   challenge** — the public winning solution stacked ~140 grid transforms under a
   depth-limited search. Re-implemented here as a library of *parametric,
   generalising* structural transforms (D4 geometry + learned colour map, crop,
   scale/tile/downscale, D4 mirror/fractal block layouts, symmetry-repair,
   periodic-tiling completion, panel algebra, connected-component ops, constant
   output), enumerated and filtered to the programs consistent with **every** train
   pair, then optionally composed to depth-2 under a signature-pruned beam.
   Unlike SOT-2351's exact windowed lookup tables, a program is a **structural rule
   that generalises by construction**, not a memorised cell table.
   Module: `arc_agi/ensemble.py` (`synthesize`).

2. **Test-time augmentation + voting (weightless TTT).**
   Source: **MindsAI-style test-time-adaptation / augmentation-voting ensembles**
   (the public ARC-AGI-1 leaderboard approach). The whole synthesis is re-run under
   a D4 + colour-permutation augmentation set; each augmentation votes on the test
   prediction mapped back through its inverse, and the majority grid wins. A program
   that only fits the raw orientation — the SOT-2351 overfitting failure mode — is
   outvoted by augmentation-invariant structure. This is genuine per-task adaptation
   at test time and needs **no trained weights**, so it runs inside Kaggle's offline
   exec sandbox.
   Module: `arc_agi/ensemble.py` (`predict`, `_augmentations`).

The module is deterministic; `variant` selects a different augmentation subset (the
deterministic analogue of a seed) so the promotion decision's sign-stability can be
confirmed. Adapter: `agents/ensemble_agent.py`; gate driver: `eval/run_external.py`;
tests: `tests/test_ensemble.py` (9 tests, all pass).

## Evaluation-cohort gate (promotion gate)

```bash
python3 -m eval.run_external <ARC-AGI-2>/data/evaluation \
    --screen-size 20 --confirm-size 120 --variant {0,1,2}
```

| variant | screen cand/id | confirm cand/id | tasks | Wilson LB | passed |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 0 | 0 / 0 | 0 / 0 | 120 | 0.0 | **false** |
| 1 | 0 / 0 | 0 / 0 | 120 | 0.0 | **false** |
| 2 | 0 / 0 | 0 / 0 | 120 | 0.0 | **false** |

**passed: `false` (sign-stable across all three variants)** — "candidate confirm
Wilson lower bound does not exceed identity accuracy." The candidate solves **0/120**
evaluation tasks under every augmentation subset, so it cannot strictly exceed
identity (the ≥1-eval-task promotion condition fails). Changing the augmentation
subset never flips the sign.

## Training-cohort evidence (NOT the gate)

```bash
python3 -m eval.run_external <ARC-AGI-2>/data/training \
    --screen-size 20 --confirm-size 200 --variant 0
```

| stage | candidate | identity | tasks | Wilson LB | passed |
| --- | ---: | ---: | ---: | ---: | :---: |
| screen | 1 | 0 | 20 | — | — |
| confirm | **7** | 0 | 200 | 0.017 | **true** |

On the first 200 **training** tasks the candidate passes: it solves **7** end-to-end
versus identity's 0 (e.g. `00576224`, `0d3d703e`, `1cf80156`, `1f85a75f`), all
classic structural-DSL families. The mechanism therefore genuinely **works** — it is
not a no-op and generalises within the training distribution — yet the *same solver*
scores 0/120 on evaluation.

## Decision

Non-promotion. The 7-vs-0 training win collapsing to a 0-vs-0 evaluation tie is the
canonical ARC-AGI-2 **train→eval generalization gap**, now reproduced with a
substantially *more general* mechanism than SOT-2351's exact tables: even a
parametric structural DSL + test-time augmentation voting — the pure-search /
augmentation branch of the state-of-the-art — does not reach the ARC-AGI-2
evaluation split, which is deliberately constructed to resist compositional program
search. Per the acceptance contract the mechanism code
(`arc_agi/ensemble.py`, `agents/ensemble_agent.py`, `eval/run_external.py`,
`tests/test_ensemble.py`) is **reverted**; this document and the ledger entry are the
retained evidence. Champion remains `identity`; `registry.json` is unchanged; no
Kaggle submission was made.

**Next rung (escalation ladder).** This closes the pure-Python program-synthesis +
test-time-augmentation branch for this competition. The only unexhausted rung is a
**weight-bearing** test-time-training / LLM-guided-induction mechanism (a fine-tuned
model whose weights are imported as a Kaggle dataset and run under offline
exec-compatible inference), which is a materially larger port than the deterministic
mechanisms tried in cycle-1 children 1–3. Recommend the parent SOT-2348 either
advance to that rung in a later cycle or, if no compute budget exists for a
weight-bearing offline port, set the target to `maintain` and reallocate cron slots
to competitions with live headroom.
