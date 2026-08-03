# Cycle 1 — Parent Aggregation & Submission Decision (SOT-2348)

Competition: `arc-prize-2026-arc-agi-2` · lineage: claude · champion: **identity**

## Children outcomes (all terminal Done)

| Child | Ladder rung | Result | Eval vs identity | Key evidence |
| --- | --- | --- | --- | --- |
| SOT-2350 | data/oracle diagnostic | inconclusive | 0/120 == 0/120 | PURE coverage gap: dsl_train_fit 0/120, 0 generalization gap. Families: same_shape_local_edit=80, size_change_novel=36, panel_subgrid=3, symmetry_completion=1. Bottleneck = primitive vocabulary, not composition depth. |
| SOT-2351 | architecture (depth-3 + object rewrite) | rejected | 0/120 == 0/120 | Raised eval dsl_train_fit 0→4/120 and train 60/1000 (lineage best), but end-to-end eval stayed 0. Exact windowed 3×3 tables overfit train, don't transfer to eval split. Reverted. |
| SOT-2352 | external knowledge (diverse-DSL ensemble + augmentation-voting TTT) | rejected | 0/120 == 0/120 | Train 7/200 (solves classic structural tasks) but eval 0/120 sign-stable across 3 augmentation variants. Even a parametric structural DSL + test-time augmentation voting does not reach the ARC-AGI-2 eval split. Reverted. |

## Submission decision: 非昇格・新artifactなし (no promotion, no new artifact)

- Every child reverted its solver change under the screen→confirm-vs-identity gate; champion remains `identity`.
- Submit artifact `main.py` sha256 `03db77b53e16bba84d6283d75b91826f75a0cb0f9735b23a40b2d2ee1bd727ad` is unchanged since SOT-1950 and **identical** to the 2026-07-29 and 2026-07-26 `public=0.00` submissions.
- Therefore **no Kaggle submission** was made: the fingerprint gate would reject a duplicate, and ARC shared-cap alternate-mode assigns today's slot to the gpt lineage. Recorded as non-promotion / no-new-artifact per acceptance criterion 4.

## Escalation ladder status → next cycle

Pure-Python program-synthesis + test-time-augmentation branch is now **exhausted** across cycle-1 children 1–3. The only unexhausted rung is **weight-bearing test-time-training / LLM-guided program induction** (fine-tuned weights imported as an offline Kaggle dataset, exec-compatible inference) — a materially larger port. The ladder is NOT fully exhausted, so the target `mode` is left unchanged; a later cycle should attempt the weight-bearing rung, or set `mode=maintain` only if no offline weight-bearing compute budget exists.
