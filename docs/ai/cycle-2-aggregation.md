# Cycle 2 — Parent Aggregation & Submission Decision (SOT-2388)

Competition: `arc-prize-2026-arc-agi-2` · lineage: claude · champion: **identity**

Cycle-2 walked the escalation ladder onto its only unexhausted rung from cycle-1: the
**weight-bearing test-time-training / LLM rung**. The three children built and evaluated that
rung's foundation and scoring pillars end-to-end on real GPU.

## Children outcomes (all terminal Done)

| Child | Ladder rung | Result | Eval vs identity | Key evidence |
| --- | --- | --- | --- | --- |
| SOT-2390 | infrastructure foundation (offline GPU open-weight LLM loader) | promoted (infra) | byte-identical to identity | `kernel-metadata.json` now `enable_gpu=true` + `model_sources=[qwen-lm/qwen2.5/transformers/7b-instruct]`, `enable_internet=false`. `submission.py` gained import-guarded exec-compatible `_load_model()` + grid↔token I/O; `attempt_2` stays identity (floor). No GPU/weights → byte-identical identity. Foundation only, no submission. |
| SOT-2392 | weight-bearing SFT base | rejected | 0/120 == 0/120 | Merged synthetic-ARC grid SFT base (Qwen2.5-0.5B proxy, 2888 records, LoRA r=16) scored through the exact Kaggle decode path: screen 0/20, confirm 0/120, Wilson LB 0.0. An SFT base **alone** does not cross the ARC-AGI-2 train→eval wall — the missing pillar is per-task TTT. Reusable SFT pipeline retained; no solver/kernel/registry edit. |
| SOT-2391 | weight-bearing per-task TTT (scoring pillar) | rejected | 0/120 == 0/120 | Full winning-recipe pillar (per-task LoRA reset + dihedral-8/colour-perm augmentation TTT + constrained grid-token decode + augmentation voting) ran end-to-end on real GPU (7780s / ~130min, 0.5B proxy): screen 0/20, confirm 0/120, Wilson LB 0.0. **Mechanism gap CLOSED** (TTT implemented, exec-compatible, runs) yet still 0/120 → remaining wall = **model scale**, not a missing mechanism. |

## Submission decision: 非昇格・新artifactなし (no promotion, no new artifact)

- All three children left `champion=identity` unchanged (each weight-bearing candidate 0/120 at the
  0.5B proxy scale, sign-stable with cycle-1 and the failed-in-aimo assessment).
- The registry-tracked submit artifact `main.py` sha256
  `03db77b53e16bba84d6283d75b91826f75a0cb0f9735b23a40b2d2ee1bd727ad` is unchanged since SOT-1950 and
  **identical** to the 2026-07-29 and 2026-07-26 `public=0.00` claude submissions → **fingerprint
  duplicate, no new scoring artifact**.
- The new GPU+7B `submission.py` kernel is SOT-2390 **foundation only** — plain greedy decode with
  **no integrated TTT**, ~zero expected score, and is not wired into the registry submit path.
  Integrating + running the 7B TTT in the Kaggle L4×4/24GB env is the cycle-3 scale rung, not this
  parent's scope.
- Therefore **no Kaggle submission** was made; the shared ARC daily slot (cap=1, alternate,
  2026-08-04 = claude) was NOT consumed on a duplicate-identity / zero-EV submission. Recorded as
  non-promotion / no-new-artifact per acceptance criterion 4.

## Escalation ladder status → next cycle (cycle-3)

The weight-bearing rung's **mechanism is now proven exec-compatible and runs end-to-end**; the only
remaining wall at the local dev budget (0.5B proxy on a 12GB GPU) is **model scale**. Next rung
(cycle-3, environment/scale — not a new mechanism):

1. Integrate the SOT-2391 per-task LoRA TTT pipeline **into** the exec-compatible `submission.py`
   (today the kernel carries only the SOT-2390 foundation greedy decode).
2. Run it with the **Qwen2.5-7B-Instruct** tier already listed in `kernel-metadata.json`
   `model_sources` inside the Kaggle **L4×4 / 24GB / 12h offline** env, then submit.

The ladder is NOT exhausted, so the target `mode` is left unchanged (`improve`); `mode=maintain` is
warranted only if the 7B/L4×4 scale run also fails to cross the wall.
