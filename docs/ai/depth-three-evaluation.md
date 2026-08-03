# SOT-2351 depth-three + object/neighbourhood rewrite evaluation

**Result: non-promotion (champion stays `identity`; no Kaggle submission).**

This cycle (arc-agi-2-claude, parent SOT-2348, child-2) acted on the SOT-2350
diagnosis that the champion's 0/120 evaluation score is a *pure coverage gap*
(120/120 tasks the DSL cannot fit on train), whose bottleneck is the **primitive
vocabulary**, not composition depth. Per the acceptance contract we (1) enabled
budget-guarded, deterministic depth-3 composition search and (2) added the
missing primitive *class* — object/neighbourhood-conditioned rewrite — then ran
the screen→confirm-vs-identity gate. It did not beat identity, so the solver
change is reverted and this evidence is retained.

Dataset: [`arcprize/ARC-AGI-2`](https://github.com/arcprize/ARC-AGI-2) at
`f3283f727488ad98fe575ea6a5ac981e4a188e49`.

## What was implemented (commit `feat(SOT-2351)`, reverted after measurement)

- **`arc_agi/local_rules.py`** — the new primitive class:
  - *neighbourhood-keyed cell rewrite*: each output cell is a deterministic
    function of the input's `(2r+1)×(2r+1)` window (OOB padded with a sentinel);
    the table is learned from train and returns `None` on any inconsistency, so a
    produced program fits train by construction. Unseen windows fall back to the
    input cell (identity), never fabricating structure.
  - *object-context recolour*: connected objects keep shape/position and are
    repainted a single colour via a learned `feature→colour` map (area-rank,
    area, holes, bbox-shape); background untouched.
- **`arc_agi/search.py`** — `bounded_depth_three`: `extract→transform→place`
  search guarded by a signature-pruned beam (`beam_width=24`), a returned-program
  cap (`candidate_limit=32`), and a **deterministic node budget**
  (`node_budget=6000`). No wall-clock cutoff is used, so results are independent
  of machine speed. Everything is exec-compatible (no I/O, globals, `__file__`,
  or cwd assumptions).

## Evaluation-cohort gate (promotion gate)

```bash
python3 -m eval.run <ARC-AGI-2>/data/evaluation --screen-size 20 --confirm-size 120
```

| stage | candidate | identity | tasks | Wilson LB |
| --- | ---: | ---: | ---: | ---: |
| screen | 0 | 0 | 20 | — |
| confirm | 0 | 0 | 120 | 0.0 |

**passed: `false`** — "candidate confirm Wilson lower bound does not exceed
identity accuracy." The candidate does not solve a single evaluation task, so it
cannot strictly exceed identity (the ≥1-eval-task promotion condition fails).

## Coverage diagnostic: the primitive class *is* a real extension

Re-running the SOT-2350 family taxonomy against the **new** solver isolates the
effect of the added class:

| metric | SOT-2350 baseline | with new primitives |
| --- | ---: | ---: |
| `dsl_train_fit` | 0 / 120 | **4 / 120** |
| `dsl_solves_test` | 0 / 120 | 0 / 120 |
| coverage gap | 120 | 116 |
| generalization gap | 0 | **4** |

Per-family (new solver): `same_shape_local_edit` train_fit **0 → 4** of 80 (all 4
are generalization gaps); `size_change_novel` 0/36, `panel_subgrid` 0/3,
`symmetry_completion` 0/1 unchanged.

The neighbourhood/object rewrite class is therefore a genuine vocabulary
extension — the first time any evaluation train pair in the dominant family is
fit at all. But exact windowed local tables **overfit**: they reproduce the train
pairs and then miss on the held-out ARC-AGI-2 test grids (which are deliberately
designed to resist memorization), so `train_fit=4 → solves_test=0`. The failure
mode shifted from a pure coverage gap to `116 coverage + 4 generalization`, with
no net end-to-end gain.

## Training-cohort gate (evidence)

```bash
python3 -m eval.run <ARC-AGI-2>/data/training --screen-size 20 --confirm-size 1000
```

| stage | candidate | identity | tasks | Wilson LB |
| --- | ---: | ---: | ---: | ---: |
| screen | 2 | 0 | 20 | — |
| confirm | **60** | 0 | 1000 | 0.047 |

On the **training** cohort the candidate passes (`passed: true`): it solves
**60/1000** tasks end-to-end versus identity's 0, the best training solve rate in
the lineage (`rule-based-v2` 36/1000, `compositional-panel-v3` 42/1000). The
neighbourhood/object rewrite class therefore genuinely *works* — it not only fits
train but generalizes within the training distribution.

The promotion decision is nonetheless made on the **evaluation** cohort (above),
where the same solver scores 0/120. The 60-vs-0 training win that transfers to a
0-vs-0 evaluation tie is the canonical ARC-AGI-2 train→eval generalization gap:
the evaluation split is drawn to be novel with respect to the training tasks, so
a mechanism that memorizes/generalizes on training does not automatically reach
it. This matches the v2/v3 pattern (`36-42/1000` train, `0/120` eval) — the new
primitive raises the training ceiling but not the evaluation floor.

## Decision

Non-promotion. The solver changes (`arc_agi/local_rules.py`, the depth-3 search,
and the `agents/rule_based.py` wiring, plus their tests) are **reverted** per the
acceptance contract; this document and the ledger entry are the retained
evidence. The champion remains `identity`; `registry.json` is unchanged; no
Kaggle submission was made.

**Next rung (escalation ladder).** The 4-task generalization slice says the
mechanism is right but the *representation* is too literal — the next attempt
should use a less-overfit, parametric/relational rewrite (rule conditioned on
object/relation features, or a selection prior over local rules) rather than an
exact 3×3 table. The 116-task coverage remainder still needs genuinely new
mechanisms: content-addressed construction for `size_change_novel`, and the
child-3 external-knowledge track (import a proven ARC object-DSL) for the bulk of
`same_shape_local_edit`.
