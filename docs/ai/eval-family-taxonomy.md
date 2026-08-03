# SOT-2350 evaluation transformation-family taxonomy

Diagnostic classification of the 120 public-evaluation ARC-AGI-2 tasks by transformation family, cross-tabulated against what the current rule-based DSL can actually express. This answers *why* the champion scores 0/120 on the evaluation split rather than merely restating the score.

Dataset: [`arcprize/ARC-AGI-2`](https://github.com/arcprize/ARC-AGI-2) at `f3283f727488ad98fe575ea6a5ac981e4a188e49`, split `evaluation`. Machine-readable evidence is in [`eval-family-taxonomy.json`](./eval-family-taxonomy.json). Regenerate deterministically with:

```bash
python3 -m eval.family_taxonomy --tasks <ARC-AGI-2>/data/evaluation --outdir docs/ai
```

## Coverage vs generalization

The solver is run against each task's **train pairs** to record whether the DSL contains any train-consistent program (`dsl_train_fit`), and its two-attempt prediction is scored against the held-out test grid (`dsl_solves_test`). This splits the failure into two mechanisms:

- **coverage gap** — 120/120 tasks where the DSL cannot even fit the train pairs (a genuinely unreachable family for the current primitives; routed per-family in the roadmap below to a new primitive class or external knowledge);
- **generalization gap** — 0/120 tasks where the DSL fits train but the selected program is wrong on the test grid (reachable in principle → deeper search / a better selection prior);
- **solved** — 0/120 tasks solved end-to-end by the current champion.

## Family counts (sum = tasks)

| Family | Count |
| --- | ---: |
| `constant_output` | 0 |
| `geometric_reorient` | 0 |
| `integer_upscale` | 0 |
| `integer_downscale` | 0 |
| `panel_subgrid` | 3 |
| `crop_subgrid` | 0 |
| `symmetry_completion` | 1 |
| `recolour_same_shape` | 0 |
| `same_shape_local_edit` | 80 |
| `size_change_novel` | 36 |
| `unclassified` | 0 |
| **total** | **120** |

## Per-family coverage breakdown

| Family | Total | train_fit | solves_test | coverage_gap | generalization_gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `panel_subgrid` | 3 | 0 | 0 | 3 | 0 |
| `symmetry_completion` | 1 | 0 | 0 | 1 | 0 |
| `same_shape_local_edit` | 80 | 0 | 0 | 80 | 0 |
| `size_change_novel` | 36 | 0 | 0 | 36 | 0 |

Every populated family has `dsl_train_fit = 0`, including `panel_subgrid` and `symmetry_completion` -- families the DSL nominally supports. The bottleneck is therefore the **primitive vocabulary**, not composition depth: deepening the search (depth-3) over the current primitives cannot fit train pairs it already cannot fit at depth-2. Child-2 must add primitive *classes*, not only deepen composition.

## Descriptive feature distributions

- **shape_relation**: equal=81, output_smaller=28, mixed=7, output_larger=4
- **colour_relation**: same_colours=60, colours_dropped=38, colours_added=12, mixed=7, colours_changed=3
- **has_separator_panels**: False=85, True=35
- **num_train_pairs**: 3=61, 2=34, 4=18, 5=6, 6=1

## Reachable-family roadmap for child-2 / child-3

Families are ranked by frequency; each is routed to the escalation rung that can plausibly reach it.

| Family | Count | Track | Suggested new primitive |
| --- | ---: | --- | --- |
| `same_shape_local_edit` | 80 | child-3 (external knowledge) + child-2 | object-relational / per-cell conditional rewrite (neighbourhood- or object-context-conditioned recolour); import ideas from an ARC object DSL. |
| `size_change_novel` | 36 | child-3 (external knowledge) + child-2 | content-addressed construction: select-object -> render on derived canvas, count-to-grid, and rule-driven subgrid extraction. |
| `panel_subgrid` | 3 | child-2 (richer primitive parametrization) | extended panel algebra: per-cell voting, coloured-overlay, and content-keyed panel selection beyond boolean combine. |
| `symmetry_completion` | 1 | child-2 (richer primitive parametrization) | generalized symmetry/periodicity completion (diagonal + rotational axes, periodic-tile repair, masked-region reconstruction). |

- **`same_shape_local_edit`** (80) — Largest family and the ARC-AGI-2 core: same-shape, context-dependent local/object rules (denoise, gravity, flood-fill, relational recolour). The DSL has no conditional/per-object rewrite primitive, so no depth of composition over the current primitives can fit train.
- **`size_change_novel`** (36) — Output size is content-derived, not a clean integer scale/crop/panel of the input (extraction, counting, per-object canvas construction).
- **`panel_subgrid`** (3) — Separator-delimited equal panels with a panel-shaped output, yet the existing panel first/last/unique/majority/and/or/xor/difference ops do not fit train -- the real selection/combine rule is out of the current set.
- **`symmetry_completion`** (1) — Output restores a global symmetry the input lacks, but the current h/v symmetrize primitive cannot fit it (diagonal/rotational/periodic symmetry or occlusion-repair beyond mirror fill).

## Decision

No solver primitive was added this cycle. The optional cheap-primitive clause requires a *clearly cheap, low-risk, most-frequent* missing primitive; instead the diagnostic shows the gap spans whole new primitive *classes* (conditional/object-relational rewrite, content-addressed construction) that are neither cheap nor low-risk, and any primitive that fits 0 evaluation train pairs cannot beat identity on the test grids, so the screen->confirm-vs-identity gate would reject it. The champion remains identity; no Kaggle submission was made. This taxonomy is the deliverable and hands child-2 (depth-3 / richer primitives) and child-3 (external knowledge) an explicit target list.

