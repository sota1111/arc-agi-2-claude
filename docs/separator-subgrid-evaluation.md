# SOT-2077 separator sub-grid evaluation

## Candidate

The candidate generalized one-axis panel splitting into an equal-sized K×L
lattice separated by same-colour full rows and columns. It enumerated indexed
cell selection, whole-cell unique/majority selection, logical AND/OR/XOR
reductions, and per-position majority. Candidate selection remained
train-consistent, deterministic, offline, and CPU-only.

Dataset: [`arcprize/ARC-AGI-2`](https://github.com/arcprize/ARC-AGI-2) at
`f3283f727488ad98fe575ea6a5ac981e4a188e49`. Machine-readable evidence is in
[`separator-subgrid-evaluation.json`](./separator-subgrid-evaluation.json).

## Screen and confirm

| Cohort / stage | Identity | Candidate | Previous candidate | Delta |
| --- | ---: | ---: | ---: | ---: |
| training screen (20 / 1000) | 0 | 1 | — | +1 |
| training confirm (1000 / 1000) | 0 | 45 | 42 | +3 |
| evaluation screen (20 / 120) | 0 | 0 | — | 0 |
| evaluation full-cohort diagnostic (120 / 120) | 0 | 0 | 0 | 0 |

The training cohort improved from 42 to 45 exact task matches. The independent
evaluation screen did not strictly beat identity, and the full evaluation
diagnostic remained 0/120.

Reproduction:

```bash
python3 -m eval.run /tmp/ARC-AGI-2/data/training \
  --screen-size 20 --confirm-size 1000
python3 -m eval.run /tmp/ARC-AGI-2/data/evaluation \
  --screen-size 20 --confirm-size 120
```

## Decision

**Not promoted.** In accordance with the issue gate, the experimental solver
and test changes were reverted. The identity champion and registry remain
unchanged, and Kaggle proof was skipped because no candidate was promoted.
