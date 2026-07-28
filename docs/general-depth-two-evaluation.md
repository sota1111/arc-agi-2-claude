# SOT-2076 general depth-two composition gate

## Candidate

The experiment moved bounded depth-two enumeration after creation of
train-derived recolour programs. This allowed every existing DSL family
(geometric transforms, crop, scale/tile/downscale, symmetry, object selection,
panel inference, and recolour) to participate as the inner or outer program.
The existing deterministic training-signature pruning, beam width 48, and
candidate limit 256 were retained. The implementation was offline and CPU-only.

The candidate included green tests for train consistency, deterministic output,
and a crop/recolour/rotate case requiring the newly exposed composition.

Dataset: `arcprize/ARC-AGI-2` at
`f3283f727488ad98fe575ea6a5ac981e4a188e49`. Machine-readable evidence is in
[`general-depth-two-evaluation.json`](./general-depth-two-evaluation.json).

## Screen and confirm

| Cohort / stage | Identity | Candidate | Delta |
| --- | ---: | ---: | ---: |
| training screen (20) | 0 | 1 | +1 |
| training confirm (1000) | 0 | 42 | +42 |
| evaluation screen (20) | 0 | 0 | 0 |
| evaluation full-cohort diagnostic (120) | 0 | 0 | 0 |

Training completed in 54.214 seconds and evaluation in 17.205 seconds. The
training confirm Wilson lower bound was `0.03122071582802388`. The independent
evaluation screen did not strictly beat identity, and the 120-task diagnostic
also remained 0/120.

Reproduction:

```bash
python3 -m eval.run /tmp/arc-agi-2.J5zyVn/data/training \
  --screen-size 20 --confirm-size 1000
python3 -m eval.run /tmp/arc-agi-2.J5zyVn/data/evaluation \
  --screen-size 20 --confirm-size 120
```

## Decision

**Not promoted.** Per the issue gate, the experimental solver and test changes
were reverted. Only this evaluation evidence remains; the identity champion is
unchanged and Kaggle execution was skipped.
