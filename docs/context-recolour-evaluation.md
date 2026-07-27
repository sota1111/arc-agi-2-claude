# SOT-2007 context-dependent recolour gate

## Candidate

The candidate addressed the largest SOT-2005 failure class with a deliberately
small extension: recolour an entire same-colour connected component according
to one object-context feature (area, bounding-box dimensions, enclosed holes,
border contact, or the number of components of that colour). Both 4- and
8-neighbour components were tried. A candidate activated only when one learned
feature-to-colour mapping explained every training pair; unseen feature values
were left unchanged.

Dataset: [`arcprize/ARC-AGI-2`](https://github.com/arcprize/ARC-AGI-2) at
`f3283f727488ad98fe575ea6a5ac981e4a188e49`. Machine-readable evidence is in
[`context-recolour-evaluation.json`](./context-recolour-evaluation.json).

## Screen and confirm

| Cohort / stage | Incumbent | Candidate | Delta |
| --- | ---: | ---: | ---: |
| training screen (first 20 / 1000) | 0 | 1 | +1 |
| training confirm (all 1000) | 42 | 51 | +9 |
| independent evaluation screen (first 20 / 120) | 0 | 0 | 0 |
| independent evaluation full-cohort diagnostic | 0 | 0 | 0 |

The development screen passed and the 1000-task confirm improved exact match
from 42 to 51 (Wilson lower bound `0.03900075064262791`). The independent
evaluation screen did not strictly beat the incumbent, so the candidate was not
eligible for promotion. The full-cohort diagnostic likewise remained 0/120:
total evaluation exact match was non-degraded but not improved.

Reproduction:

```bash
python3 -m eval.run /tmp/ARC-AGI-2/data/training \
  --screen-size 20 --confirm-size 1000
python3 -m eval.run /tmp/ARC-AGI-2/data/evaluation \
  --screen-size 20 --confirm-size 120
```

## Decision

**Not promoted.** The experimental solver and test changes were reverted. The
identity champion and registry remain unchanged, and no Kaggle submission was
made. This matches the cycle rule: preserve evaluation evidence, but retain no
solver behaviour that fails the independent promotion screen.
