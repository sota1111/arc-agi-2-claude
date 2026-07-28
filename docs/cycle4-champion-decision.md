# SOT-2123 cycle 4 champion decision

## Final decision

Cycle 4 does not promote a new champion. `registry.json` therefore remains on
`identity`, and neither `main.py` nor the Kaggle kernel is changed.

The final evaluation used the comparison rule fixed before candidate evaluation
in SOT-2121: a 20-task screen tie proceeds to the fixed 120-task confirmation
cohort, and promotion requires the candidate's confirmation Wilson lower bound
to strictly exceed identity's confirmation accuracy. The dataset was pinned at
ARC-AGI-2 commit `f3283f727488ad98fe575ea6a5ac981e4a188e49`.

## Blind evaluation result

The bounded-synthesis candidate from SOT-2122 produced:

- screen: candidate 0/20, identity 0/20
- confirmation: candidate 0/120, identity 0/120
- candidate Wilson lower bound: 0.0
- promotion: false

The fixed rule therefore rejects the candidate. Its implementation was reverted
in SOT-2122, leaving only the evaluation evidence. The source measurements are
recorded in `docs/bounded-synthesis-evaluation.json`; the machine-readable final
decision is in `docs/cycle4-champion-decision.json`.

## Kaggle submission

Submission is skipped because there is no new champion. The incumbent identity
was already submitted successfully in SOT-2011 as submission ref `55016869`;
submitting the same champion again would be a duplicate and would consume the
competition's limited submission allowance without new evidence.

Cycle 4 therefore closes as a non-promotion: champion `identity`, no solver code
retained, and no new Kaggle submission.
