# Eval-wide comparison gate

Dataset evidence and evaluations for this project remain pinned to commit
`f3283f727488ad98fe575ea6a5ac981e4a188e49`.

## Previous behavior

`run_comparison_gate` required the candidate to strictly beat identity on the
first `screen_size` evaluation tasks. When both scored 0/20, it rejected the
candidate immediately. Consequently, a solver that improved on tasks 21–120
could not reach the confirm decision.

## Fixed decision rule

The configured task ordering and cohort sizes are fixed before evaluation:

1. A candidate below identity on the screen is rejected.
2. A candidate above identity proceeds through the existing confirm rule.
3. A screen tie evaluates both agents on the deterministic
   `tasks[:confirm_size]` cohort, even when the screen accuracy is below the
   standalone screen threshold.
4. Promotion still requires the candidate's confirm Wilson lower bound to
   strictly exceed identity's confirm accuracy and to meet the configured
   absolute confirm lower-bound threshold.

The synthetic regression test fixes a two-task screen and six-task confirm
cohort. Both agents score 0/2 on screen; the candidate scores 4/6 on confirm
while identity remains 0/6, so promotion succeeds. A separate boundary test
confirms that a screen loss remains terminal.

This change removes a measurement blind spot only. It does not change the
champion, solver behavior, dataset split, or task order, and it does not claim
an accuracy or ranking improvement.
