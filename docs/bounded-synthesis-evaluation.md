# SOT-2122 bounded synthesis evaluation

## Decision

The bounded program-synthesis prototype was not promoted. It improved the
training cohort from identity's 0/1000 to 12/1000, but remained 0/120 on the
evaluation cohort. Per the issue gate, the prototype code was reverted and the
identity champion remains unchanged.

This result is further evidence that extending the current deterministic
symbolic search architecture is saturated on the held-out evaluation set.
Further work should be an architecture-level escalation. GPU, neural, or
LLM-backed infrastructure is outside this repository's current offline
CPU-only constraint and therefore requires a human decision rather than
another symbolic-template increment.

## Prototype

Transient commit `a470fc4` implemented a separate `SynthesisBasedAgent`; it did
not modify `RuleBasedAgent`. The solver instantiated hypotheses from observed
input/output shape, geometric correspondence, colour constraints, and
repetition parameters, then retained only programs matching every training
example exactly. Search was ordered by description length and bounded by:

- 96 considered hypotheses
- 0.25 seconds per task
- description length 4
- at most two train-consistent output-distinct programs

Tests covered deterministic output, complete training-pair agreement,
candidate-count bounds, and description-length pruning. Before evaluation,
lint, typecheck, all 28 unit tests, and the identity e2e test passed. Commit
`68a562a` reverted the solver after the failed evaluation promotion gate.

## Dataset

- ARC-AGI-2 commit: `f3283f727488ad98fe575ea6a5ac981e4a188e49`
- Runtime: offline, CPU-only

## Training gate

Command:

```text
python3 -m eval.run /tmp/ARC-AGI-2/data/training --agent synthesis --screen-size 20 --confirm-size 1000
```

Result:

```json
{
  "passed": true,
  "stage": "confirm",
  "screen": {
    "candidate_passed": 0,
    "identity_passed": 0,
    "tasks": 20
  },
  "confirm": {
    "candidate_passed": 12,
    "identity_passed": 0,
    "tasks": 1000,
    "candidate_wilson_lower_bound": 0.006877579092159562
  }
}
```

## Evaluation gate

Command:

```text
python3 -m eval.run /tmp/ARC-AGI-2/data/evaluation --agent synthesis --screen-size 20 --confirm-size 120
```

Result:

```json
{
  "passed": false,
  "stage": "confirm",
  "reason": "candidate confirm Wilson lower bound does not exceed identity accuracy",
  "screen": {
    "candidate_passed": 0,
    "identity_passed": 0,
    "tasks": 20
  },
  "confirm": {
    "candidate_passed": 0,
    "identity_passed": 0,
    "tasks": 120,
    "candidate_wilson_lower_bound": 0.0
  }
}
```
