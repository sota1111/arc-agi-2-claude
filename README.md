# arc-agi-2-claude

ARC Prize 2026 evaluation foundation for loading, scoring, and comparing
ARC-AGI-2 agents.

## Included

- Strict loader for public ARC JSON tasks (`train`/`test`, rectangular color grids)
- Replaceable `Agent.solve(task)` protocol
- Official-style exact-grid matching with multiple attempts and task-level pass/fail
- Multi-task aggregation
- Configurable small-N screen followed by large-N Wilson-bound confirmation
- Identity-agent unit and end-to-end fixtures
- Deterministic rule baseline with two-attempt train-consistent DSL search
- Object extraction with 4/8 connectivity, same-colour/non-zero grouping,
  bounding boxes, area, colour, holes, symmetry, and centroid features
- Train-consistent object selection by size, unique colour, or most frequent
  object colour

The package uses immutable tuple grids internally so predictions cannot mutate task
data accidentally.

## Task format

```json
{
  "train": [{"input": [[1]], "output": [[1]]}],
  "test": [{"input": [[2]], "output": [[2]]}]
}
```

Public challenge test sets may omit `test[].output`; they can be loaded and solved,
but scoring correctly requires a ground-truth output.

## Usage

```python
from arc_agi.data import load_tasks
from arc_agi.eval import GateConfig, IdentityAgent, run_screen_confirm

tasks = load_tasks("path/to/tasks")
decision = run_screen_confirm(
    IdentityAgent(),
    tasks,
    GateConfig(
        screen_size=20,
        screen_min_accuracy=0.10,
        confirm_size=100,
        confirm_min_lower_bound=0.08,
    ),
)
print(decision.passed, decision.confirm_lower_bound)
```

Run the candidate against identity:

```bash
python3 -m eval.run path/to/tasks --screen-size 20 --confirm-size 120
```

The rule DSL covers identity, rotations/reflections, transpose, non-zero crop,
scaling/downscaling, tiling, panel logic, symmetry completion, object selection,
constant output, and learned colour mapping. `registry.json` records candidates
and reproducible promotion decisions.

The SOT-1948 public evaluation at the pinned dataset commit solved 0/20 in
screen and 0/120 in confirm for both the candidate and identity. The candidate
therefore was not promoted; `docs/baseline-evaluation.json` preserves the
evidence and `registry.json` keeps identity as champion.

The SOT-2016 object candidate at the same pinned commit solved 36/1000 training
tasks (previously 16) and 0/120 evaluation tasks. The reusable object API and
train-consistent candidates remain as groundwork for composition, while the
evaluation gate keeps identity as champion and skips Kaggle submission. Full
evidence is in `docs/object-abstraction-evaluation.json`.

`kaggle/kernel/` is the source for the private
`sota1111/arc-agi-2-claude-champion` Kaggle kernel. Its entry point is
self-contained and deliberately emits the identity prediction in both attempts,
matching the incumbent recorded in `registry.json`.

An agent returns candidate attempts grouped by test example. Multiple candidates
are supported because a test example passes when any attempt matches exactly.

## Quality gates

```bash
npm run lint
npm run typecheck
npm test
npm run e2e
```
