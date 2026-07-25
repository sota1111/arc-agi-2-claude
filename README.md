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

An agent returns candidate attempts grouped by test example. Multiple candidates
are supported because a test example passes when any attempt matches exactly.

## Quality gates

```bash
npm run lint
npm run typecheck
npm test
npm run e2e
```
