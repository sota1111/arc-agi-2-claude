"""Example-directed bounded synthesis agent."""

from __future__ import annotations

from collections.abc import Sequence

from arc_agi.models import ArcTask, Grid
from arc_agi.synthesis import SynthesisConfig, synthesize


class SynthesisBasedAgent:
    """Solve with hypotheses constrained directly by all training examples."""

    def __init__(self, config: SynthesisConfig | None = None) -> None:
        self.config = config or SynthesisConfig()

    def solve(self, task: ArcTask) -> Sequence[Sequence[Grid]]:
        pairs = tuple(
            (example.input, example.output)
            for example in task.train
            if example.output is not None
        )
        if len(pairs) != len(task.train) or not pairs:
            return tuple(((example.input, example.input)) for example in task.test)
        result = synthesize(pairs, self.config)
        programs = result.programs or (lambda grid: grid,)
        if len(programs) == 1:
            programs = (*programs, lambda grid: grid)
        return tuple(
            tuple(program(example.input) for program in programs[:2])
            for example in task.test
        )
