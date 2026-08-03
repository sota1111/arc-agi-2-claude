"""Agent adapter for the diverse-primitive DSL + augmentation-voting mechanism.

External-knowledge port (SOT-2352). Implements the ``Agent`` protocol on top of
``arc_agi.ensemble`` so it can be scored by the standard screen/confirm gate.
"""

from __future__ import annotations

from collections.abc import Sequence

from arc_agi.ensemble import predict
from arc_agi.models import ArcTask, Grid


class EnsembleAgent:
    """Solve each test example by augmentation-voting over a diverse DSL.

    ``variant`` selects a deterministic augmentation subset (the seed analogue),
    used to confirm sign-stability of the promotion decision.
    """

    def __init__(self, variant: int = 0) -> None:
        self.variant = variant

    def solve(self, task: ArcTask) -> Sequence[Sequence[Grid]]:
        train = tuple(
            (example.input, example.output)
            for example in task.train
            if example.output is not None
        )
        attempts: list[tuple[Grid, Grid]] = []
        for example in task.test:
            if not train:
                attempts.append((example.input, example.input))
                continue
            attempts.append(predict(train, example.input, variant=self.variant))
        return tuple(attempts)
