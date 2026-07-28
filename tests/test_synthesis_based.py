from __future__ import annotations

import unittest

from agents import SynthesisBasedAgent
from arc_agi.models import ArcExample, ArcTask
from arc_agi.synthesis import SynthesisConfig, synthesize


class SynthesisBasedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = ArcTask(
            "rotate-recolour",
            (
                ArcExample(((1, 0), (0, 0)), ((0, 2), (0, 0))),
                ArcExample(((0, 1), (0, 0)), ((0, 0), (0, 2))),
            ),
            (ArcExample(((0, 0), (1, 0)), ((0, 0), (2, 0))),),
        )

    def test_is_deterministic_and_train_constrained(self) -> None:
        agent = SynthesisBasedAgent()
        self.assertEqual(agent.solve(self.task), agent.solve(self.task))
        pairs = tuple(
            (example.input, example.output)
            for example in self.task.train
            if example.output is not None
        )
        result = synthesize(pairs, SynthesisConfig())
        self.assertTrue(result.programs)
        for program in result.programs:
            self.assertTrue(
                all(program(source) == target for source, target in pairs)
            )

    def test_candidate_bound_is_hard(self) -> None:
        pairs = ((((1,),), ((2,),)),)
        result = synthesize(
            pairs,
            SynthesisConfig(
                max_hypotheses=1, max_seconds=1.0, max_description_length=4
            ),
        )
        self.assertLessEqual(result.considered, 1)
        self.assertTrue(result.exhausted)

    def test_description_length_prunes_search(self) -> None:
        pairs = ((((1,),), ((2,),)),)
        result = synthesize(
            pairs,
            SynthesisConfig(
                max_hypotheses=96, max_seconds=1.0, max_description_length=1
            ),
        )
        self.assertEqual((), result.programs)


if __name__ == "__main__":
    unittest.main()
