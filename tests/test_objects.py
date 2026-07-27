from __future__ import annotations

import unittest

from agents import RuleBasedAgent
from arc_agi.eval import score_task
from arc_agi.models import ArcExample, ArcTask
from arc_agi.objects import extract_objects, render_objects, select_objects


class ObjectExtractionTests(unittest.TestCase):
    def test_same_color_four_neighbour_features_golden(self) -> None:
        grid = (
            (2, 2, 2, 0, 3),
            (2, 0, 2, 0, 0),
            (2, 2, 2, 0, 3),
        )
        objects = extract_objects(grid)
        self.assertEqual(3, len(objects))
        ring = objects[0]
        self.assertEqual((0, 0, 2, 2), ring.bbox)
        self.assertEqual(8, ring.area)
        self.assertEqual(2, ring.color)
        self.assertEqual(1, ring.holes)
        self.assertTrue(ring.horizontal_symmetric)
        self.assertTrue(ring.vertical_symmetric)
        self.assertEqual((1.0, 1.0), ring.centroid)
        self.assertEqual(grid[0][:3], ring.crop()[0])

    def test_connectivity_and_component_modes(self) -> None:
        grid = ((1, 0), (0, 2))
        self.assertEqual(2, len(extract_objects(grid, connectivity=4)))
        self.assertEqual(2, len(extract_objects(grid, connectivity=8)))
        combined = extract_objects(grid, connectivity=8, mode="nonzero")
        self.assertEqual(1, len(combined))
        self.assertIsNone(combined[0].color)

    def test_relations_select_single_object_or_colour_group(self) -> None:
        grid = (
            (1, 0, 2, 2, 0, 3),
            (0, 0, 0, 0, 0, 0),
            (0, 0, 3, 0, 0, 0),
        )
        objects = extract_objects(grid)
        self.assertEqual(2, select_objects(objects, "largest")[0].color)
        threes = select_objects(objects, "most_objects_color")
        self.assertEqual((3, 3), tuple(obj.color for obj in threes))
        self.assertEqual(
            ((0, 0, 0, 3), (0, 0, 0, 0), (3, 0, 0, 0)),
            render_objects(threes),
        )


class ObjectProgramTests(unittest.TestCase):
    def test_train_consistency_selects_largest_object_crop(self) -> None:
        task = ArcTask(
            "largest",
            (
                ArcExample(
                    ((1, 0, 2, 2), (0, 0, 2, 2)),
                    ((2, 2), (2, 2)),
                ),
                ArcExample(
                    ((3, 3, 0), (3, 3, 0), (0, 0, 4)),
                    ((3, 3), (3, 3)),
                ),
            ),
            (
                ArcExample(
                    ((5, 0, 6), (0, 0, 6), (0, 0, 6)),
                    ((6,), (6,), (6,)),
                ),
            ),
        )
        self.assertTrue(score_task(task, RuleBasedAgent().solve(task)).passed)

    def test_downscale_panel_and_symmetry_primitives_are_candidates(self) -> None:
        cases = (
            ArcTask(
                "downscale",
                (ArcExample(((1, 1), (1, 1)), ((1,),)),),
                (ArcExample(((2, 2), (2, 2)), ((2,),)),),
            ),
            ArcTask(
                "panel-xor",
                (ArcExample(((1, 0, 9, 0, 2),), ((1, 2),)),),
                (ArcExample(((0, 3, 9, 4, 0),), ((4, 3),)),),
            ),
            ArcTask(
                "symmetry",
                (ArcExample(((7, 0, 0),), ((7, 0, 7),)),),
                (ArcExample(((8, 0, 0),), ((8, 0, 8),)),),
            ),
        )
        for task in cases:
            with self.subTest(task=task.task_id):
                self.assertTrue(score_task(task, RuleBasedAgent().solve(task)).passed)
