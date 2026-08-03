"""Small deterministic program-synthesis baseline for ARC-AGI-2."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from arc_agi.local_rules import (
    apply_local_rule,
    apply_object_recolour,
    learn_local_rule,
    learn_object_recolour,
)
from arc_agi.models import ArcTask, Grid
from arc_agi.objects import extract_objects, render_objects, select_objects
from arc_agi.panels import infer_panels
from arc_agi.search import bounded_depth_three, bounded_depth_two

Program = Callable[[Grid], Grid]


def _rotate(grid: Grid) -> Grid:
    return tuple(tuple(row) for row in zip(*grid[::-1], strict=True))


def _transpose(grid: Grid) -> Grid:
    return tuple(tuple(row) for row in zip(*grid, strict=True))


def _flip_horizontal(grid: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in grid)


def _flip_vertical(grid: Grid) -> Grid:
    return tuple(reversed(grid))


def _crop_nonzero(grid: Grid) -> Grid:
    cells = [
        (row, column)
        for row, values in enumerate(grid)
        for column, value in enumerate(values)
        if value != 0
    ]
    if not cells:
        return grid
    rows, columns = zip(*cells, strict=True)
    return tuple(
        tuple(grid[row][min(columns) : max(columns) + 1])
        for row in range(min(rows), max(rows) + 1)
    )


def _scale(grid: Grid, row_factor: int, column_factor: int) -> Grid:
    return tuple(
        tuple(value for value in row for _ in range(column_factor))
        for row in grid
        for _ in range(row_factor)
    )


def _tile(grid: Grid, row_factor: int, column_factor: int) -> Grid:
    return tuple(tuple(row * column_factor) for _ in range(row_factor) for row in grid)


def _downscale(grid: Grid, row_factor: int, column_factor: int) -> Grid:
    result: list[tuple[int, ...]] = []
    for row in range(0, len(grid), row_factor):
        output_row: list[int] = []
        for column in range(0, len(grid[0]), column_factor):
            block = {
                grid[block_row][block_column]
                for block_row in range(row, row + row_factor)
                for block_column in range(column, column + column_factor)
            }
            if len(block) != 1:
                raise ValueError("non-uniform downscale block")
            output_row.append(block.pop())
        result.append(tuple(output_row))
    return tuple(result)


def _symmetrize(grid: Grid, axis: str) -> Grid:
    height, width = len(grid), len(grid[0])
    result = [list(row) for row in grid]
    for row in range(height):
        for column in range(width):
            mirror = (
                (row, width - column - 1)
                if axis == "horizontal"
                else (height - row - 1, column)
            )
            if result[row][column] == 0:
                result[row][column] = grid[mirror[0]][mirror[1]]
    return tuple(tuple(row) for row in result)


def _two_panel_combine(grid: Grid, operation: str) -> Grid:
    """Legacy strict two-panel primitive retained for v2 attempt stability."""

    panels: tuple[Grid, Grid] | None = None
    height, width = len(grid), len(grid[0])
    for column in range(1, width - 1):
        if len({grid[row][column] for row in range(height)}) == 1 and (
            column == width - column - 1
        ):
            panels = (
                tuple(tuple(row[:column]) for row in grid),
                tuple(tuple(row[column + 1 :]) for row in grid),
            )
            break
    if panels is None:
        for row in range(1, height - 1):
            if len(set(grid[row])) == 1 and row == height - row - 1:
                panels = (grid[:row], grid[row + 1 :])
                break
    if panels is None:
        raise ValueError("grid does not contain two equal panels")

    output: list[tuple[int, ...]] = []
    for first_row, second_row in zip(*panels, strict=True):
        values: list[int] = []
        for left, right in zip(first_row, second_row, strict=True):
            if operation == "and":
                values.append(left if left != 0 and right != 0 else 0)
            elif operation == "or":
                values.append(left or right)
            elif operation == "xor":
                values.append((left or right) if bool(left) != bool(right) else 0)
            else:
                values.append(left if left != 0 and right == 0 else 0)
        output.append(tuple(values))
    return tuple(output)


def _object_program(grid: Grid, connectivity: int, mode: str, relation: str) -> Grid:
    objects = extract_objects(grid, connectivity=connectivity, mode=mode)
    selected = select_objects(objects, relation)
    if not selected:
        raise ValueError("object relation is ambiguous")
    return render_objects(selected)


class RuleBasedAgent:
    """Choose train-consistent programs from a deterministic, bounded DSL.

    ARC permits two attempts.  The first two distinct programs that explain every
    training pair are applied to each test input; identity fills an unused slot.
    """

    def solve(self, task: ArcTask) -> Sequence[Sequence[Grid]]:
        programs = self._select_programs(task)
        return tuple(
            tuple(program(example.input) for program in programs[:2])
            for example in task.test
        )

    def _select_programs(self, task: ArcTask) -> tuple[Program, ...]:
        pairs = tuple((example.input, example.output) for example in task.train)
        if not pairs or any(output is None for _, output in pairs):
            return (lambda grid: grid, lambda grid: grid)

        candidates: list[Program] = [
            lambda grid: grid,
            _rotate,
            lambda grid: _rotate(_rotate(grid)),
            lambda grid: _rotate(_rotate(_rotate(grid))),
            _flip_horizontal,
            _flip_vertical,
            _transpose,
            lambda grid: _flip_horizontal(_transpose(grid)),
            _crop_nonzero,
            lambda grid: _symmetrize(grid, "horizontal"),
            lambda grid: _symmetrize(grid, "vertical"),
        ]
        for operation in (
            "and",
            "or",
            "xor",
            "difference",
        ):
            candidates.append(
                lambda grid, operation=operation: _two_panel_combine(grid, operation)
            )

        for connectivity in (4, 8):
            for mode in ("same_color", "nonzero"):
                for relation in (
                    "largest",
                    "smallest",
                    "unique_color",
                    "most_objects_color",
                ):
                    candidates.append(
                        lambda grid,
                        connectivity=connectivity,
                        mode=mode,
                        relation=relation: _object_program(
                            grid, connectivity, mode, relation
                        )
                    )

        for operation in (
            "first",
            "last",
            "unique",
            "majority",
            "and",
            "or",
            "xor",
            "difference",
        ):
            candidates.append(
                lambda grid, operation=operation: infer_panels(grid, operation)
            )

        first_input, first_output = pairs[0]
        assert first_output is not None
        if (
            len(first_output) % len(first_input) == 0
            and len(first_output[0]) % len(first_input[0]) == 0
        ):
            row_factor = len(first_output) // len(first_input)
            column_factor = len(first_output[0]) // len(first_input[0])
            if row_factor > 1 or column_factor > 1:
                candidates.extend(
                    (
                        lambda grid, r=row_factor, c=column_factor: _scale(grid, r, c),
                        lambda grid, r=row_factor, c=column_factor: _tile(grid, r, c),
                    )
                )

        if (
            len(first_input) % len(first_output) == 0
            and len(first_input[0]) % len(first_output[0]) == 0
        ):
            row_factor = len(first_input) // len(first_output)
            column_factor = len(first_input[0]) // len(first_output[0])
            if row_factor > 1 or column_factor > 1:
                candidates.append(
                    lambda grid, r=row_factor, c=column_factor: _downscale(grid, r, c)
                )

        primitive_candidates = tuple(candidates)
        training_pairs = tuple(
            (source, target) for source, target in pairs if target is not None
        )
        compositions = bounded_depth_two(
            primitive_candidates,
            training_pairs,
            beam_width=48,
            candidate_limit=256,
        )
        # Depth-3 (SOT-2351): budget-guarded, deterministic extract->transform->
        # place search over the widened vocabulary. Node/beam/candidate caps keep
        # it within Kaggle runtime without any wall-clock dependence.
        compositions_three = bounded_depth_three(
            primitive_candidates,
            training_pairs,
            beam_width=24,
            candidate_limit=32,
            node_budget=6000,
        )

        for base in primitive_candidates:
            mapping = self._colour_mapping(pairs, base)
            if mapping is not None:
                candidates.append(
                    lambda grid, transform=base, colours=mapping: tuple(
                        tuple(colours.get(value, value) for value in row)
                        for row in transform(grid)
                    )
                )

        # Object/neighbourhood-conditioned rewrite (SOT-2351): the primitive class
        # SOT-2350 identified as missing for the dominant same_shape_local_edit
        # family. Each learner returns None unless every train pair is consistent
        # with the mechanism, so a returned candidate fits train by construction
        # and, for genuinely local/object rules, generalises to the test grid.
        candidates.extend(self._learned_rewrites(training_pairs))

        # Preserve the established single-step/mapping preference for attempt 1,
        # then use a distinct composition before the low-information constant
        # fallback. This keeps the two attempts useful without regressing v2.
        candidates.extend(compositions)
        candidates.extend(compositions_three)

        if all(output == first_output for _, output in pairs):
            candidates.append(lambda _grid, output=first_output: output)

        selected: list[Program] = []
        signatures: set[tuple[Grid, ...]] = set()
        for candidate in candidates:
            try:
                if not all(candidate(source) == target for source, target in pairs):
                    continue
                signature = tuple(candidate(example.input) for example in task.test)
            except (IndexError, ValueError):
                continue
            if signature not in signatures:
                signatures.add(signature)
                selected.append(candidate)

        if not selected:
            selected.append(lambda grid: grid)
        if len(selected) == 1:
            selected.append(lambda grid: grid)
        return tuple(selected)

    @staticmethod
    def _learned_rewrites(
        training_pairs: Sequence[tuple[Grid, Grid]],
    ) -> list[Program]:
        """Programs learned from train for the object/neighbourhood rewrite class.

        Each learner is train-fitted and returns ``None`` when the mechanism does
        not explain every pair, so only train-consistent rewrites are produced.
        """

        learned: list[Program] = []
        for radius in (1,):
            table = learn_local_rule(training_pairs, radius)
            if table is not None:
                learned.append(
                    lambda grid, table=table, radius=radius: apply_local_rule(
                        grid, table, radius
                    )
                )
        for connectivity in (4, 8):
            for mode in ("same_color", "nonzero"):
                for feature in ("cell_count_rank", "area", "holes", "bbox_shape"):
                    mapping = learn_object_recolour(
                        training_pairs,
                        connectivity=connectivity,
                        mode=mode,
                        feature=feature,
                    )
                    if mapping is not None:
                        learned.append(
                            lambda grid,
                            mapping=mapping,
                            connectivity=connectivity,
                            mode=mode,
                            feature=feature: apply_object_recolour(
                                grid,
                                mapping,
                                connectivity=connectivity,
                                mode=mode,
                                feature=feature,
                            )
                        )
        return learned

    @staticmethod
    def _colour_mapping(
        pairs: Sequence[tuple[Grid, Grid | None]], transform: Program
    ) -> dict[int, int] | None:
        mapping: dict[int, int] = {}
        for source, target in pairs:
            assert target is not None
            try:
                transformed = transform(source)
            except (IndexError, ValueError):
                return None
            if len(transformed) != len(target) or len(transformed[0]) != len(target[0]):
                return None
            for source_row, target_row in zip(transformed, target, strict=True):
                for source_value, target_value in zip(
                    source_row, target_row, strict=True
                ):
                    previous = mapping.setdefault(source_value, target_value)
                    if previous != target_value:
                        return None
        return mapping
