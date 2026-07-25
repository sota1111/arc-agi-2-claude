"""Small deterministic program-synthesis baseline for ARC-AGI-2."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from arc_agi.models import ArcTask, Grid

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
        ]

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

        for base in tuple(candidates):
            mapping = self._colour_mapping(pairs, base)
            if mapping is not None:
                candidates.append(
                    lambda grid, transform=base, colours=mapping: tuple(
                        tuple(colours.get(value, value) for value in row)
                        for row in transform(grid)
                    )
                )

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
    def _colour_mapping(
        pairs: Sequence[tuple[Grid, Grid | None]], transform: Program
    ) -> dict[int, int] | None:
        mapping: dict[int, int] = {}
        for source, target in pairs:
            assert target is not None
            transformed = transform(source)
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
