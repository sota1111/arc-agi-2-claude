"""Grid-partition detection and deterministic multi-panel inference primitives."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from arc_agi.models import Grid

PanelOperation = Literal[
    "first",
    "last",
    "unique",
    "majority",
    "and",
    "or",
    "xor",
    "difference",
]


def split_panels(grid: Grid) -> tuple[Grid, ...]:
    """Split equal panels separated by one or more full, uniform divider lines."""

    if not grid or not grid[0]:
        raise ValueError("grid is empty")
    height, width = len(grid), len(grid[0])
    row_lines = {
        row: grid[row][0]
        for row in range(height)
        if len(set(grid[row])) == 1
    }
    column_lines = {
        column: grid[0][column]
        for column in range(width)
        if len({grid[row][column] for row in range(height)}) == 1
    }

    candidates: list[tuple[bool, int, tuple[Grid, ...]]] = []
    for lines, vertical in ((column_lines, True), (row_lines, False)):
        for color in sorted(set(lines.values())):
            indices = tuple(index for index, value in lines.items() if value == color)
            groups = _content_groups(
                width if vertical else height,
                indices,
            )
            if len(groups) < 2 or len({end - start for start, end in groups}) != 1:
                continue
            if vertical:
                panels = tuple(
                    tuple(tuple(row[start:end]) for row in grid)
                    for start, end in groups
                )
            else:
                panels = tuple(grid[start:end] for start, end in groups)
            candidates.append((color != 0, len(panels), panels))

    if not candidates:
        raise ValueError("grid has no equal divider-separated panels")
    # Coloured divider lines are stronger evidence than incidental all-zero
    # rows/columns inside sparse panels. Then prefer the most-panel split.
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def infer_panels(grid: Grid, operation: PanelOperation) -> Grid:
    """Select or combine panels using one train-selectable operation."""

    panels = split_panels(grid)
    if operation == "first":
        return panels[0]
    if operation == "last":
        return panels[-1]

    counts = Counter(panels)
    if operation == "unique":
        unique = [panel for panel in panels if counts[panel] == 1]
        if len(unique) != 1:
            raise ValueError("there is not exactly one unique panel")
        return unique[0]
    if operation == "majority":
        frequency = max(counts.values())
        winners = [panel for panel, count in counts.items() if count == frequency]
        if len(winners) != 1 or frequency == 1:
            raise ValueError("there is no unique majority panel")
        return winners[0]

    height, width = len(panels[0]), len(panels[0][0])
    result: list[tuple[int, ...]] = []
    for row in range(height):
        output_row: list[int] = []
        for column in range(width):
            values = tuple(panel[row][column] for panel in panels)
            foreground = tuple(value for value in values if value != 0)
            if operation == "and":
                output_row.append(
                    foreground[0]
                    if len(foreground) == len(values)
                    and len(set(foreground)) == 1
                    else 0
                )
            elif operation == "or":
                output_row.append(
                    foreground[0] if foreground and len(set(foreground)) == 1 else 0
                )
            elif operation == "xor":
                output_row.append(foreground[0] if len(foreground) == 1 else 0)
            elif operation == "difference":
                output_row.append(
                    values[0]
                    if values[0] != 0 and all(value == 0 for value in values[1:])
                    else 0
                )
            else:
                raise ValueError(f"unknown panel operation: {operation}")
        result.append(tuple(output_row))
    return tuple(result)


def _content_groups(size: int, separators: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    separator_set = set(separators)
    groups: list[tuple[int, int]] = []
    start = 0
    while start < size:
        while start < size and start in separator_set:
            start += 1
        end = start
        while end < size and end not in separator_set:
            end += 1
        if end > start:
            groups.append((start, end))
        start = end
    return tuple(groups)
