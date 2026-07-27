"""Object-centric primitives for immutable ARC grids."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Literal

from arc_agi.models import Grid

Connectivity = Literal[4, 8]
ComponentMode = Literal["same_color", "nonzero"]
BBox = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class ArcObject:
    """A connected set of foreground cells and its stable geometric features."""

    cells: tuple[tuple[int, int, int], ...]
    bbox: BBox
    area: int
    color: int | None
    holes: int
    horizontal_symmetric: bool
    vertical_symmetric: bool
    centroid: tuple[float, float]

    @property
    def height(self) -> int:
        return self.bbox[2] - self.bbox[0] + 1

    @property
    def width(self) -> int:
        return self.bbox[3] - self.bbox[1] + 1

    def crop(self) -> Grid:
        """Render the object in its bounding box, with zero background."""

        top, left, bottom, right = self.bbox
        values = {(row, column): color for row, column, color in self.cells}
        return tuple(
            tuple(values.get((row, column), 0) for column in range(left, right + 1))
            for row in range(top, bottom + 1)
        )


def extract_objects(
    grid: Grid,
    *,
    connectivity: Connectivity = 4,
    mode: ComponentMode = "same_color",
) -> tuple[ArcObject, ...]:
    """Extract foreground components in deterministic row-major order.

    ``same_color`` only connects equal non-zero colours. ``nonzero`` treats all
    non-zero cells as one foreground class while preserving cell colours.
    """

    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if mode not in ("same_color", "nonzero"):
        raise ValueError("mode must be 'same_color' or 'nonzero'")
    if not grid:
        return ()

    neighbours = ((-1, 0), (0, -1), (0, 1), (1, 0))
    if connectivity == 8:
        neighbours += ((-1, -1), (-1, 1), (1, -1), (1, 1))

    height, width = len(grid), len(grid[0])
    visited: set[tuple[int, int]] = set()
    objects: list[ArcObject] = []
    for start_row, row in enumerate(grid):
        for start_column, start_color in enumerate(row):
            if start_color == 0 or (start_row, start_column) in visited:
                continue
            queue = deque(((start_row, start_column),))
            visited.add((start_row, start_column))
            cells: list[tuple[int, int, int]] = []
            while queue:
                cell_row, cell_column = queue.popleft()
                cell_color = grid[cell_row][cell_column]
                cells.append((cell_row, cell_column, cell_color))
                for row_delta, column_delta in neighbours:
                    next_row = cell_row + row_delta
                    next_column = cell_column + column_delta
                    if not (0 <= next_row < height and 0 <= next_column < width):
                        continue
                    if (next_row, next_column) in visited:
                        continue
                    next_color = grid[next_row][next_column]
                    if next_color == 0:
                        continue
                    if mode == "same_color" and next_color != start_color:
                        continue
                    visited.add((next_row, next_column))
                    queue.append((next_row, next_column))
            objects.append(_describe(tuple(sorted(cells))))
    return tuple(objects)


def select_objects(
    objects: tuple[ArcObject, ...],
    relation: Literal["largest", "smallest", "unique_color", "most_objects_color"],
) -> tuple[ArcObject, ...]:
    """Select an object or colour-group using a deterministic minimal relation."""

    if not objects:
        return ()
    if relation == "largest":
        return (max(objects, key=lambda obj: (obj.area, -obj.bbox[0], -obj.bbox[1])),)
    if relation == "smallest":
        return (min(objects, key=lambda obj: (obj.area, obj.bbox[0], obj.bbox[1])),)

    color_counts = Counter(obj.color for obj in objects if obj.color is not None)
    if relation == "unique_color":
        unique = [
            obj
            for obj in objects
            if obj.color is not None and color_counts[obj.color] == 1
        ]
        return (unique[0],) if len(unique) == 1 else ()
    if relation == "most_objects_color":
        if not color_counts:
            return ()
        count = max(color_counts.values())
        colors = [color for color, value in color_counts.items() if value == count]
        if len(colors) != 1:
            return ()
        return tuple(obj for obj in objects if obj.color == colors[0])
    raise ValueError(f"unknown object relation: {relation}")


def render_objects(objects: tuple[ArcObject, ...]) -> Grid:
    """Render selected objects cropped to their combined bounding box."""

    if not objects:
        return ()
    cells = {
        (row, column): color
        for obj in objects
        for row, column, color in obj.cells
    }
    top = min(obj.bbox[0] for obj in objects)
    left = min(obj.bbox[1] for obj in objects)
    bottom = max(obj.bbox[2] for obj in objects)
    right = max(obj.bbox[3] for obj in objects)
    return tuple(
        tuple(cells.get((row, column), 0) for column in range(left, right + 1))
        for row in range(top, bottom + 1)
    )


def _describe(cells: tuple[tuple[int, int, int], ...]) -> ArcObject:
    rows = tuple(cell[0] for cell in cells)
    columns = tuple(cell[1] for cell in cells)
    bbox = (min(rows), min(columns), max(rows), max(columns))
    colors = {cell[2] for cell in cells}
    occupied = {(row, column) for row, column, _ in cells}
    top, left, bottom, right = bbox

    horizontal = all(
        (row, left + right - column) in occupied for row, column in occupied
    )
    vertical = all(
        (top + bottom - row, column) in occupied for row, column in occupied
    )
    return ArcObject(
        cells=cells,
        bbox=bbox,
        area=len(cells),
        color=next(iter(colors)) if len(colors) == 1 else None,
        holes=_count_holes(occupied, bbox),
        horizontal_symmetric=horizontal,
        vertical_symmetric=vertical,
        centroid=(sum(rows) / len(rows), sum(columns) / len(columns)),
    )


def _count_holes(occupied: set[tuple[int, int]], bbox: BBox) -> int:
    top, left, bottom, right = bbox
    background = {
        (row, column)
        for row in range(top, bottom + 1)
        for column in range(left, right + 1)
        if (row, column) not in occupied
    }
    holes = 0
    while background:
        start = background.pop()
        queue = [start]
        enclosed = True
        while queue:
            row, column = queue.pop()
            if row in (top, bottom) or column in (left, right):
                enclosed = False
            for neighbour in (
                (row - 1, column),
                (row + 1, column),
                (row, column - 1),
                (row, column + 1),
            ):
                if neighbour in background:
                    background.remove(neighbour)
                    queue.append(neighbour)
        holes += int(enclosed)
    return holes
