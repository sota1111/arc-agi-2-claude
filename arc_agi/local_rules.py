"""Object- and neighbourhood-conditioned rewrite primitives (SOT-2351).

The SOT-2350 taxonomy showed the champion's 0/120 evaluation score is a *pure
coverage gap*: 120/120 tasks the DSL cannot even fit on train. The dominant
family is ``same_shape_local_edit`` (80/120) -- same-shape, context-dependent
local/object rewrites (denoise, relational recolour, per-cell conditional
rewrite). No amount of composition depth over the previous geometric/panel
primitives can fit those train pairs, because the DSL had *no* primitive class
that conditions an output cell on its context.

This module adds that missing primitive class as two deterministic, learned
(train-fitted) programs:

* :func:`learn_local_rule` / :func:`apply_local_rule` -- a neighbourhood-keyed
  cellular rewrite. Each output cell is a deterministic function of the
  ``(2r+1)x(2r+1)`` window of input colours around it (out-of-bounds padded with
  a sentinel). If every train pair is consistent with one such table the learned
  program fits train by construction and, for genuinely local rules, generalises
  to the test grid. Unseen windows fall back to the input cell (identity), so the
  program never fabricates structure it did not observe.
* :func:`learn_object_recolour` / :func:`apply_object_recolour` -- an
  object-context-conditioned recolour. Connected objects keep their shape and
  position; each object is repainted a single colour determined by a learned
  ``feature -> colour`` mapping (object area-rank, area, hole count, or bounding
  box shape). Background and non-object cells are left untouched.

Both learners return ``None`` when the train pairs are not consistent with the
mechanism, so they are safe to append as candidates: the solver's existing
train-consistency filter only ever selects a train-fitting program. Everything
here is pure, deterministic, and exec-compatible (no I/O, no globals, no
``__file__``/cwd assumptions).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from arc_agi.models import Grid
from arc_agi.objects import ArcObject, extract_objects

# Colours are 0-9; -1 is an out-of-bounds sentinel that can never collide with a
# real colour, so border cells get a distinct, well-defined neighbourhood key.
_OOB = -1

LocalRule = dict[tuple[int, ...], int]
ObjectFeature = Callable[[ArcObject, tuple[ArcObject, ...]], object]


def _shape(grid: Grid) -> tuple[int, int]:
    return (len(grid), len(grid[0]) if grid else 0)


def _window(grid: Grid, row: int, column: int, radius: int) -> tuple[int, ...]:
    """Row-major ``(2r+1)^2`` window of input colours, OOB padded with ``_OOB``."""

    height, width = _shape(grid)
    values: list[int] = []
    for row_delta in range(-radius, radius + 1):
        for column_delta in range(-radius, radius + 1):
            probe_row = row + row_delta
            probe_column = column + column_delta
            if 0 <= probe_row < height and 0 <= probe_column < width:
                values.append(grid[probe_row][probe_column])
            else:
                values.append(_OOB)
    return tuple(values)


def learn_local_rule(
    pairs: Sequence[tuple[Grid, Grid]], radius: int
) -> LocalRule | None:
    """Learn a neighbourhood-keyed rewrite table, or ``None`` if inconsistent.

    Every train pair must be equal-shape; each input cell's ``(2r+1)^2`` window
    is keyed to the aligned output cell. A single window mapping to two different
    output colours across the train set means the task is not a pure radius-``r``
    local rule, so we abort rather than guess.
    """

    if radius < 1:
        raise ValueError("radius must be >= 1")
    if not pairs:
        return None
    table: LocalRule = {}
    for source, target in pairs:
        if _shape(source) != _shape(target):
            return None
        height, width = _shape(source)
        for row in range(height):
            for column in range(width):
                key = _window(source, row, column, radius)
                value = target[row][column]
                previous = table.setdefault(key, value)
                if previous != value:
                    return None
    return table or None


def apply_local_rule(grid: Grid, table: LocalRule, radius: int) -> Grid:
    """Apply a learned local rule; unseen windows keep the input cell (identity)."""

    if not grid:
        return grid
    height, width = _shape(grid)
    return tuple(
        tuple(
            table.get(_window(grid, row, column, radius), grid[row][column])
            for column in range(width)
        )
        for row in range(height)
    )


# --------------------------------------------------------------------------- #
# Object-context-conditioned recolour.
# --------------------------------------------------------------------------- #
def _area_rank_map(objects: Sequence[ArcObject]) -> dict[int, int]:
    """Dense rank of each object index by descending area (ties share a rank)."""

    order = sorted(
        range(len(objects)),
        key=lambda index: (
            -objects[index].area,
            objects[index].bbox[0],
            objects[index].bbox[1],
        ),
    )
    ranks: dict[int, int] = {}
    for position, index in enumerate(order):
        ranks[index] = position
    return ranks


_OBJECT_FEATURES: dict[str, ObjectFeature] = {
    "area": lambda obj, _objects: obj.area,
    "holes": lambda obj, _objects: obj.holes,
    "bbox_shape": lambda obj, _objects: (obj.height, obj.width),
    "cell_count_rank": lambda obj, objects: _area_rank_map(objects)[objects.index(obj)],
}


def learn_object_recolour(
    pairs: Sequence[tuple[Grid, Grid]],
    *,
    connectivity: int,
    mode: str,
    feature: str,
) -> dict[object, int] | None:
    """Learn a ``feature(object) -> colour`` recolour, or ``None`` if inconsistent.

    Requirements enforced on every train pair: equal shape; every non-object
    (background/separator) cell unchanged; and every object repainted to a single
    solid colour that is a deterministic function of ``feature``. This targets the
    "relational recolour" slice of ``same_shape_local_edit`` without touching
    object geometry.
    """

    if feature not in _OBJECT_FEATURES:
        raise ValueError(f"unknown object feature: {feature}")
    if not pairs:
        return None
    feature_fn = _OBJECT_FEATURES[feature]
    mapping: dict[object, int] = {}
    for source, target in pairs:
        if _shape(source) != _shape(target):
            return None
        objects = extract_objects(source, connectivity=connectivity, mode=mode)  # type: ignore[arg-type]
        if not objects:
            return None
        object_cells: set[tuple[int, int]] = set()
        for obj in objects:
            output_colours = {target[row][column] for row, column, _ in obj.cells}
            if len(output_colours) != 1:
                return None
            key = feature_fn(obj, objects)
            colour = next(iter(output_colours))
            previous = mapping.setdefault(key, colour)
            if previous != colour:
                return None
            object_cells.update((row, column) for row, column, _ in obj.cells)
        height, width = _shape(source)
        for row in range(height):
            for column in range(width):
                if (row, column) in object_cells:
                    continue
                if source[row][column] != target[row][column]:
                    return None
    return mapping


def apply_object_recolour(
    grid: Grid,
    mapping: dict[object, int],
    *,
    connectivity: int,
    mode: str,
    feature: str,
) -> Grid:
    """Repaint each object by the learned feature mapping; unmapped objects kept."""

    if not grid:
        return grid
    feature_fn = _OBJECT_FEATURES[feature]
    objects = extract_objects(grid, connectivity=connectivity, mode=mode)  # type: ignore[arg-type]
    repaint: dict[tuple[int, int], int] = {}
    for obj in objects:
        key = feature_fn(obj, objects)
        if key not in mapping:
            continue
        colour = mapping[key]
        for row, column, _ in obj.cells:
            repaint[(row, column)] = colour
    height, width = _shape(grid)
    return tuple(
        tuple(repaint.get((row, column), grid[row][column]) for column in range(width))
        for row in range(height)
    )
