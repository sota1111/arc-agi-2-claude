"""Synthetic ARC-style task generator (SOT-2392).

The winning ARC-Prize recipe pre-adapts a base LLM on a large corpus of
*synthetic* ARC tasks before per-task test-time training.  A raw general LLM is
weak at reading/writing colour grids, so this module manufactures a deterministic,
parametric corpus of grid-transformation tasks that teaches the grid I/O format
and a vocabulary of canonical ARC transforms.

Each task is a single hidden transform (sampled once per task) applied to several
random input grids, yielding train pairs whose shared rule the model must infer,
plus held-out test pairs with *known* outputs (so the SFT base can be scored on an
in-distribution synthetic split as well as the real ARC-AGI-2 evaluation split).

Everything is deterministic in the seed: ``generate_corpus(n, seed=...)`` returns
byte-identical tasks across runs, which the tests rely on.  The module is pure
Python (no third-party deps) so it stays inside the lint/typecheck/test gates.
"""

from __future__ import annotations

import random
from typing import Callable

from arc_agi.models import ArcExample, ArcTask, Grid

_MAX_GRID_DIM = 30

# ---------------------------------------------------------------------------- #
# Transform primitives.  Each maps a Grid -> Grid deterministically given the   #
# per-task parameters bound in :func:`_sample_transform`.                        #
# ---------------------------------------------------------------------------- #


def _flip_h(grid: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in grid)


def _flip_v(grid: Grid) -> Grid:
    return tuple(reversed(grid))


def _rot180(grid: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in reversed(grid))


def _rot90(grid: Grid) -> Grid:
    # clockwise
    return tuple(tuple(grid[r][c] for r in range(len(grid) - 1, -1, -1)) for c in range(len(grid[0])))


def _rot270(grid: Grid) -> Grid:
    # counter-clockwise
    return tuple(tuple(row[c] for row in grid) for c in range(len(grid[0]) - 1, -1, -1))


def _transpose(grid: Grid) -> Grid:
    return tuple(tuple(row[c] for row in grid) for c in range(len(grid[0])))


def _apply_color_map(grid: Grid, mapping: dict[int, int]) -> Grid:
    return tuple(tuple(mapping.get(v, v) for v in row) for row in grid)


def _translate_wrap(grid: Grid, dr: int, dc: int) -> Grid:
    h, w = len(grid), len(grid[0])
    return tuple(tuple(grid[(r - dr) % h][(c - dc) % w] for c in range(w)) for r in range(h))


def _tile_h(grid: Grid) -> Grid:
    return tuple(row + row for row in grid)


def _tile_v(grid: Grid) -> Grid:
    return grid + grid


def _tile_grid(grid: Grid) -> Grid:
    return tuple(row + row for row in grid) + tuple(row + row for row in grid)


def _border(grid: Grid, color: int) -> Grid:
    w = len(grid[0])
    top = (color,) * (w + 2)
    body = tuple((color,) + row + (color,) for row in grid)
    return (top,) + body + (top,)


def _scale(grid: Grid, k: int) -> Grid:
    rows: list[tuple[int, ...]] = []
    for row in grid:
        expanded = tuple(v for v in row for _ in range(k))
        for _ in range(k):
            rows.append(expanded)
    return tuple(rows)


def _gravity_down(grid: Grid) -> Grid:
    h, w = len(grid), len(grid[0])
    columns: list[list[int]] = []
    for c in range(w):
        stack = [grid[r][c] for r in range(h) if grid[r][c] != 0]
        columns.append([0] * (h - len(stack)) + stack)
    return tuple(tuple(columns[c][r] for c in range(w)) for r in range(h))


# ---------------------------------------------------------------------------- #
# Task-level sampling.                                                          #
# ---------------------------------------------------------------------------- #

# Families with no per-task parameters.
_STATIC_FAMILIES: dict[str, Callable[[Grid], Grid]] = {
    "flip_h": _flip_h,
    "flip_v": _flip_v,
    "rot180": _rot180,
    "rot90": _rot90,
    "rot270": _rot270,
    "transpose": _transpose,
    "tile_h": _tile_h,
    "tile_v": _tile_v,
    "tile_grid": _tile_grid,
    "gravity_down": _gravity_down,
}

# Parametric families sampled per task (name kept in the id for diagnostics).
_PARAM_FAMILIES = ("color_perm", "color_swap", "translate_wrap", "border", "scale")

FAMILIES: tuple[str, ...] = tuple(_STATIC_FAMILIES) + _PARAM_FAMILIES


def _sample_transform(rng: random.Random) -> tuple[str, Callable[[Grid], Grid]]:
    """Choose a transform family and bind its per-task parameters."""

    family = rng.choice(FAMILIES)
    if family in _STATIC_FAMILIES:
        return family, _STATIC_FAMILIES[family]
    if family == "color_perm":
        colors = list(range(10))
        shuffled = colors[:]
        rng.shuffle(shuffled)
        mapping = dict(zip(colors, shuffled))
        return family, lambda g: _apply_color_map(g, mapping)
    if family == "color_swap":
        a, b = rng.sample(range(1, 10), 2)
        mapping = {a: b, b: a}
        return family, lambda g: _apply_color_map(g, mapping)
    if family == "translate_wrap":
        dr, dc = rng.choice(((0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (-1, 1)))
        return family, lambda g: _translate_wrap(g, dr, dc)
    if family == "border":
        color = rng.randint(1, 9)
        return family, lambda g: _border(g, color)
    # scale
    k = rng.choice((2, 3))
    return family, lambda g: _scale(g, k)


def _random_grid(rng: random.Random, min_dim: int, max_dim: int, palette: list[int]) -> Grid:
    """A random grid over a small palette with a mostly-zero background."""

    h = rng.randint(min_dim, max_dim)
    w = rng.randint(min_dim, max_dim)
    rows: list[tuple[int, ...]] = []
    for _ in range(h):
        row = tuple(
            rng.choice(palette) if rng.random() < 0.6 else 0 for _ in range(w)
        )
        rows.append(row)
    grid = tuple(rows)
    # Guarantee at least one non-zero cell so transforms are observable.
    if all(v == 0 for row in grid for v in row):
        grid = ((rng.choice(palette),) + grid[0][1:],) + grid[1:]
    return grid


def _fits(grid: Grid) -> bool:
    return 0 < len(grid) <= _MAX_GRID_DIM and 0 < len(grid[0]) <= _MAX_GRID_DIM


def generate_task(
    seed: int,
    *,
    min_dim: int = 3,
    max_dim: int = 8,
    num_train: int = 3,
    num_test: int = 1,
) -> ArcTask:
    """Generate one synthetic task: a single hidden transform over random grids."""

    rng = random.Random(seed)
    palette = sorted(rng.sample(range(1, 10), rng.randint(2, 4)))
    family, transform = _sample_transform(rng)

    def make_pair() -> ArcExample:
        for _ in range(20):
            grid = _random_grid(rng, min_dim, max_dim, palette)
            out = transform(grid)
            if _fits(out):
                return ArcExample(grid, out)
        # Fallback: a trivially-fitting small grid.
        grid = _random_grid(rng, min_dim, min_dim, palette)
        return ArcExample(grid, transform(grid))

    train = tuple(make_pair() for _ in range(num_train))
    test = tuple(make_pair() for _ in range(num_test))
    return ArcTask(task_id=f"synth-{family}-{seed}", train=train, test=test)


def generate_corpus(
    n: int,
    *,
    seed: int = 0,
    min_dim: int = 3,
    max_dim: int = 8,
    num_train: int = 3,
    num_test: int = 1,
) -> tuple[ArcTask, ...]:
    """Generate ``n`` deterministic synthetic tasks seeded from ``seed``."""

    return tuple(
        generate_task(
            seed * 1_000_003 + index,
            min_dim=min_dim,
            max_dim=max_dim,
            num_train=num_train,
            num_test=num_test,
        )
        for index in range(n)
    )
