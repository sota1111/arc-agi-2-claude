"""Diverse-primitive DSL ensemble + augmentation-voting test-time adaptation.

External-knowledge port (SOT-2352). Two proven ARC-AGI mechanisms are combined,
both re-implemented from scratch in exec-compatible pure Python (no I/O, globals,
``__file__``/cwd assumptions, network, or third-party deps):

1. **Diverse-primitive DSL + bounded compositional search** — the architecture
   behind the top program-synthesis ARC solvers (e.g. Icecuber's 2020 Kaggle
   winner, which stacked ~140 grid transforms under a depth-limited search).
   Here a library of *parametric, generalising* structural transforms (geometry,
   learned tiling/mirror layouts, symmetry repair, periodic completion, panel
   algebra, connected-component operations) is enumerated and filtered to the
   programs consistent with **every** train pair. Unlike SOT-2351's exact
   windowed lookup tables — which reproduced train and then overfit — these
   primitives generalise by construction (a program is a structural rule, not a
   memorised cell table).

2. **Test-time augmentation + voting (weightless TTT)** — the regularising idea
   from the MindsAI-style test-time-adaptation ensembles. Rather than trusting a
   single train-consistent program, the whole synthesis is re-run under a set of
   D4 / colour-permutation augmentations of the task; each augmentation votes on
   the test prediction (mapped back through the augmentation's inverse) and the
   majority grid wins. A program that only fits the raw orientation — the
   SOT-2351 overfitting failure mode — is outvoted by augmentation-invariant
   structure. This is a genuine per-task adaptation at test time and needs no
   trained weights.

The module is deterministic: given the same task and augmentation set it always
returns the same prediction. ``variant`` selects a different augmentation subset
(the deterministic analogue of a seed) so sign-stability can be confirmed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence

from arc_agi.models import Grid
from arc_agi.objects import extract_objects
from arc_agi.panels import infer_panels

Program = Callable[[Grid], Grid]
Pair = tuple[Grid, Grid]


# --------------------------------------------------------------------------- #
# Geometric primitives (parameter-free, colour-preserving bijections on shape).
# --------------------------------------------------------------------------- #
def identity(grid: Grid) -> Grid:
    return grid


def rot90(grid: Grid) -> Grid:
    return tuple(tuple(row) for row in zip(*grid[::-1], strict=True))


def rot180(grid: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in reversed(grid))


def rot270(grid: Grid) -> Grid:
    return tuple(tuple(row) for row in zip(*grid, strict=True))[::-1]


def transpose(grid: Grid) -> Grid:
    return tuple(tuple(row) for row in zip(*grid, strict=True))


def anti_transpose(grid: Grid) -> Grid:
    return tuple(tuple(row) for row in zip(*[r[::-1] for r in grid[::-1]], strict=True))


def flip_h(grid: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in grid)


def flip_v(grid: Grid) -> Grid:
    return tuple(reversed(grid))


# D4 group with explicit inverses, used for augmentation.
_D4: tuple[tuple[str, Program, Program], ...] = (
    ("e", identity, identity),
    ("r90", rot90, rot270),
    ("r180", rot180, rot180),
    ("r270", rot270, rot90),
    ("flip_h", flip_h, flip_h),
    ("flip_v", flip_v, flip_v),
    ("transpose", transpose, transpose),
    ("anti_transpose", anti_transpose, anti_transpose),
)

_GEOMETRY: tuple[Program, ...] = (
    identity,
    rot90,
    rot180,
    rot270,
    transpose,
    anti_transpose,
    flip_h,
    flip_v,
)


# --------------------------------------------------------------------------- #
# Grid helpers.
# --------------------------------------------------------------------------- #
def _shape(grid: Grid) -> tuple[int, int]:
    return (len(grid), len(grid[0]) if grid else 0)


def _background(grid: Grid) -> int:
    """Most common colour (ARC background), 0 preferred on ties."""

    counts = Counter(value for row in grid for value in row)
    if not counts:
        return 0
    best = max(counts.values())
    winners = [colour for colour, count in counts.items() if count == best]
    return 0 if 0 in winners else min(winners)


def _crop_to_content(grid: Grid, background: int | None = None) -> Grid:
    bg = _background(grid) if background is None else background
    cells = [
        (r, c)
        for r, row in enumerate(grid)
        for c, value in enumerate(row)
        if value != bg
    ]
    if not cells:
        return grid
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
    return tuple(row[left : right + 1] for row in grid[top : bottom + 1])


def _colour_map(pairs: Sequence[Pair], transform: Program) -> dict[int, int] | None:
    mapping: dict[int, int] = {}
    for source, target in pairs:
        try:
            moved = transform(source)
        except (IndexError, ValueError):
            return None
        if _shape(moved) != _shape(target):
            return None
        for mrow, trow in zip(moved, target, strict=True):
            for mvalue, tvalue in zip(mrow, trow, strict=True):
                if mapping.setdefault(mvalue, tvalue) != tvalue:
                    return None
    return mapping


# --------------------------------------------------------------------------- #
# Program generators. Each takes the train pairs and yields candidate programs
# whose parameters are inferred from train; the caller filters by consistency.
# --------------------------------------------------------------------------- #
def _geometry_programs(pairs: Sequence[Pair]) -> Iterable[Program]:
    yield from _GEOMETRY
    for base in _GEOMETRY:
        mapping = _colour_map(pairs, base)
        if mapping:
            yield lambda g, t=base, m=mapping: tuple(
                tuple(m.get(v, v) for v in row) for row in t(g)
            )


def _crop_programs(pairs: Sequence[Pair]) -> Iterable[Program]:
    yield lambda g: _crop_to_content(g)
    yield lambda g: _crop_to_content(g, 0)


def _scale_tile_programs(pairs: Sequence[Pair]) -> Iterable[Program]:
    si, so = _shape(pairs[0][0]), _shape(pairs[0][1])
    if si[0] == 0 or si[1] == 0:
        return
    # Upscale: output is an (a, b) multiple of input.
    if so[0] % si[0] == 0 and so[1] % si[1] == 0:
        a, b = so[0] // si[0], so[1] // si[1]
        if (a, b) != (1, 1):
            yield lambda g, a=a, b=b: tuple(
                tuple(v for v in row for _ in range(b)) for row in g for _ in range(a)
            )  # nearest-neighbour scale
            yield lambda g, a=a, b=b: tuple(
                tuple(row * b) for _ in range(a) for row in g
            )  # tile
    # Downscale: input is an (a, b) multiple of output (uniform blocks).
    if si[0] % so[0] == 0 and si[1] % so[1] == 0 and so[0] and so[1]:
        a, b = si[0] // so[0], si[1] // so[1]
        if (a, b) != (1, 1):
            yield lambda g, a=a, b=b: _downscale(g, a, b)


def _downscale(grid: Grid, a: int, b: int) -> Grid:
    out: list[tuple[int, ...]] = []
    for r in range(0, len(grid), a):
        row: list[int] = []
        for c in range(0, len(grid[0]), b):
            block = {grid[i][j] for i in range(r, r + a) for j in range(c, c + b)}
            if len(block) != 1:
                raise ValueError("non-uniform block")
            row.append(next(iter(block)))
        out.append(tuple(row))
    return tuple(out)


def _mirror_layout_programs(pairs: Sequence[Pair]) -> Iterable[Program]:
    """Output is an (a x b) block layout, each block a D4 image of the input.

    Covers the classic ARC ``fractal``/mirror-tiling family: the block-transform
    assignment is inferred from the first train pair and validated by the caller.
    """

    si, so = _shape(pairs[0][0]), _shape(pairs[0][1])
    if si[0] == 0 or si[1] == 0:
        return
    if so[0] % si[0] != 0 or so[1] % si[1] != 0:
        return
    a, b = so[0] // si[0], so[1] // si[1]
    if (a, b) == (1, 1) or a > 4 or b > 4:
        return
    src, dst = pairs[0]
    h, w = si
    variants = [(name, fn) for name, fn, _ in _D4]
    layout: list[list[Program]] = []
    for br in range(a):
        row_progs: list[Program] = []
        for bc in range(b):
            block = tuple(
                tuple(dst[br * h + i][bc * w + j] for j in range(w)) for i in range(h)
            )
            match = next(
                (fn for _, fn in variants if _safe(fn, src) == block), None
            )
            if match is None:
                return  # not a pure D4 layout
            row_progs.append(match)
        layout.append(row_progs)

    def build(g: Grid, layout=layout) -> Grid:
        blocks = [[fn(g) for fn in row] for row in layout]
        bh, bw = _shape(blocks[0][0])
        return tuple(
            tuple(
                blocks[i // bh][j // bw][i % bh][j % bw]
                for j in range(bw * len(blocks[0]))
            )
            for i in range(bh * len(blocks))
        )

    yield build


def _safe(fn: Program, grid: Grid) -> Grid | None:
    try:
        return fn(grid)
    except (IndexError, ValueError):
        return None


# ---- Symmetry repair (occlusion completion) ------------------------------- #
def _symmetry_maps(h: int, w: int) -> Iterable[Callable[[int, int], tuple[int, int]]]:
    yield lambda r, c: (r, w - 1 - c)  # mirror L-R
    yield lambda r, c: (h - 1 - r, c)  # mirror T-B
    yield lambda r, c: (h - 1 - r, w - 1 - c)  # 180
    if h == w:
        yield lambda r, c: (c, r)  # transpose
        yield lambda r, c: (w - 1 - c, h - 1 - r)  # anti-transpose


def _repair_with_symmetry(grid: Grid, noise: int) -> Grid | None:
    h, w = _shape(grid)
    known = [[grid[r][c] for c in range(w)] for r in range(h)]
    active = [m for m in _symmetry_maps(h, w)]
    # keep only symmetries consistent on the non-noise cells
    good = []
    for m in active:
        ok = True
        for r in range(h):
            for c in range(w):
                mr, mc = m(r, c)
                a, b = grid[r][c], grid[mr][mc]
                if a != noise and b != noise and a != b:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            good.append(m)
    if not good:
        return None
    changed = False
    for r in range(h):
        for c in range(w):
            if known[r][c] != noise:
                continue
            for m in good:
                mr, mc = m(r, c)
                if grid[mr][mc] != noise:
                    known[r][c] = grid[mr][mc]
                    changed = True
                    break
    if not changed or any(noise in row for row in known):
        return None
    return tuple(tuple(row) for row in known)


def _symmetry_programs(pairs: Sequence[Pair]) -> Iterable[Program]:
    # candidate noise colours: colours present in an input but absent in output
    src, dst = pairs[0]
    in_colours = {v for row in src for v in row}
    out_colours = {v for row in dst for v in row}
    noises = sorted(in_colours - out_colours) or sorted(in_colours)
    for noise in noises:
        yield lambda g, n=noise: _require(_repair_with_symmetry(g, n))
        # variant that returns only the occluded (previously-noise) region
        yield lambda g, n=noise: _occluded_region(g, n)


def _occluded_region(grid: Grid, noise: int) -> Grid:
    repaired = _repair_with_symmetry(grid, noise)
    if repaired is None:
        raise ValueError("no symmetry repair")
    cells = [
        (r, c)
        for r, row in enumerate(grid)
        for c, value in enumerate(row)
        if value == noise
    ]
    if not cells:
        raise ValueError("no occlusion")
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
    return tuple(row[left : right + 1] for row in repaired[top : bottom + 1])


def _require(grid: Grid | None) -> Grid:
    if grid is None:
        raise ValueError("program not applicable")
    return grid


# ---- Periodic tiling completion ------------------------------------------- #
def _periodic_programs(pairs: Sequence[Pair]) -> Iterable[Program]:
    src, dst = pairs[0]
    if _shape(src) != _shape(dst):
        return
    in_colours = {v for row in src for v in row}
    out_colours = {v for row in dst for v in row}
    noises = sorted(in_colours - out_colours)
    for noise in noises:
        yield lambda g, n=noise: _require(_complete_periodic(g, n))


def _complete_periodic(grid: Grid, noise: int) -> Grid | None:
    h, w = _shape(grid)
    period = _infer_period(grid, noise)
    if period is None:
        return None
    ph, pw = period
    tile: list[list[int | None]] = [[None] * pw for _ in range(ph)]
    for r in range(h):
        for c in range(w):
            if grid[r][c] == noise:
                continue
            cell = tile[r % ph][c % pw]
            if cell is None:
                tile[r % ph][c % pw] = grid[r][c]
            elif cell != grid[r][c]:
                return None
    if any(cell is None for row in tile for cell in row):
        return None
    return tuple(tuple(tile[r % ph][c % pw] for c in range(w)) for r in range(h))


def _infer_period(grid: Grid, noise: int) -> tuple[int, int] | None:
    """Smallest (ph, pw) < (h, w) on which the non-noise cells tile consistently."""

    h, w = _shape(grid)
    for ph in range(1, h + 1):
        for pw in range(1, w + 1):
            if ph == h and pw == w:
                continue
            if _period_pair_ok(grid, noise, ph, pw):
                return (ph, pw)
    return None


def _period_pair_ok(grid: Grid, noise: int, ph: int, pw: int) -> bool:
    h, w = _shape(grid)
    tile: dict[tuple[int, int], int] = {}
    for r in range(h):
        for c in range(w):
            if grid[r][c] == noise:
                continue
            key = (r % ph, c % pw)
            if key in tile and tile[key] != grid[r][c]:
                return False
            tile[key] = grid[r][c]
    return len(tile) > 0


# ---- Panel algebra --------------------------------------------------------- #
def _panel_programs(pairs: Sequence[Pair]) -> Iterable[Program]:
    for op in ("first", "last", "unique", "majority", "and", "or", "xor", "difference"):
        yield lambda g, op=op: infer_panels(g, op)


# ---- Connected-component operations ---------------------------------------- #
def _object_programs(pairs: Sequence[Pair]) -> Iterable[Program]:
    for connectivity in (4, 8):
        for mode in ("same_color", "nonzero"):
            yield lambda g, k=connectivity, m=mode: _keep_object(g, k, m, "largest")
            yield lambda g, k=connectivity, m=mode: _keep_object(g, k, m, "smallest")
            yield lambda g, k=connectivity, m=mode: _denoise(g, k, m)
            yield lambda g, k=connectivity, m=mode: _crop_largest(g, k, m)


def _keep_object(grid: Grid, connectivity: int, mode: str, which: str) -> Grid:
    objects = extract_objects(grid, connectivity=connectivity, mode=mode)  # type: ignore[arg-type]
    if not objects:
        raise ValueError("no objects")
    if which == "largest":
        target = max(objects, key=lambda o: (o.area, -o.bbox[0], -o.bbox[1]))
    else:
        target = min(objects, key=lambda o: (o.area, o.bbox[0], o.bbox[1]))
    bg = _background(grid)
    keep = {(r, c) for r, c, _ in target.cells}
    return tuple(
        tuple(grid[r][c] if (r, c) in keep else bg for c in range(len(grid[0])))
        for r in range(len(grid))
    )


def _crop_largest(grid: Grid, connectivity: int, mode: str) -> Grid:
    objects = extract_objects(grid, connectivity=connectivity, mode=mode)  # type: ignore[arg-type]
    if not objects:
        raise ValueError("no objects")
    target = max(objects, key=lambda o: (o.area, -o.bbox[0], -o.bbox[1]))
    return target.crop()


def _denoise(grid: Grid, connectivity: int, mode: str) -> Grid:
    objects = extract_objects(grid, connectivity=connectivity, mode=mode)  # type: ignore[arg-type]
    if len(objects) < 2:
        raise ValueError("nothing to denoise")
    sizes = Counter(o.area for o in objects)
    if len(sizes) < 2:
        raise ValueError("uniform sizes")
    smallest = min(sizes)
    bg = _background(grid)
    drop = {
        (r, c)
        for o in objects
        if o.area == smallest
        for r, c, _ in o.cells
    }
    return tuple(
        tuple(bg if (r, c) in drop else grid[r][c] for c in range(len(grid[0])))
        for r in range(len(grid))
    )


def _constant_programs(pairs: Sequence[Pair]) -> Iterable[Program]:
    first = pairs[0][1]
    if all(out == first for _, out in pairs):
        yield lambda g, out=first: out


_GENERATORS: tuple[Callable[[Sequence[Pair]], Iterable[Program]], ...] = (
    _geometry_programs,
    _scale_tile_programs,
    _mirror_layout_programs,
    _symmetry_programs,
    _periodic_programs,
    _panel_programs,
    _object_programs,
    _crop_programs,
    _constant_programs,
)


# --------------------------------------------------------------------------- #
# Synthesis: enumerate, filter to train-consistent, optionally compose depth-2.
# --------------------------------------------------------------------------- #
def _consistent(program: Program, pairs: Sequence[Pair]) -> bool:
    try:
        return all(program(src) == dst for src, dst in pairs)
    except (IndexError, ValueError, KeyError):
        return False


def synthesize(
    pairs: Sequence[Pair], *, compose: bool = True, beam: int = 24
) -> list[Program]:
    """Return train-consistent programs, most-parametric first, deduped by test signature."""

    primitives: list[Program] = []
    for generator in _GENERATORS:
        try:
            for program in generator(pairs):
                primitives.append(program)
        except (IndexError, ValueError):
            continue

    selected: list[Program] = []
    signatures: set[tuple[Grid, ...]] = set()

    def _add(program: Program) -> None:
        if not _consistent(program, pairs):
            return
        try:
            signature = tuple(program(src) for src, _ in pairs)
        except (IndexError, ValueError, KeyError):
            return
        if signature in signatures:
            return
        signatures.add(signature)
        selected.append(program)

    for program in primitives:
        _add(program)

    if compose:
        # Depth-2: prune inner programs by their train-input signature.
        inners: list[Program] = []
        inner_sigs: set[tuple[Grid, ...]] = set()
        for program in primitives:
            try:
                sig = tuple(program(src) for src, _ in pairs)
            except (IndexError, ValueError, KeyError):
                continue
            if any(not g or not g[0] for g in sig) or sig in inner_sigs:
                continue
            inner_sigs.add(sig)
            inners.append(program)
            if len(inners) >= beam:
                break
        for inner in inners:
            for outer in primitives:
                _add(_compose(outer, inner))
    return selected


def _compose(outer: Program, inner: Program) -> Program:
    def composed(grid: Grid) -> Grid:
        return outer(inner(grid))

    return composed


# --------------------------------------------------------------------------- #
# Augmentation-voting test-time adaptation.
# --------------------------------------------------------------------------- #
def _colour_perms(pairs: Sequence[Pair], variant: int) -> list[tuple[dict[int, int], dict[int, int]]]:
    """A couple of deterministic non-background colour relabellings (0 fixed)."""

    colours = sorted(
        {v for src, dst in pairs for row in (src + dst) for v in row} - {0}
    )
    perms: list[tuple[dict[int, int], dict[int, int]]] = []
    if len(colours) >= 2:
        rotated = colours[1:] + colours[:1]
        fwd = {c: rotated[i] for i, c in enumerate(colours)}
        fwd[0] = 0
        inv = {v: k for k, v in fwd.items()}
        perms.append((fwd, inv))
    if variant % 2 == 1 and len(colours) >= 2:
        swapped = dict(zip(colours, colours[::-1]))
        swapped[0] = 0
        perms.append((swapped, {v: k for k, v in swapped.items()}))
    return perms


def _recolour(grid: Grid, mapping: dict[int, int]) -> Grid:
    return tuple(tuple(mapping.get(v, v) for v in row) for row in grid)


def _augmentations(pairs: Sequence[Pair], variant: int):
    """Yield (forward, inverse) grid bijections: D4 subset + colour perms.

    ``variant`` selects a deterministic subset (the seed analogue). variant 0
    uses the full D4 set; higher variants drop/rotate members so sign-stability
    across augmentation subsets can be confirmed.
    """

    d4 = list(_D4)
    if variant:
        rot = variant % len(d4)
        d4 = d4[rot:] + d4[:rot]
        if variant % 3 == 2:
            d4 = d4[: max(4, len(d4) - 2)]  # smaller subset
    for _, fwd, inv in d4:
        yield (fwd, inv)
    for fwd_map, inv_map in _colour_perms(pairs, variant):
        yield (
            lambda g, m=fwd_map: _recolour(g, m),
            lambda g, m=inv_map: _recolour(g, m),
        )


def predict(
    train: Sequence[Pair], test_input: Grid, *, variant: int = 0
) -> tuple[Grid, Grid]:
    """Return two attempt grids for ``test_input`` via augmentation voting."""

    votes: Counter[Grid] = Counter()
    order: dict[Grid, int] = {}
    tick = 0
    for forward, inverse in _augmentations(train, variant):
        aug_train = [(forward(src), forward(dst)) for src, dst in train]
        aug_input = forward(test_input)
        programs = synthesize(aug_train)
        seen: set[Grid] = set()
        for rank, program in enumerate(programs[:2]):
            moved = _safe(program, aug_input)
            if moved is None:
                continue
            back = _safe(inverse, moved)
            if back is None or back == test_input:
                continue
            if back in seen:
                continue
            seen.add(back)
            weight = 2 if rank == 0 else 1
            votes[back] += weight
            order.setdefault(back, tick)
            tick += 1
    if not votes:
        return (test_input, test_input)
    ranked = sorted(votes, key=lambda g: (-votes[g], order[g]))
    first = ranked[0]
    second = ranked[1] if len(ranked) > 1 else test_input
    return (first, second)
