"""Per-task test-time-training augmentation + voting core (SOT-2391).

The ARC-Prize-2025 winning recipe's score-bearing pillar is *per-task* test-time
training: for each puzzle, reset a LoRA adapter, expand that task's train
demonstrations with label-preserving augmentations (the dihedral-8 grid symmetries
and colour permutations), fine-tune the adapter for a few steps, then decode the
test input under several augmentations and vote the inverse-mapped predictions.

This module is the *pure-Python* half of that recipe — the augmentation algebra,
the leave-one-out training-record construction, and the majority vote.  It has no
third-party dependency (no torch), so it stays inside the ``lint``/``typecheck``/
``unittest`` gates.  The GPU half (loading the SFT base, attaching/fine-tuning the
per-task LoRA, generating) lives in ``eval/ttt_agent.py`` (runnable, heavy deps),
mirroring how ``arc_agi/sft.py`` (gated) pairs with ``scripts/train_sft.py``.

Format invariant: prompts/completions are built with ``arc_agi.sft.build_prompt`` /
``grid_to_text``, which ``tests/test_sft.py`` drift-guards to be byte-identical to
the Kaggle kernel (``submission._build_prompt`` / ``_grid_to_text``).  So the
augmented TTT training data and the inference prompts are in the exact format the
offline kernel decodes at submission time — the mechanism is exec-compatible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Sequence

from arc_agi.models import ArcTask, Grid
from arc_agi.sft import build_prompt, grid_to_text

GridLike = Sequence[Sequence[int]]


def _as_grid(grid: GridLike) -> Grid:
    return tuple(tuple(int(value) for value in row) for row in grid)


# --------------------------------------------------------------------------- #
# Dihedral-8 grid symmetries.  Each is paired with its exact inverse so a       #
# decoded prediction can be mapped back to the un-augmented frame.              #
# --------------------------------------------------------------------------- #
def _identity(grid: Grid) -> Grid:
    return grid


def _flip_h(grid: Grid) -> Grid:
    """Mirror left-right (reverse each row)."""

    return tuple(tuple(reversed(row)) for row in grid)


def _flip_v(grid: Grid) -> Grid:
    """Mirror top-bottom (reverse row order)."""

    return tuple(reversed(grid))


def _rot180(grid: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in reversed(grid))


def _rot90(grid: Grid) -> Grid:
    """Rotate clockwise 90 degrees."""

    return tuple(
        tuple(grid[r][c] for r in range(len(grid) - 1, -1, -1))
        for c in range(len(grid[0]))
    )


def _rot270(grid: Grid) -> Grid:
    """Rotate counter-clockwise 90 degrees (inverse of ``_rot90``)."""

    return tuple(
        tuple(row[c] for row in grid)
        for c in range(len(grid[0]) - 1, -1, -1)
    )


def _transpose(grid: Grid) -> Grid:
    """Reflect across the main diagonal."""

    return tuple(tuple(row[c] for row in grid) for c in range(len(grid[0])))


def _anti_transpose(grid: Grid) -> Grid:
    """Reflect across the anti-diagonal (own inverse).

    Equivalent to ``rot180(transpose(grid))``: output has shape ``(w, h)`` with
    ``out[i][j] = grid[h-1-j][w-1-i]``.
    """

    h, w = len(grid), len(grid[0])
    return tuple(
        tuple(grid[h - 1 - j][w - 1 - i] for j in range(h))
        for i in range(w)
    )


# name -> (forward, inverse).  rot90/rot270 are mutual inverses; the rest are
# involutions (their own inverse).
DIHEDRAL: dict[str, tuple[Callable[[Grid], Grid], Callable[[Grid], Grid]]] = {
    "identity": (_identity, _identity),
    "rot90": (_rot90, _rot270),
    "rot180": (_rot180, _rot180),
    "rot270": (_rot270, _rot90),
    "flip_h": (_flip_h, _flip_h),
    "flip_v": (_flip_v, _flip_v),
    "transpose": (_transpose, _transpose),
    "anti_transpose": (_anti_transpose, _anti_transpose),
}
DIHEDRAL_NAMES: tuple[str, ...] = tuple(DIHEDRAL)


def _apply_color(grid: Grid, mapping: dict[int, int]) -> Grid:
    return tuple(tuple(mapping.get(value, value) for value in row) for row in grid)


def color_permutation(
    rng: random.Random, *, keep_background: bool = True
) -> tuple[dict[int, int], dict[int, int]]:
    """Return a (forward, inverse) colour bijection.

    With ``keep_background`` (default) colour 0 is fixed and 1-9 are permuted, so
    the background stays stable while foreground colours are relabelled — a
    label-preserving augmentation for colour-equivariant ARC rules.
    """

    colors = list(range(1, 10)) if keep_background else list(range(10))
    shuffled = colors[:]
    rng.shuffle(shuffled)
    forward = {src: dst for src, dst in zip(colors, shuffled)}
    inverse = {dst: src for src, dst in zip(colors, shuffled)}
    return forward, inverse


@dataclass(frozen=True)
class Augmentation:
    """A composed (colour ∘ dihedral) grid augmentation with an exact inverse."""

    dihedral: str
    color_forward: dict[int, int]
    color_inverse: dict[int, int]

    @property
    def name(self) -> str:
        return self.dihedral

    def forward(self, grid: GridLike) -> Grid:
        transform, _ = DIHEDRAL[self.dihedral]
        return _apply_color(transform(_as_grid(grid)), self.color_forward)

    def invert(self, grid: GridLike) -> Grid:
        """Undo ``forward``: reverse the colour map, then the dihedral op."""

        _, inverse = DIHEDRAL[self.dihedral]
        return inverse(_apply_color(_as_grid(grid), self.color_inverse))


def make_augmentations(
    count: int, *, seed: int, keep_background: bool = True
) -> list[Augmentation]:
    """Build ``count`` deterministic augmentations.

    The first is always the identity view (dihedral=identity, no colour change) so
    the un-augmented task is always presented; the rest cycle the dihedral group
    with a fresh colour permutation each, giving diverse but reproducible views.
    """

    if count <= 0:
        return []
    rng = random.Random(seed)
    identity_map = {c: c for c in range(10)}
    augs = [Augmentation("identity", dict(identity_map), dict(identity_map))]
    for index in range(1, count):
        dihedral = DIHEDRAL_NAMES[index % len(DIHEDRAL_NAMES)]
        forward, inverse = color_permutation(rng, keep_background=keep_background)
        augs.append(Augmentation(dihedral, forward, inverse))
    return augs


def _train_pairs(task: ArcTask) -> list[tuple[Grid, Grid]]:
    return [
        (_as_grid(example.input), _as_grid(example.output))
        for example in task.train
        if example.output is not None
    ]


def ttt_records(task: ArcTask, augmentations: Sequence[Augmentation]) -> list[dict[str, str]]:
    """Leave-one-out per-task SFT records over the augmented train demonstrations.

    For each augmentation and each train pair, the prompt shows the *other* train
    pairs (augmented) plus the held pair's input; the completion is the held pair's
    output.  This turns a handful of demonstrations into many format-locked
    supervised examples the per-task LoRA fine-tunes on.
    """

    records: list[dict[str, str]] = []
    for aug in augmentations:
        aug_pairs = [(aug.forward(i), aug.forward(o)) for i, o in _train_pairs(task)]
        if not aug_pairs:
            continue
        for held in range(len(aug_pairs)):
            demos = [pair for index, pair in enumerate(aug_pairs) if index != held]
            if not demos:  # single-pair task: show the pair as its own demonstration
                demos = [aug_pairs[held]]
            query_input, query_output = aug_pairs[held]
            records.append(
                {
                    "prompt": build_prompt(demos, query_input),
                    "completion": grid_to_text(query_output),
                }
            )
    return records


def inference_prompts(
    task: ArcTask, test_input: GridLike, augmentations: Sequence[Augmentation]
) -> list[tuple[Augmentation, str]]:
    """Build one decode prompt per augmentation for a single test input."""

    prompts: list[tuple[Augmentation, str]] = []
    for aug in augmentations:
        aug_pairs = [(aug.forward(i), aug.forward(o)) for i, o in _train_pairs(task)]
        aug_input = aug.forward(test_input)
        prompts.append((aug, build_prompt(aug_pairs, aug_input)))
    return prompts


def vote(grids: Sequence[Grid | None]) -> Grid | None:
    """Majority vote over candidate grids; earliest candidate breaks ties.

    ``None`` entries (decode failures) are ignored.  Returns ``None`` only when
    every candidate failed to decode.
    """

    counts: dict[Grid, int] = {}
    first_seen: dict[Grid, int] = {}
    for index, grid in enumerate(grids):
        if grid is None:
            continue
        counts[grid] = counts.get(grid, 0) + 1
        first_seen.setdefault(grid, index)
    if not counts:
        return None
    return max(counts, key=lambda key: (counts[key], -first_seen[key]))
