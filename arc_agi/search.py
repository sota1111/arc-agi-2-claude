"""Deterministic bounded composition helpers for the rule-based ARC DSL."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from arc_agi.models import Grid

Program = Callable[[Grid], Grid]


def bounded_depth_two(
    primitives: Sequence[Program],
    training_pairs: Sequence[tuple[Grid, Grid]],
    *,
    beam_width: int = 48,
    candidate_limit: int = 256,
) -> tuple[Program, ...]:
    """Return train-consistent ``outer(inner(grid))`` programs.

    Inner programs are pruned by their complete training signature.  This makes
    equivalent transforms occupy one beam slot and gives a deterministic upper
    bound to both the beam and the number of returned compositions.
    """

    beam: list[Program] = []
    signatures: set[tuple[Grid, ...]] = set()
    for primitive in primitives:
        try:
            signature = tuple(primitive(source) for source, _ in training_pairs)
        except (IndexError, ValueError):
            continue
        if not signature or any(not grid or not grid[0] for grid in signature):
            continue
        if signature in signatures:
            continue
        signatures.add(signature)
        beam.append(primitive)
        if len(beam) >= beam_width:
            break

    composed: list[Program] = []
    for inner in beam:
        for outer in primitives:
            candidate = _compose(outer, inner)
            try:
                if not all(
                    candidate(source) == target for source, target in training_pairs
                ):
                    continue
            except (IndexError, ValueError):
                continue
            composed.append(candidate)
            if len(composed) >= candidate_limit:
                return tuple(composed)
    return tuple(composed)


def bounded_depth_three(
    primitives: Sequence[Program],
    training_pairs: Sequence[tuple[Grid, Grid]],
    *,
    beam_width: int = 24,
    candidate_limit: int = 32,
    node_budget: int = 6000,
) -> tuple[Program, ...]:
    """Return train-consistent ``outer(mid(inner(grid)))`` programs.

    Depth-3 is guarded three ways so it stays deterministic and finishes within
    Kaggle's runtime: a signature-pruned ``beam_width`` on the depth-2 prefixes
    ``mid(inner(grid))`` (equivalent transforms share one slot), a
    ``candidate_limit`` on returned programs, and a deterministic ``node_budget``
    on the total number of depth-3 compositions verified. No wall-clock is used
    for the cutoff, so results do not depend on machine speed.

    The SOT-2350 diagnosis found depth alone cannot fit the current families, so
    this exists to reach genuinely 3-stage tasks (extract -> transform -> place)
    once the object/neighbourhood primitives widen the vocabulary.
    """

    prefixes: list[Program] = []
    signatures: set[tuple[Grid, ...]] = set()
    for inner in primitives:
        for mid in primitives:
            prefix = _compose(mid, inner)
            try:
                signature = tuple(prefix(source) for source, _ in training_pairs)
            except (IndexError, ValueError):
                continue
            if not signature or any(not grid or not grid[0] for grid in signature):
                continue
            if signature in signatures:
                continue
            signatures.add(signature)
            prefixes.append(prefix)
            if len(prefixes) >= beam_width:
                break
        if len(prefixes) >= beam_width:
            break

    composed: list[Program] = []
    nodes = 0
    for prefix in prefixes:
        for outer in primitives:
            if nodes >= node_budget:
                return tuple(composed)
            nodes += 1
            candidate = _compose(outer, prefix)
            try:
                if not all(
                    candidate(source) == target for source, target in training_pairs
                ):
                    continue
            except (IndexError, ValueError):
                continue
            composed.append(candidate)
            if len(composed) >= candidate_limit:
                return tuple(composed)
    return tuple(composed)


def _compose(outer: Program, inner: Program) -> Program:
    def composed(grid: Grid) -> Grid:
        return outer(inner(grid))

    return composed
