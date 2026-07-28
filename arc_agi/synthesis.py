"""Bounded, example-directed hypothesis synthesis for ARC grids."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from time import monotonic

from arc_agi.models import Grid

Program = Callable[[Grid], Grid]


@dataclass(frozen=True)
class SynthesisConfig:
    """Hard limits for the CPU-only search."""

    max_hypotheses: int = 96
    max_seconds: float = 0.25
    max_description_length: int = 4

    def __post_init__(self) -> None:
        if (
            self.max_hypotheses <= 0
            or self.max_seconds <= 0
            or self.max_description_length <= 0
        ):
            raise ValueError("synthesis bounds must be positive")


@dataclass(frozen=True)
class SynthesisResult:
    programs: tuple[Program, ...]
    considered: int
    exhausted: bool


@dataclass(frozen=True)
class _Hypothesis:
    description: tuple[str, ...]
    program: Program


def synthesize(
    pairs: Sequence[tuple[Grid, Grid]], config: SynthesisConfig
) -> SynthesisResult:
    """Infer parameters from examples, then retain exact train-consistent programs.

    Unlike the legacy DSL enumeration, templates are instantiated from observed
    input/output shape and colour constraints. Search order is description-length
    first and all resource bounds are explicit.
    """

    started = monotonic()
    selected: list[Program] = []
    signatures: set[tuple[Grid, ...]] = set()
    considered = 0
    exhausted = False
    hypotheses = sorted(
        _derive_hypotheses(pairs), key=lambda item: (len(item.description), item.description)
    )
    for hypothesis in hypotheses:
        if considered >= config.max_hypotheses or monotonic() - started >= config.max_seconds:
            exhausted = True
            break
        if len(hypothesis.description) > config.max_description_length:
            continue
        considered += 1
        try:
            outputs = tuple(hypothesis.program(source) for source, _ in pairs)
        except (IndexError, ValueError):
            continue
        if outputs != tuple(target for _, target in pairs) or outputs in signatures:
            continue
        signatures.add(outputs)
        selected.append(hypothesis.program)
        if len(selected) == 2:
            break
    return SynthesisResult(tuple(selected), considered, exhausted)


def _derive_hypotheses(pairs: Sequence[tuple[Grid, Grid]]) -> Iterable[_Hypothesis]:
    transforms: tuple[tuple[str, Program], ...] = (
        ("identity", lambda grid: grid),
        ("rotate90", lambda grid: _rotate(grid)),
        ("rotate180", lambda grid: _rotate(_rotate(grid))),
        ("rotate270", lambda grid: _rotate(_rotate(_rotate(grid)))),
        ("flip-h", lambda grid: tuple(tuple(reversed(row)) for row in grid)),
        ("flip-v", lambda grid: tuple(reversed(grid))),
        ("transpose", lambda grid: _transpose(grid)),
        ("anti-transpose", lambda grid: _rotate(_rotate(_transpose(grid)))),
    )
    for name, transform in transforms:
        mapping = _infer_colour_mapping(pairs, transform)
        if mapping is not None:
            yield _Hypothesis(
                ("geometry", name, "colour-map"),
                lambda grid, base=transform, colours=mapping: _recolour(
                    base(grid), colours
                ),
            )

    first_source, first_target = pairs[0]
    input_shape = (len(first_source), len(first_source[0]))
    output_shape = (len(first_target), len(first_target[0]))
    if all(
        len(source) == input_shape[0]
        and len(source[0]) == input_shape[1]
        and len(target) == output_shape[0]
        and len(target[0]) == output_shape[1]
        for source, target in pairs
    ):
        if output_shape[0] % input_shape[0] == 0 and output_shape[1] % input_shape[1] == 0:
            rows = output_shape[0] // input_shape[0]
            columns = output_shape[1] // input_shape[1]
            if rows > 1 or columns > 1:
                for name, repeat in (
                    ("scale", _scale),
                    ("tile", _tile),
                ):
                    base = lambda grid, fn=repeat, r=rows, c=columns: fn(grid, r, c)
                    mapping = _infer_colour_mapping(pairs, base)
                    if mapping is not None:
                        yield _Hypothesis(
                            ("repetition", name, f"{rows}x{columns}", "colour-map"),
                            lambda grid, fn=base, colours=mapping: _recolour(
                                fn(grid), colours
                            ),
                        )

    if all(target == first_target for _, target in pairs):
        yield _Hypothesis(
            ("output-constraint", "constant"),
            lambda _grid, output=first_target: output,
        )


def _infer_colour_mapping(
    pairs: Sequence[tuple[Grid, Grid]], transform: Program
) -> dict[int, int] | None:
    mapping: dict[int, int] = {}
    for source, target in pairs:
        try:
            candidate = transform(source)
        except (IndexError, ValueError):
            return None
        if len(candidate) != len(target) or len(candidate[0]) != len(target[0]):
            return None
        for source_row, target_row in zip(candidate, target, strict=True):
            for source_value, target_value in zip(source_row, target_row, strict=True):
                previous = mapping.setdefault(source_value, target_value)
                if previous != target_value:
                    return None
    return mapping


def _rotate(grid: Grid) -> Grid:
    return tuple(tuple(row) for row in zip(*grid[::-1], strict=True))


def _transpose(grid: Grid) -> Grid:
    return tuple(tuple(row) for row in zip(*grid, strict=True))


def _recolour(grid: Grid, mapping: dict[int, int]) -> Grid:
    return tuple(tuple(mapping.get(value, value) for value in row) for row in grid)


def _scale(grid: Grid, rows: int, columns: int) -> Grid:
    return tuple(
        tuple(value for value in row for _ in range(columns))
        for row in grid
        for _ in range(rows)
    )


def _tile(grid: Grid, rows: int, columns: int) -> Grid:
    return tuple(tuple(row * columns) for _ in range(rows) for row in grid)
