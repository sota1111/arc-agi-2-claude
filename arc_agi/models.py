"""Typed data models for ARC-AGI tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

Grid: TypeAlias = tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class ArcExample:
    """One input/output example. Test outputs may be unavailable."""

    input: Grid
    output: Grid | None = None


@dataclass(frozen=True)
class ArcTask:
    """An ARC task and the source identifier used in reports."""

    task_id: str
    train: tuple[ArcExample, ...]
    test: tuple[ArcExample, ...]
