"""Strict loader for the public ARC-AGI JSON task format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from arc_agi.models import ArcExample, ArcTask, Grid


class TaskFormatError(ValueError):
    """Raised when a task does not conform to the ARC task schema."""


def _parse_grid(value: Any, location: str) -> Grid:
    if not isinstance(value, list) or not value:
        raise TaskFormatError(f"{location} must be a non-empty 2D array")
    rows: list[tuple[int, ...]] = []
    width: int | None = None
    for row_index, row in enumerate(value):
        if not isinstance(row, list) or not row:
            raise TaskFormatError(f"{location}[{row_index}] must be a non-empty row")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise TaskFormatError(f"{location} must be rectangular")
        parsed_row: list[int] = []
        for column_index, cell in enumerate(row):
            if type(cell) is not int or not 0 <= cell <= 9:
                raise TaskFormatError(
                    f"{location}[{row_index}][{column_index}] must be an integer from 0 to 9"
                )
            parsed_row.append(cell)
        rows.append(tuple(parsed_row))
    return tuple(rows)


def _parse_examples(value: Any, section: str, output_required: bool) -> tuple[ArcExample, ...]:
    if not isinstance(value, list) or not value:
        raise TaskFormatError(f"{section} must be a non-empty array")
    examples: list[ArcExample] = []
    for index, raw in enumerate(value):
        location = f"{section}[{index}]"
        if not isinstance(raw, dict) or "input" not in raw:
            raise TaskFormatError(f"{location} must contain input")
        if output_required and "output" not in raw:
            raise TaskFormatError(f"{location} must contain output")
        output = _parse_grid(raw["output"], f"{location}.output") if "output" in raw else None
        examples.append(ArcExample(_parse_grid(raw["input"], f"{location}.input"), output))
    return tuple(examples)


def load_task(path: str | Path) -> ArcTask:
    """Load and validate one ARC task JSON file."""

    task_path = Path(path)
    try:
        raw = json.loads(task_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TaskFormatError(f"cannot read {task_path}: {error}") from error
    if not isinstance(raw, dict) or "train" not in raw or "test" not in raw:
        raise TaskFormatError("task must contain train and test arrays")
    return ArcTask(
        task_id=task_path.stem,
        train=_parse_examples(raw["train"], "train", output_required=True),
        test=_parse_examples(raw["test"], "test", output_required=False),
    )


def load_tasks(path: str | Path) -> tuple[ArcTask, ...]:
    """Load all JSON tasks in a directory in deterministic filename order."""

    directory = Path(path)
    if not directory.is_dir():
        raise TaskFormatError(f"{directory} is not a directory")
    return tuple(load_task(task_path) for task_path in sorted(directory.glob("*.json")))
