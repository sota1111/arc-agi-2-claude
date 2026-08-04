"""Grid-tokenization SFT corpus formatting (SOT-2392).

The Kaggle kernel (``kaggle/kernel/submission.py``, SOT-2390) decodes a task by
prompting the offline LLM with a fixed template and parsing rows-of-digits back
into a grid.  For SFT-trained weights to be usable by that kernel, the training
prompts/completions must be *byte-identical in format* to what the kernel emits
at inference time.

This module reproduces that exact serialization (``grid_to_text`` /
``build_prompt``) and turns synthetic :class:`~arc_agi.models.ArcTask` objects
into ``{"prompt", "completion"}`` SFT records.  ``tests/test_sft.py`` asserts the
format matches ``submission._grid_to_text`` / ``submission._build_prompt`` so the
two never drift apart.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from arc_agi.models import ArcTask, Grid


def grid_to_text(grid: Grid | Sequence[Sequence[int]]) -> str:
    """Serialise a grid as newline-separated rows of contiguous colour digits.

    Mirrors ``submission._grid_to_text`` exactly.
    """

    return "\n".join("".join(str(value) for value in row) for row in grid)


def build_prompt(
    train: Sequence[tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]],
    test_input: Sequence[Sequence[int]],
) -> str:
    """Build the kernel's instruction prompt from train pairs + one test input.

    Mirrors ``submission._build_prompt`` exactly (same header, ordering, blank
    lines and trailing ``Test output:`` cue).
    """

    lines = [
        "You are solving an ARC (Abstraction and Reasoning Corpus) task.",
        "Each grid is written as rows of digits 0-9 (one row per line).",
        "Infer the transformation from the training examples and apply it to the",
        "test input. Reply with ONLY the output grid as rows of digits.",
        "",
    ]
    for index, (source, target) in enumerate(train, start=1):
        lines.append(f"Example {index} input:")
        lines.append(grid_to_text(source))
        lines.append(f"Example {index} output:")
        lines.append(grid_to_text(target))
        lines.append("")
    lines.append("Test input:")
    lines.append(grid_to_text(test_input))
    lines.append("Test output:")
    return "\n".join(lines)


def task_to_records(task: ArcTask) -> list[dict[str, str]]:
    """Emit one SFT ``{prompt, completion}`` record per test example.

    The prompt uses the same train pairs the kernel would show; the completion is
    the (known, synthetic) target grid serialised in the kernel's grid format.
    Test examples without an output are skipped (they cannot supervise).
    """

    train_pairs = [
        (example.input, example.output)
        for example in task.train
        if example.output is not None
    ]
    records: list[dict[str, str]] = []
    for test in task.test:
        if test.output is None:
            continue
        records.append(
            {
                "prompt": build_prompt(train_pairs, test.input),
                "completion": grid_to_text(test.output),
            }
        )
    return records


def iter_sft_records(tasks: Iterable[ArcTask]) -> Iterator[dict[str, str]]:
    """Flatten a corpus of tasks into a stream of SFT records."""

    for task in tasks:
        yield from task_to_records(task)


def write_jsonl(records: Iterable[dict[str, str]], path: str | Path) -> int:
    """Write records as JSONL; return the count written."""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")
            count += 1
    return count
