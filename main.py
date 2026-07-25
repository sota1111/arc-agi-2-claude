"""Offline, exec-compatible ARC Prize 2026 submission entry point.

This file is intentionally self-contained: Kaggle may execute its contents
without module-path globals, a stable working directory, network access, or
an installed copy of this repository.
"""

import glob
import json
import os


DEFAULT_CHALLENGE_PATHS = (
    "/kaggle/input/arc-prize-2026/arc-agi_test_challenges.json",
    "/kaggle/input/arc-prize-2026/arc-agi_test_challenges/arc-agi_test_challenges.json",
)
DEFAULT_OUTPUT_PATH = "/kaggle/working/submission.json"


def _challenge_path():
    override = os.environ.get("ARC_CHALLENGES_PATH")
    if override:
        return override
    for candidate in DEFAULT_CHALLENGE_PATHS:
        if os.path.isfile(candidate):
            return candidate
    matches = sorted(
        glob.glob("/kaggle/input/**/arc-agi_test_challenges.json", recursive=True)
    )
    if matches:
        return matches[0]
    raise FileNotFoundError(
        "arc-agi_test_challenges.json was not found under /kaggle/input"
    )


def _validate_grid(grid, task_id, example):
    if not isinstance(grid, list) or not grid or not all(
        isinstance(row, list) and row for row in grid
    ):
        raise ValueError(f"{task_id} {example} must be a non-empty grid")
    width = len(grid[0])
    if any(len(row) != width for row in grid):
        raise ValueError(f"{task_id} {example} must be rectangular")
    if any(
        not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 9
        for row in grid
        for value in row
    ):
        raise ValueError(f"{task_id} {example} contains an invalid colour")


def _rotate(grid):
    return [list(row) for row in zip(*grid[::-1])]


def _transpose(grid):
    return [list(row) for row in zip(*grid)]


def _flip_horizontal(grid):
    return [row[::-1] for row in grid]


def _flip_vertical(grid):
    return grid[::-1]


def _crop_nonzero(grid):
    cells = [
        (row, column)
        for row, values in enumerate(grid)
        for column, value in enumerate(values)
        if value != 0
    ]
    if not cells:
        return grid
    rows, columns = zip(*cells)
    return [
        row[min(columns) : max(columns) + 1]
        for row in grid[min(rows) : max(rows) + 1]
    ]


def _scale(grid, row_factor, column_factor):
    return [
        [value for value in row for _ in range(column_factor)]
        for row in grid
        for _ in range(row_factor)
    ]


def _tile(grid, row_factor, column_factor):
    return [row * column_factor for _ in range(row_factor) for row in grid]


def _colour_mapping(pairs, transform):
    mapping = {}
    for source, target in pairs:
        transformed = transform(source)
        if len(transformed) != len(target) or len(transformed[0]) != len(target[0]):
            return None
        for source_row, target_row in zip(transformed, target):
            for source_value, target_value in zip(source_row, target_row):
                if source_value in mapping and mapping[source_value] != target_value:
                    return None
                mapping[source_value] = target_value
    return mapping


def _programs(task):
    pairs = [(example["input"], example["output"]) for example in task["train"]]
    candidates = [
        lambda grid: grid,
        _rotate,
        lambda grid: _rotate(_rotate(grid)),
        lambda grid: _rotate(_rotate(_rotate(grid))),
        _flip_horizontal,
        _flip_vertical,
        _transpose,
        lambda grid: _flip_horizontal(_transpose(grid)),
        _crop_nonzero,
    ]
    first_input, first_output = pairs[0]
    if (
        len(first_output) % len(first_input) == 0
        and len(first_output[0]) % len(first_input[0]) == 0
    ):
        row_factor = len(first_output) // len(first_input)
        column_factor = len(first_output[0]) // len(first_input[0])
        if row_factor > 1 or column_factor > 1:
            candidates.extend(
                (
                    lambda grid, r=row_factor, c=column_factor: _scale(grid, r, c),
                    lambda grid, r=row_factor, c=column_factor: _tile(grid, r, c),
                )
            )
    for base in tuple(candidates):
        mapping = _colour_mapping(pairs, base)
        if mapping is not None:
            candidates.append(
                lambda grid, transform=base, colours=mapping: [
                    [colours.get(value, value) for value in row]
                    for row in transform(grid)
                ]
            )
    if all(output == first_output for _, output in pairs):
        candidates.append(lambda _grid, output=first_output: output)
    return [
        candidate
        for candidate in candidates
        if all(candidate(source) == target for source, target in pairs)
    ]


def _solve(task):
    programs = _programs(task)
    attempts = []
    for test in task["test"]:
        predictions = []
        for program in programs:
            prediction = program(test["input"])
            if prediction not in predictions:
                predictions.append(prediction)
            if len(predictions) == 2:
                break
        while len(predictions) < 2:
            predictions.append(test["input"])
        attempts.append({"attempt_1": predictions[0], "attempt_2": predictions[1]})
    return attempts


def build_submission(challenges):
    if not isinstance(challenges, dict):
        raise ValueError("challenge document must be an object keyed by task_id")
    submission = {}
    for task_id, task in challenges.items():
        if not isinstance(task, dict):
            raise ValueError(f"{task_id} must be an object")
        train = task.get("train")
        tests = task.get("test")
        if not isinstance(train, list) or not train:
            raise ValueError(f"{task_id} must contain at least one training pair")
        if not isinstance(tests, list) or not tests:
            raise ValueError(f"{task_id} must contain at least one test case")
        for index, example in enumerate(train):
            if not isinstance(example, dict) or "input" not in example or "output" not in example:
                raise ValueError(f"{task_id} train[{index}] must contain input and output")
            _validate_grid(example["input"], task_id, f"train[{index}].input")
            _validate_grid(example["output"], task_id, f"train[{index}].output")
        for index, example in enumerate(tests):
            if not isinstance(example, dict) or "input" not in example:
                raise ValueError(f"{task_id} test[{index}] must contain input")
            _validate_grid(example["input"], task_id, f"test[{index}].input")
        submission[task_id] = _solve(task)
    return submission


def main():
    with open(_challenge_path(), encoding="utf-8") as challenge_file:
        challenges = json.load(challenge_file)
    output_path = os.environ.get("ARC_SUBMISSION_PATH", DEFAULT_OUTPUT_PATH)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as submission_file:
        json.dump(build_submission(challenges), submission_file, separators=(",", ":"))
    print(f"wrote {len(challenges)} tasks to {output_path}")


if __name__ == "__main__":
    main()
