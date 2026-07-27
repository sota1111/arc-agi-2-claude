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


def _solve(task):
    attempts = []
    for test in task["test"]:
        # registry.json intentionally keeps identity as the incumbent champion.
        # Repeating the input in both allowed attempts makes the submitted
        # artifact exactly match that champion, rather than a rejected solver.
        prediction = test["input"]
        attempts.append({"attempt_1": prediction, "attempt_2": prediction})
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
