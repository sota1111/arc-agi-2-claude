"""SFT-base vs identity screen->confirm gate on an ARC task directory (SOT-2392).

Usage:
    python -m eval.run_sft <tasks_dir> [--model-dir DIR] [--screen-size 20]
        [--confirm-size 120] [--out results.json]

With ``--model-dir`` the offline SFT base is loaded through the kernel and scored
against identity; without it (or if the model cannot load) the SFT agent degrades
to identity, which the gate records as a tie (non-promotion).  Also supports
``--synthetic N`` to score the in-distribution synthetic split as pipeline
evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc_agi.data import load_tasks  # noqa: E402
from arc_agi.eval import GateConfig, IdentityAgent, run_comparison_gate  # noqa: E402
from arc_agi.synth import generate_corpus  # noqa: E402
from eval.sft_agent import SftAgent, build_generate  # noqa: E402


def _summary(decision) -> dict:
    candidate_confirm = decision.candidate.confirm
    baseline_confirm = decision.baseline.confirm
    return {
        "passed": decision.passed,
        "stage": decision.stage,
        "reason": decision.reason,
        "screen": {
            "candidate_passed": decision.candidate.screen.passed_tasks,
            "identity_passed": decision.baseline.screen.passed_tasks,
            "tasks": decision.candidate.screen.total_tasks,
        },
        "confirm": None
        if candidate_confirm is None
        else {
            "candidate_passed": candidate_confirm.passed_tasks,
            "identity_passed": (
                baseline_confirm.passed_tasks
                if baseline_confirm is not None
                else decision.baseline.screen.passed_tasks
            ),
            "tasks": candidate_confirm.total_tasks,
            "candidate_wilson_lower_bound": decision.candidate.confirm_lower_bound,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="?", help="directory of ARC task JSON files")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--screen-size", type=int, default=20)
    parser.add_argument("--confirm-size", type=int, default=None)
    parser.add_argument("--synthetic", type=int, default=0,
                        help="score N synthetic held-out tasks instead of a directory")
    parser.add_argument("--synthetic-seed", type=int, default=999999)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.synthetic:
        tasks = generate_corpus(args.synthetic, seed=args.synthetic_seed)
    else:
        if not args.tasks:
            parser.error("provide a tasks directory or --synthetic N")
        tasks = load_tasks(args.tasks)

    generate, kernel = build_generate(args.model_dir)
    mode = "sft-base" if generate is not None else "identity(no-model)"
    print(f"[run_sft] tasks={len(tasks)} mode={mode} model_dir={args.model_dir}", flush=True)

    confirm_size = args.confirm_size or len(tasks)
    config = GateConfig(
        screen_size=min(args.screen_size, confirm_size),
        screen_min_accuracy=0.0,
        confirm_size=confirm_size,
        confirm_min_lower_bound=0.0,
    )
    decision = run_comparison_gate(SftAgent(generate, kernel), IdentityAgent(), tasks, config)
    result = _summary(decision)
    result["mode"] = mode
    result["model_dir"] = args.model_dir
    result["num_tasks"] = len(tasks)
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if decision.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
