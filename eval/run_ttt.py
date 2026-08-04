"""Per-task-LoRA-TTT vs identity screen->confirm gate (SOT-2391).

Usage:
    python -m eval.run_ttt <tasks_dir> --base-dir <SFT_BASE_DIR> \
        [--screen-size 20] [--confirm-size 120] [--ttt-steps 32] \
        [--num-train-aug 8] [--num-infer-aug 6] [--limit N] [--out results.json]

With ``--base-dir`` the offline SFT base is loaded and per-task test-time-trained
through ``eval/ttt_agent.py``; without it (or with no GPU) the TTT agent degrades
to identity, which the gate records as a tie (non-promotion).  The gate compares
the candidate's Wilson lower bound against identity accuracy on the fixed confirm
cohort — identity scores 0/120, so promotion requires the TTT candidate to solve
at least one evaluation task with confidence.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc_agi.data import load_tasks  # noqa: E402
from arc_agi.eval import GateConfig, IdentityAgent, run_comparison_gate  # noqa: E402
from eval.ttt_agent import TttAgent, TttConfig  # noqa: E402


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
    parser.add_argument("tasks", help="directory of ARC task JSON files")
    parser.add_argument("--base-dir", default=None, help="merged SFT-base model dir")
    parser.add_argument("--screen-size", type=int, default=20)
    parser.add_argument("--confirm-size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0, help="cap total tasks (smoke)")
    parser.add_argument("--ttt-steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--num-train-aug", type=int, default=8)
    parser.add_argument("--num-infer-aug", type=int, default=6)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    if args.limit:
        tasks = tasks[: args.limit]

    config = TttConfig(
        lora_r=args.lora_r,
        lr=args.lr,
        ttt_steps=args.ttt_steps,
        batch_size=args.batch_size,
        num_train_aug=args.num_train_aug,
        num_infer_aug=args.num_infer_aug,
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    agent = TttAgent(args.base_dir, config)
    mode = "ttt" if agent._enabled else "identity(no-model)"
    confirm_size = args.confirm_size or len(tasks)
    print(
        f"[run_ttt] tasks={len(tasks)} mode={mode} base_dir={args.base_dir} "
        f"ttt_steps={args.ttt_steps} infer_aug={args.num_infer_aug} "
        f"screen={args.screen_size} confirm={confirm_size}",
        flush=True,
    )

    gate_config = GateConfig(
        screen_size=min(args.screen_size, confirm_size),
        screen_min_accuracy=0.0,
        confirm_size=confirm_size,
        confirm_min_lower_bound=0.0,
    )
    start = time.time()
    decision = run_comparison_gate(agent, IdentityAgent(), tasks, gate_config)
    elapsed = time.time() - start

    result = _summary(decision)
    result["mode"] = mode
    result["base_dir"] = args.base_dir
    result["num_tasks"] = len(tasks)
    result["elapsed_seconds"] = round(elapsed, 1)
    result["config"] = {
        "ttt_steps": args.ttt_steps,
        "num_train_aug": args.num_train_aug,
        "num_infer_aug": args.num_infer_aug,
        "lora_r": args.lora_r,
        "lr": args.lr,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if decision.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
