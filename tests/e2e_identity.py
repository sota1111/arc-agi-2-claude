"""Executable loader -> identity agent -> gate smoke test."""

from pathlib import Path

from arc_agi.data import load_tasks
from arc_agi.eval import GateConfig, IdentityAgent, run_screen_confirm

tasks = load_tasks(Path(__file__).parent / "fixtures")
decision = run_screen_confirm(
    IdentityAgent(),
    tasks,
    GateConfig(1, 1.0, 2, 0.3, z_score=1.0),
)
if not decision.passed:
    raise SystemExit("identity agent unexpectedly failed")
print("identity e2e: 2/2 tasks passed; fault 0")
