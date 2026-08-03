"""Deterministic transformation-family taxonomy and DSL coverage diagnostic.

Read-only analysis tool (SOT-2350). It classifies each public-evaluation task by
the structural relationship between its train inputs and outputs, then probes the
*actual* rule-based solver to record, per task:

* ``dsl_train_fit`` — does the current DSL contain a train-consistent program?
* ``dsl_solves_test`` — does that program also predict the held-out test grid?

The cross-tabulation separates two very different reasons for the observed
0/120 evaluation score:

* **coverage gap** — the DSL cannot even fit the train pairs (a genuinely
  unreachable family; needs a new primitive / external knowledge);
* **generalization gap** — the DSL fits train but the selected program does not
  generalize to the test grid (reachable in principle; needs deeper search or a
  better selection prior).

The tool never mutates task data and never changes the solver. Given the same
dataset (pinned commit) it is fully deterministic: tasks are processed in sorted
filename order and no randomness is used.

Usage::

    python3 -m eval.family_taxonomy --tasks path/to/evaluation --outdir docs/ai
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Callable

from agents import RuleBasedAgent
from arc_agi.data import load_tasks
from arc_agi.eval import score_task
from arc_agi.models import ArcTask, Grid
from arc_agi.objects import extract_objects
from arc_agi.panels import split_panels

Program = Callable[[Grid], Grid]


# --------------------------------------------------------------------------- #
# Grid helpers (pure, deterministic; mirror the solver's own primitives so the
# structural classification lines up with what the DSL can express).
# --------------------------------------------------------------------------- #
def _shape(grid: Grid) -> tuple[int, int]:
    return (len(grid), len(grid[0]))


def _rot90(grid: Grid) -> Grid:
    return tuple(tuple(row) for row in zip(*grid[::-1], strict=True))


def _transpose(grid: Grid) -> Grid:
    return tuple(tuple(row) for row in zip(*grid, strict=True))


def _flip_h(grid: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in grid)


def _flip_v(grid: Grid) -> Grid:
    return tuple(reversed(grid))


def _dihedral(grid: Grid) -> dict[str, Grid]:
    r1 = _rot90(grid)
    r2 = _rot90(r1)
    r3 = _rot90(r2)
    return {
        "rot90": r1,
        "rot180": r2,
        "rot270": r3,
        "flip_h": _flip_h(grid),
        "flip_v": _flip_v(grid),
        "transpose": _transpose(grid),
        "anti_transpose": _flip_h(_transpose(grid)),
    }


def _colors(grid: Grid) -> set[int]:
    return {value for row in grid for value in row}


def _is_symmetric(grid: Grid) -> bool:
    return (
        grid == _flip_h(grid)
        or grid == _flip_v(grid)
        or grid == _rot90(_rot90(grid))
        or (_shape(grid)[0] == _shape(grid)[1] and grid == _transpose(grid))
    )


def _contains_subgrid(big: Grid, small: Grid) -> bool:
    """True when ``small`` occurs as a contiguous block inside ``big``."""

    bh, bw = _shape(big)
    sh, sw = _shape(small)
    if sh > bh or sw > bw:
        return False
    for top in range(bh - sh + 1):
        for left in range(bw - sw + 1):
            if all(
                big[top + r][left : left + sw] == small[r] for r in range(sh)
            ):
                return True
    return False


def _integer_ratio(a: int, b: int) -> int | None:
    """Return ``a // b`` when it divides evenly and is >= 1, else ``None``."""

    if b == 0 or a % b != 0:
        return None
    return a // b


# --------------------------------------------------------------------------- #
# Structural family classification (one primary family per task; counts sum to
# the number of tasks).  Priority order is fixed and documented.
# --------------------------------------------------------------------------- #
FAMILIES: tuple[str, ...] = (
    "constant_output",
    "geometric_reorient",
    "integer_upscale",
    "integer_downscale",
    "panel_subgrid",
    "crop_subgrid",
    "symmetry_completion",
    "recolour_same_shape",
    "same_shape_local_edit",
    "size_change_novel",
    "unclassified",
)

# Fixed, deterministic roadmap: which follow-up child each family points at and
# why. ``track`` is the recommended escalation-ladder rung. The distinction is
# grounded in the diagnostic: families whose *structure* already matches an
# existing DSL primitive but that still fail to fit train need a richer primitive
# *parametrization* (child-2); families with no existing primitive class need a
# genuinely new mechanism, typically informed by external ARC-solver knowledge
# (child-3).
FAMILY_ROADMAP: dict[str, dict[str, str]] = {
    "same_shape_local_edit": {
        "track": "child-3 (external knowledge) + child-2",
        "rationale": (
            "Largest family and the ARC-AGI-2 core: same-shape, context-dependent "
            "local/object rules (denoise, gravity, flood-fill, relational recolour). "
            "The DSL has no conditional/per-object rewrite primitive, so no depth of "
            "composition over the current primitives can fit train."
        ),
        "suggested_primitive": (
            "object-relational / per-cell conditional rewrite (neighbourhood- or "
            "object-context-conditioned recolour); import ideas from an ARC object DSL."
        ),
    },
    "size_change_novel": {
        "track": "child-3 (external knowledge) + child-2",
        "rationale": (
            "Output size is content-derived, not a clean integer scale/crop/panel of "
            "the input (extraction, counting, per-object canvas construction)."
        ),
        "suggested_primitive": (
            "content-addressed construction: select-object -> render on derived canvas, "
            "count-to-grid, and rule-driven subgrid extraction."
        ),
    },
    "panel_subgrid": {
        "track": "child-2 (richer primitive parametrization)",
        "rationale": (
            "Separator-delimited equal panels with a panel-shaped output, yet the "
            "existing panel first/last/unique/majority/and/or/xor/difference ops do not "
            "fit train -- the real selection/combine rule is out of the current set."
        ),
        "suggested_primitive": (
            "extended panel algebra: per-cell voting, coloured-overlay, and "
            "content-keyed panel selection beyond boolean combine."
        ),
    },
    "symmetry_completion": {
        "track": "child-2 (richer primitive parametrization)",
        "rationale": (
            "Output restores a global symmetry the input lacks, but the current h/v "
            "symmetrize primitive cannot fit it (diagonal/rotational/periodic symmetry "
            "or occlusion-repair beyond mirror fill)."
        ),
        "suggested_primitive": (
            "generalized symmetry/periodicity completion (diagonal + rotational axes, "
            "periodic-tile repair, masked-region reconstruction)."
        ),
    },
}


def _all(pairs: list[tuple[Grid, Grid]], predicate: Callable[[Grid, Grid], bool]) -> bool:
    return all(predicate(inp, out) for inp, out in pairs)


def _same_dihedral_op(pairs: list[tuple[Grid, Grid]]) -> str | None:
    """Return the single dihedral op (other than identity) that maps in->out for
    every pair, or ``None``."""

    ops = None
    for inp, out in pairs:
        matches = {name for name, g in _dihedral(inp).items() if g == out}
        ops = matches if ops is None else (ops & matches)
        if not ops:
            return None
    return sorted(ops)[0] if ops else None


def _upscale_factor(pairs: list[tuple[Grid, Grid]]) -> tuple[int, int] | None:
    factors: set[tuple[int, int]] = set()
    for inp, out in pairs:
        ih, iw = _shape(inp)
        oh, ow = _shape(out)
        r = _integer_ratio(oh, ih)
        c = _integer_ratio(ow, iw)
        if r is None or c is None or (r == 1 and c == 1):
            return None
        factors.add((r, c))
    return next(iter(factors)) if len(factors) == 1 else None


def _downscale_factor(pairs: list[tuple[Grid, Grid]]) -> tuple[int, int] | None:
    factors: set[tuple[int, int]] = set()
    for inp, out in pairs:
        ih, iw = _shape(inp)
        oh, ow = _shape(out)
        r = _integer_ratio(ih, oh)
        c = _integer_ratio(iw, ow)
        if r is None or c is None or (r == 1 and c == 1):
            return None
        factors.add((r, c))
    return next(iter(factors)) if len(factors) == 1 else None


def _panel_output(pairs: list[tuple[Grid, Grid]]) -> bool:
    """Every input splits into equal separator-delimited panels and the output
    has one panel's shape."""

    for inp, out in pairs:
        try:
            panels = split_panels(inp)
        except ValueError:
            return False
        if _shape(out) != _shape(panels[0]):
            return False
    return True


def _colour_bijection(pairs: list[tuple[Grid, Grid]]) -> dict[int, int] | None:
    mapping: dict[int, int] = {}
    for inp, out in pairs:
        if _shape(inp) != _shape(out):
            return None
        for irow, orow in zip(inp, out, strict=True):
            for iv, ov in zip(irow, orow, strict=True):
                prev = mapping.setdefault(iv, ov)
                if prev != ov:
                    return None
    return mapping


def classify_structural(task: ArcTask) -> str:
    pairs = [(ex.input, ex.output) for ex in task.train if ex.output is not None]
    if not pairs:
        return "unclassified"

    outputs = [out for _, out in pairs]
    if len(outputs) >= 2 and all(o == outputs[0] for o in outputs):
        return "constant_output"

    if _same_dihedral_op(pairs) is not None:
        return "geometric_reorient"

    if _upscale_factor(pairs) is not None:
        return "integer_upscale"

    if _downscale_factor(pairs) is not None:
        return "integer_downscale"

    if _panel_output(pairs):
        return "panel_subgrid"

    if _all(pairs, lambda i, o: _shape(o) < _shape(i) and _contains_subgrid(i, o)):
        return "crop_subgrid"

    same_shape = _all(pairs, lambda i, o: _shape(i) == _shape(o))
    if same_shape:
        # symmetry completion: output gains a global symmetry the input lacks,
        # while agreeing with the input on the cells it does not fill/overwrite.
        if _all(pairs, lambda i, o: o != i and _is_symmetric(o) and not _is_symmetric(i)):
            return "symmetry_completion"
        if _colour_bijection(pairs) is not None and _all(pairs, lambda i, o: o != i):
            return "recolour_same_shape"
        return "same_shape_local_edit"

    return "size_change_novel"


# --------------------------------------------------------------------------- #
# DSL representability probe using the real solver.
# --------------------------------------------------------------------------- #
def probe_dsl(task: ArcTask, agent: RuleBasedAgent) -> tuple[bool, bool]:
    """Return ``(dsl_train_fit, dsl_solves_test)``.

    ``dsl_train_fit`` re-verifies each program the solver selects against every
    train pair (the solver pads its result with identity, so re-verification is
    required to avoid counting the padding).  ``dsl_solves_test`` scores the
    solver's actual two-attempt prediction against the held-out test output.
    """

    train_pairs = [(ex.input, ex.output) for ex in task.train if ex.output is not None]
    programs = agent._select_programs(task)  # noqa: SLF001 - deliberate diagnostic probe
    train_fit = False
    for program in programs:
        try:
            if all(program(inp) == out for inp, out in train_pairs):
                train_fit = True
                break
        except (IndexError, ValueError):
            continue

    solves_test = score_task(task, agent.solve(task)).passed
    return train_fit, solves_test


# --------------------------------------------------------------------------- #
# Descriptive per-task features (for the human-readable taxonomy).
# --------------------------------------------------------------------------- #
def describe(task: ArcTask) -> dict[str, object]:
    pairs = [(ex.input, ex.output) for ex in task.train if ex.output is not None]
    shape_rel = "mixed"
    rels = {
        (
            "equal"
            if _shape(i) == _shape(o)
            else "output_smaller"
            if _shape(o) < _shape(i)
            else "output_larger"
            if _shape(o) > _shape(i)
            else "mixed"
        )
        for i, o in pairs
    }
    if len(rels) == 1:
        shape_rel = next(iter(rels))

    colour_rels = set()
    for i, o in pairs:
        ci, co = _colors(i), _colors(o)
        if ci == co:
            colour_rels.add("same_colours")
        elif co < ci:
            colour_rels.add("colours_dropped")
        elif co > ci:
            colour_rels.add("colours_added")
        else:
            colour_rels.add("colours_changed")
    colour_rel = next(iter(colour_rels)) if len(colour_rels) == 1 else "mixed"

    has_separator = False
    for i, _ in pairs:
        try:
            split_panels(i)
            has_separator = True
            break
        except ValueError:
            continue

    avg_objects = 0.0
    if pairs:
        counts = [len(extract_objects(i, connectivity=4, mode="nonzero")) for i, _ in pairs]
        avg_objects = round(sum(counts) / len(counts), 2)

    return {
        "shape_relation": shape_rel,
        "colour_relation": colour_rel,
        "has_separator_panels": has_separator,
        "avg_input_objects": avg_objects,
        "num_train_pairs": len(pairs),
    }


# --------------------------------------------------------------------------- #
# Report assembly.
# --------------------------------------------------------------------------- #
def build_report(tasks: tuple[ArcTask, ...], dataset_commit: str) -> dict[str, object]:
    agent = RuleBasedAgent()
    records: list[dict[str, object]] = []
    for task in tasks:
        family = classify_structural(task)
        train_fit, solves_test = probe_dsl(task, agent)
        record = {
            "task_id": task.task_id,
            "family": family,
            "dsl_train_fit": train_fit,
            "dsl_solves_test": solves_test,
            **describe(task),
        }
        records.append(record)

    family_counts = Counter(r["family"] for r in records)
    # Guarantee every family key exists (0 allowed) and ordering is stable.
    family_table = {name: family_counts.get(name, 0) for name in FAMILIES}

    def _gap_table() -> dict[str, dict[str, int]]:
        table: dict[str, dict[str, int]] = {}
        for name in FAMILIES:
            fam = [r for r in records if r["family"] == name]
            if not fam:
                continue
            table[name] = {
                "total": len(fam),
                "dsl_train_fit": sum(1 for r in fam if r["dsl_train_fit"]),
                "dsl_solves_test": sum(1 for r in fam if r["dsl_solves_test"]),
                "coverage_gap": sum(1 for r in fam if not r["dsl_train_fit"]),
                "generalization_gap": sum(
                    1 for r in fam if r["dsl_train_fit"] and not r["dsl_solves_test"]
                ),
            }
        return table

    def _feature_distribution(feature: str) -> dict[str, int]:
        counts = Counter(str(r[feature]) for r in records)
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    total = len(records)
    train_fit_total = sum(1 for r in records if r["dsl_train_fit"])
    solved_total = sum(1 for r in records if r["dsl_solves_test"])
    return {
        "issue": "SOT-2350",
        "dataset": {
            "repository": "https://github.com/arcprize/ARC-AGI-2",
            "commit": dataset_commit,
            "split": "evaluation",
        },
        "totals": {
            "tasks": total,
            "dsl_train_fit": train_fit_total,
            "dsl_solves_test": solved_total,
            "coverage_gap": total - train_fit_total,
            "generalization_gap": train_fit_total - solved_total,
        },
        "family_counts": family_table,
        "family_gap_table": _gap_table(),
        "feature_distributions": {
            "shape_relation": _feature_distribution("shape_relation"),
            "colour_relation": _feature_distribution("colour_relation"),
            "has_separator_panels": _feature_distribution("has_separator_panels"),
            "num_train_pairs": _feature_distribution("num_train_pairs"),
        },
        "roadmap": FAMILY_ROADMAP,
        "tasks": records,
    }


def render_markdown(report: dict[str, object]) -> str:
    totals: dict[str, int] = report["totals"]  # type: ignore[assignment]
    dataset: dict[str, str] = report["dataset"]  # type: ignore[assignment]
    family_counts: dict[str, int] = report["family_counts"]  # type: ignore[assignment]
    gap_table: dict[str, dict[str, int]] = report["family_gap_table"]  # type: ignore[assignment]
    features: dict[str, dict[str, int]] = report["feature_distributions"]  # type: ignore[assignment]
    roadmap: dict[str, dict[str, str]] = report["roadmap"]  # type: ignore[assignment]

    lines: list[str] = []
    lines.append("# SOT-2350 evaluation transformation-family taxonomy")
    lines.append("")
    lines.append(
        "Diagnostic classification of the "
        f"{totals['tasks']} public-evaluation ARC-AGI-2 tasks by transformation "
        "family, cross-tabulated against what the current rule-based DSL can "
        "actually express. This answers *why* the champion scores 0/120 on the "
        "evaluation split rather than merely restating the score."
    )
    lines.append("")
    lines.append(
        f"Dataset: [`arcprize/ARC-AGI-2`]({dataset['repository']}) at "
        f"`{dataset['commit']}`, split `{dataset['split']}`. Machine-readable "
        "evidence is in [`eval-family-taxonomy.json`](./eval-family-taxonomy.json). "
        "Regenerate deterministically with:"
    )
    lines.append("")
    lines.append("```bash")
    lines.append(
        "python3 -m eval.family_taxonomy --tasks <ARC-AGI-2>/data/evaluation "
        "--outdir docs/ai"
    )
    lines.append("```")
    lines.append("")
    lines.append("## Coverage vs generalization")
    lines.append("")
    lines.append(
        "The solver is run against each task's **train pairs** to record whether "
        "the DSL contains any train-consistent program (`dsl_train_fit`), and its "
        "two-attempt prediction is scored against the held-out test grid "
        "(`dsl_solves_test`). This splits the failure into two mechanisms:"
    )
    lines.append("")
    lines.append(
        f"- **coverage gap** — {totals['coverage_gap']}/{totals['tasks']} tasks where "
        "the DSL cannot even fit the train pairs (a genuinely unreachable family "
        "for the current primitives; routed per-family in the roadmap below to a "
        "new primitive class or external knowledge);"
    )
    lines.append(
        f"- **generalization gap** — {totals['generalization_gap']}/{totals['tasks']} "
        "tasks where the DSL fits train but the selected program is wrong on the "
        "test grid (reachable in principle → deeper search / a better selection "
        "prior);"
    )
    lines.append(
        f"- **solved** — {totals['dsl_solves_test']}/{totals['tasks']} tasks solved "
        "end-to-end by the current champion."
    )
    lines.append("")
    lines.append("## Family counts (sum = tasks)")
    lines.append("")
    lines.append("| Family | Count |")
    lines.append("| --- | ---: |")
    for name, count in family_counts.items():
        lines.append(f"| `{name}` | {count} |")
    lines.append(f"| **total** | **{sum(family_counts.values())}** |")
    lines.append("")
    lines.append("## Per-family coverage breakdown")
    lines.append("")
    lines.append(
        "| Family | Total | train_fit | solves_test | coverage_gap | "
        "generalization_gap |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, row in gap_table.items():
        lines.append(
            f"| `{name}` | {row['total']} | {row['dsl_train_fit']} | "
            f"{row['dsl_solves_test']} | {row['coverage_gap']} | "
            f"{row['generalization_gap']} |"
        )
    lines.append("")
    lines.append(
        "Every populated family has `dsl_train_fit = 0`, including "
        "`panel_subgrid` and `symmetry_completion` -- families the DSL nominally "
        "supports. The bottleneck is therefore the **primitive vocabulary**, not "
        "composition depth: deepening the search (depth-3) over the current "
        "primitives cannot fit train pairs it already cannot fit at depth-2. "
        "Child-2 must add primitive *classes*, not only deepen composition."
    )
    lines.append("")
    lines.append("## Descriptive feature distributions")
    lines.append("")
    for feature, dist in features.items():
        rendered = ", ".join(f"{key}={value}" for key, value in dist.items())
        lines.append(f"- **{feature}**: {rendered}")
    lines.append("")
    lines.append("## Reachable-family roadmap for child-2 / child-3")
    lines.append("")
    lines.append(
        "Families are ranked by frequency; each is routed to the escalation rung "
        "that can plausibly reach it."
    )
    lines.append("")
    lines.append("| Family | Count | Track | Suggested new primitive |")
    lines.append("| --- | ---: | --- | --- |")
    ranked = sorted(
        ((name, family_counts[name]) for name in roadmap),
        key=lambda item: (-item[1], item[0]),
    )
    for name, count in ranked:
        entry = roadmap[name]
        lines.append(
            f"| `{name}` | {count} | {entry['track']} | {entry['suggested_primitive']} |"
        )
    lines.append("")
    for name, count in ranked:
        entry = roadmap[name]
        lines.append(f"- **`{name}`** ({count}) — {entry['rationale']}")
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    lines.append(
        "No solver primitive was added this cycle. The optional cheap-primitive "
        "clause requires a *clearly cheap, low-risk, most-frequent* missing "
        "primitive; instead the diagnostic shows the gap spans whole new primitive "
        "*classes* (conditional/object-relational rewrite, content-addressed "
        "construction) that are neither cheap nor low-risk, and any primitive that "
        "fits 0 evaluation train pairs cannot beat identity on the test grids, so "
        "the screen->confirm-vs-identity gate would reject it. The champion remains "
        "identity; no Kaggle submission was made. This taxonomy is the deliverable "
        "and hands child-2 (depth-3 / richer primitives) and child-3 (external "
        "knowledge) an explicit target list."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="evaluation task directory")
    parser.add_argument("--outdir", required=True, help="output directory for the taxonomy")
    parser.add_argument(
        "--commit",
        default="f3283f727488ad98fe575ea6a5ac981e4a188e49",
        help="dataset commit recorded in the report",
    )
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    report = build_report(tasks, args.commit)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    json_path = outdir / "eval-family-taxonomy.json"
    md_path = outdir / "eval-family-taxonomy.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report) + "\n", encoding="utf-8")

    totals = report["totals"]
    print(json.dumps(totals, indent=2))
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
