"""Summaries for ProofBench runs: solve rates by difficulty, components, axioms."""

from __future__ import annotations

from collections import Counter, defaultdict
import statistics
from typing import Any, Iterable, Mapping, Sequence

from benchmarks.minif2f.metrics import _component_summary, _wilson

GROUP_ORDER = ("calibration", "undergraduate", "research", "open", "other")


def _latest_attempts(records: Iterable[Mapping[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    latest: dict[tuple[str, int], dict[str, Any]] = {}
    for record in records:
        latest[(str(record["problem_key"]), int(record["attempt"]))] = dict(record)
    return latest


def _group_summary(records: Sequence[Mapping[str, Any]], problem_keys: Sequence[str]) -> dict[str, Any]:
    by_problem: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_problem[str(record["problem_key"])].append(record)
    attempted = [key for key in problem_keys if by_problem.get(key)]
    solved = [key for key in attempted if any(item.get("benchmark_success") for item in by_problem[key])]
    pipeline_claims = [key for key in attempted if any(item.get("pipeline_success") for item in by_problem[key])]
    axioms_failed = [
        key for key in attempted
        if any(item.get("pipeline_success") and item.get("statement_match") and not item.get("axioms_ok", True)
               for item in by_problem[key])
    ]
    times = [float(item.get("wall_time_seconds", 0.0)) for key in attempted for item in by_problem[key]]
    strategies = Counter(
        str(item.get("planning_strategy") or "unknown")
        for key in solved for item in by_problem[key] if item.get("benchmark_success")
    )
    return {
        "problems": len(problem_keys),
        "attempted_problems": len(attempted),
        "solved_problems": len(solved),
        "solve_rate": len(solved) / len(problem_keys) if problem_keys else 0.0,
        "solve_rate_ci95": _wilson(len(solved), len(problem_keys)),
        "pipeline_claimed_problems": len(pipeline_claims),
        "axiom_check_failed_problems": len(axioms_failed),
        "solved_ids": sorted(key.split("/", 1)[1] for key in solved),
        "mean_latency_seconds": statistics.mean(times) if times else 0.0,
        "solved_by_strategy": dict(strategies),
        "failure_categories": dict(Counter(
            str(item.get("failure_category") or "?")
            for key in attempted for item in by_problem[key] if not item.get("benchmark_success")
        )),
    }


def build_summary(
    records: Iterable[Mapping[str, Any]],
    catalogue: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    latest = list(_latest_attempts(records).values())
    keys = [str(item["key"]) for item in catalogue]
    groups: dict[str, list[str]] = defaultdict(list)
    for item in catalogue:
        groups[str(item.get("category") or "other")].append(str(item["key"]))
    # Alternative targets of one problem (prove / disprove) share a group_key;
    # a problem is solved when any of its targets is.
    alternatives: dict[str, list[str]] = defaultdict(list)
    for item in catalogue:
        alternatives[str(item.get("group_key") or item["key"])].append(str(item["key"]))
    solved_keys = {
        str(record["problem_key"]) for record in latest if record.get("benchmark_success")
    }
    by_group = {
        group: _group_summary(latest, groups[group])
        for group in GROUP_ORDER if groups.get(group)
    }
    for group in sorted(set(groups) - set(GROUP_ORDER)):
        by_group[group] = _group_summary(latest, groups[group])
    overall = _group_summary(latest, keys)
    overall["problems_counting_alternatives_once"] = len(alternatives)
    overall["solved_problems_counting_alternatives_once"] = sum(
        1 for members in alternatives.values() if any(key in solved_keys for key in members)
    )
    return {
        "overall": overall,
        "by_difficulty": by_group,
        "components": _component_summary(latest),
        "records": len(latest),
    }


def render_markdown(summary: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    overall = summary["overall"]
    lines = [
        "# QEDAI on ProofBench",
        "",
        f"- ProofBench checkout: `{manifest.get('proofbench_root', '')}` at `{manifest.get('proofbench_commit', 'unknown')}`",
        f"- Lean toolchain: `{manifest.get('toolchain', {}).get('project_toolchain', 'unknown')}`",
        f"- QEDAI commit: `{manifest.get('git_commit', 'unknown')}`",
        f"- Models: main `{manifest.get('model_name', '')}`, prover `{manifest.get('prover', {}).get('model_name', '')}`",
        "",
        "| Difficulty | Problems | Solved | Solve rate | 95% CI | Axiom-check failures |",
        "|---|---|---|---|---|---|",
    ]
    rows = [("overall", overall)] + list(summary["by_difficulty"].items())
    for label, group in rows:
        low, high = group["solve_rate_ci95"]
        lines.append(
            f"| {label} | {group['problems']} | {group['solved_problems']} | "
            f"{100 * group['solve_rate']:.1f}% | {100 * low:.0f}–{100 * high:.0f}% | "
            f"{group['axiom_check_failed_problems']} |"
        )
    if overall.get("problems_counting_alternatives_once", overall["problems"]) != overall["problems"]:
        lines += ["", (
            f"Counting alternative targets of one problem once (prove or disprove): "
            f"{overall['solved_problems_counting_alternatives_once']} of "
            f"{overall['problems_counting_alternatives_once']} problems solved."
        )]
    if overall["solved_ids"]:
        lines += ["", "Solved: " + ", ".join(overall["solved_ids"])]
    if overall["solved_by_strategy"]:
        lines += ["", "Solved by strategy: " + ", ".join(
            f"{key} {value}" for key, value in sorted(overall["solved_by_strategy"].items())
        )]
    if overall["failure_categories"]:
        lines += ["", "Failure categories: " + ", ".join(
            f"{key} {value}" for key, value in sorted(overall["failure_categories"].items(), key=lambda kv: -kv[1])
        )]
    skipped = manifest.get("skipped_problems") or []
    if skipped:
        lines += ["", f"Skipped {len(skipped)} problem file(s): " + "; ".join(
            f"{item['problem_id']} ({item['reason'][:80]})" for item in skipped
        )]
    return "\n".join(lines) + "\n"
