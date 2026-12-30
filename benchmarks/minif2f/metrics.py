"""miniF2F performance matrices and machine-readable summary statistics."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import comb, sqrt
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence


def _deduplicate(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[tuple[str, int], dict[str, Any]] = {}
    for raw in records:
        record = dict(raw)
        latest[(str(record["problem_key"]), int(record["attempt"]))] = record
    return list(latest.values())


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _pass_at_k(successes: int, samples: int, k: int) -> float:
    if samples < k or k <= 0:
        raise ValueError("pass@k requires samples >= k > 0")
    if successes <= 0:
        return 0.0
    if samples - successes < k:
        return 1.0
    return 1.0 - comb(samples - successes, k) / comb(samples, k)


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * sqrt((proportion * (1.0 - proportion) + z * z / (4.0 * total)) / total)
        / denominator
    )
    return [max(0.0, centre - margin), min(1.0, centre + margin)]


def _component_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate orchestrator telemetry without parsing log text."""

    totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for record in records:
        payload = record.get("component_metrics") or {}
        if not isinstance(payload, Mapping):
            continue
        for component, values in payload.items():
            if not isinstance(values, Mapping):
                continue
            for name, value in values.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    totals[str(component)][str(name)] += float(value)

    dpps = totals["dpps"]
    sera = totals["sera"]
    pareto = totals["pareto"]
    convergence = totals["convergence"]
    dpps["verified_subgoal_rate"] = (
        dpps["verified_subgoals"] / dpps["subgoals"] if dpps["subgoals"] else 0.0
    )
    sera["recovery_rate"] = sera["recovered"] / sera["calls"] if sera["calls"] else 0.0
    pareto["selected_verification_rate"] = (
        pareto["selected_verified"] / pareto["frontier_size"]
        if pareto["frontier_size"] else 0.0
    )
    convergence["convergence_rate"] = (
        convergence["chains_generated"] / convergence["calls"]
        if convergence["calls"] else 0.0
    )
    return {component: dict(values) for component, values in totals.items()}


def _matrix_row(
    records: Sequence[Mapping[str, Any]],
    problem_keys: Sequence[str],
    attempts_requested: int,
) -> dict[str, Any]:
    selected = set(problem_keys)
    scoped = [record for record in records if str(record["problem_key"]) in selected]
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in scoped:
        grouped[str(record["problem_key"])].append(record)

    complete_keys = [
        key for key in selected if len(grouped.get(key, ())) >= attempts_requested
    ]
    solved_keys = [
        key
        for key in complete_keys
        if any(bool(item.get("benchmark_success")) for item in grouped[key])
    ]
    pass_values: dict[str, float] = {}
    eligible_counts: dict[str, int] = {}
    for k in range(1, attempts_requested + 1):
        estimates = []
        for key in selected:
            samples = grouped.get(key, ())
            if len(samples) < k:
                continue
            successes = sum(bool(item.get("benchmark_success")) for item in samples)
            estimates.append(_pass_at_k(successes, len(samples), k))
        pass_values[f"pass@{k}"] = mean(estimates) if estimates else 0.0
        eligible_counts[f"pass@{k}"] = len(estimates)

    latencies = [float(item.get("wall_time_seconds", 0.0)) for item in scoped]
    successful_latencies = [
        float(item.get("wall_time_seconds", 0.0))
        for item in scoped
        if item.get("benchmark_success")
    ]
    token_records = [item for item in scoped if item.get("token_usage_available")]
    input_tokens = sum(int(item.get("input_tokens", 0)) for item in token_records)
    output_tokens = sum(int(item.get("output_tokens", 0)) for item in token_records)
    total_tokens = sum(int(item.get("total_tokens", 0)) for item in token_records)
    cost_records = [
        item for item in scoped if item.get("estimated_cost_usd") is not None
    ]
    estimated_cost = (
        sum(float(item["estimated_cost_usd"]) for item in cost_records)
        if cost_records and len(cost_records) == len(scoped)
        else None
    )
    completed_attempts = len(scoped)
    success_attempts = sum(bool(item.get("benchmark_success")) for item in scoped)

    return {
        "problems": len(selected),
        "problems_with_results": len(grouped),
        "complete_problems": len(complete_keys),
        "solved_problems": len(solved_keys),
        "solve_rate": len(solved_keys) / len(complete_keys) if complete_keys else 0.0,
        "solve_rate_95ci": _wilson(len(solved_keys), len(complete_keys)),
        "completed_attempts": completed_attempts,
        "successful_attempts": success_attempts,
        "attempt_success_rate": success_attempts / completed_attempts if completed_attempts else 0.0,
        "pipeline_success_rate": (
            sum(bool(item.get("pipeline_success")) for item in scoped) / completed_attempts
            if completed_attempts
            else 0.0
        ),
        "statement_match_rate": (
            sum(bool(item.get("statement_match")) for item in scoped) / completed_attempts
            if completed_attempts
            else 0.0
        ),
        "independent_lean_pass_rate": (
            sum(bool(item.get("final_verification_success")) for item in scoped)
            / completed_attempts
            if completed_attempts
            else 0.0
        ),
        "sera_recovered_attempts": sum(
            bool(item.get("benchmark_success")) and bool(item.get("sera_repaired"))
            for item in scoped
        ),
        "mean_latency_seconds": mean(latencies) if latencies else 0.0,
        "median_latency_seconds": median(latencies) if latencies else 0.0,
        "p95_latency_seconds": _percentile(latencies, 0.95),
        "mean_success_latency_seconds": (
            mean(successful_latencies) if successful_latencies else 0.0
        ),
        "mean_iterations": (
            mean(float(item.get("iterations", 0)) for item in scoped)
            if scoped
            else 0.0
        ),
        "token_usage_coverage": len(token_records) / completed_attempts if completed_attempts else 0.0,
        "cost_accounting_coverage": len(cost_records) / completed_attempts if completed_attempts else 0.0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": estimated_cost,
        "pass_at_k": pass_values,
        "pass_at_k_eligible_problems": eligible_counts,
        "component_metrics": _component_summary(scoped),
    }


def build_summary(
    records: Iterable[Mapping[str, Any]],
    problem_catalogue: Sequence[Mapping[str, str]],
    *,
    attempts_requested: int,
    expected_split_size: int,
    mode: str,
    split: str,
    pinned_dataset: bool,
) -> dict[str, Any]:
    clean_records = _deduplicate(records)
    problem_keys = [str(item["key"]) for item in problem_catalogue]
    categories = {str(item["key"]): str(item["category"]) for item in problem_catalogue}
    scheduled_attempts = len(problem_keys) * attempts_requested
    overall = _matrix_row(clean_records, problem_keys, attempts_requested)
    by_category = []
    for category in sorted(set(categories.values())):
        category_keys = [key for key in problem_keys if categories[key] == category]
        by_category.append(
            {"category": category, **_matrix_row(clean_records, category_keys, attempts_requested)}
        )

    failures = Counter(
        str(item.get("failure_category") or "unsolved")
        for item in clean_records
        if not item.get("benchmark_success")
    )
    completed_attempts = len(clean_records)
    complete = completed_attempts == scheduled_attempts
    full_split = len(problem_keys) == expected_split_size
    official_eligible = bool(
        complete and full_split and mode == "formal" and split == "test" and pinned_dataset
    )
    return {
        "status": "complete" if complete else "incomplete",
        "official_eligible": official_eligible,
        "official_eligibility_note": (
            "Full pinned held-out test split with locked reference statements."
            if official_eligible
            else "Interim/non-canonical run; do not compare it as an official miniF2F score."
        ),
        "mode": mode,
        "split": split,
        "full_split": full_split,
        "expected_split_problems": expected_split_size,
        "scheduled_problems": len(problem_keys),
        "attempts_requested": attempts_requested,
        "scheduled_attempts": scheduled_attempts,
        "completed_attempts": completed_attempts,
        "coverage": completed_attempts / scheduled_attempts if scheduled_attempts else 0.0,
        "overall": overall,
        "by_category": by_category,
        "failure_categories": dict(sorted(failures.items())),
    }


def render_markdown(summary: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    overall = summary["overall"]
    attempts = int(summary["attempts_requested"])
    pass_key = f"pass@{attempts}"

    def percentage(value: Any) -> str:
        return f"{100.0 * float(value):.2f}%"

    estimated_cost = overall["estimated_cost_usd"]
    estimated_cost_text = (
        f"${float(estimated_cost):.6f}" if estimated_cost is not None else "N/A"
    )

    lines = [
        "# QEDAI miniF2F performance report",
        "",
        f"- Status: **{summary['status']}**",
        f"- Official-score eligible: **{summary['official_eligible']}**",
        f"- Dataset: `{manifest.get('dataset_id')}` @ `{manifest.get('dataset_revision')}`",
        f"- Split/mode: `{summary['split']}` / `{summary['mode']}`",
        f"- Model: `{manifest.get('model_name') or 'not configured'}`",
        f"- QEDAI commit: `{manifest.get('git_commit', 'unknown')}`",
        f"- Budget profile: `{manifest.get('budget_profile')}`",
        f"- Component profile: `{manifest.get('component_profile', 'full')}`",
        "",
        summary["official_eligibility_note"],
        "",
        "## Performance matrix",
        "",
        "| Scope | Problems complete | Solved | Solve rate | Pass@1 | "
        + pass_key.title()
        + " | Mean latency | P95 latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| Overall | {overall['complete_problems']}/{overall['problems']} | "
            f"{overall['solved_problems']} | {percentage(overall['solve_rate'])} | "
            f"{percentage(overall['pass_at_k'].get('pass@1', 0.0))} | "
            f"{percentage(overall['pass_at_k'].get(pass_key, 0.0))} | "
            f"{overall['mean_latency_seconds']:.2f}s | "
            f"{overall['p95_latency_seconds']:.2f}s |"
        ),
    ]
    for row in summary["by_category"]:
        lines.append(
            f"| {row['category']} | {row['complete_problems']}/{row['problems']} | "
            f"{row['solved_problems']} | {percentage(row['solve_rate'])} | "
            f"{percentage(row['pass_at_k'].get('pass@1', 0.0))} | "
            f"{percentage(row['pass_at_k'].get(pass_key, 0.0))} | "
            f"{row['mean_latency_seconds']:.2f}s | {row['p95_latency_seconds']:.2f}s |"
        )

    lines.extend(
        [
            "",
            "## Verification and efficiency",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Attempt coverage | {percentage(summary['coverage'])} |",
            f"| Pipeline success | {percentage(overall['pipeline_success_rate'])} |",
            f"| Locked-statement match | {percentage(overall['statement_match_rate'])} |",
            f"| Independent Lean pass | {percentage(overall['independent_lean_pass_rate'])} |",
            f"| SERA-recovered attempts | {overall['sera_recovered_attempts']} |",
            f"| Mean iterations | {overall['mean_iterations']:.2f} |",
            f"| Token accounting coverage | {percentage(overall['token_usage_coverage'])} |",
            f"| Cost accounting coverage | {percentage(overall['cost_accounting_coverage'])} |",
            f"| Input tokens | {overall['input_tokens']} |",
            f"| Output tokens | {overall['output_tokens']} |",
            f"| Estimated API cost | {estimated_cost_text} |",
            "",
            "## Component telemetry",
            "",
            "| Component | Calls | Measurements |",
            "|---|---:|---|",
        ]
    )
    component_metrics = overall.get("component_metrics", {})
    for component in ("whole_proof", "pgtm", "dpps", "convergence", "pareto", "sera"):
        values = component_metrics.get(component, {})
        calls = int(values.get("calls", 0))
        if component == "whole_proof":
            detail = (
                f"verified={int(values.get('verified', 0))}; "
                f"samples={int(values.get('samples_generated', 0))}; "
                f"Lean calls={int(values.get('verification_calls', 0))}; "
                f"time={values.get('seconds', 0.0):.2f}s"
            )
        elif component == "pgtm":
            detail = (
                f"retrieval={values.get('retrieval_seconds', 0.0):.2f}s; "
                f"lemmas={int(values.get('lemmas_retrieved', 0))}; "
                f"tactics={int(values.get('tactics_retrieved', 0))}"
            )
        elif component == "dpps":
            detail = (
                f"verified-subgoal-rate={percentage(values.get('verified_subgoal_rate', 0.0))}; "
                f"Lean calls={int(values.get('verification_calls', 0))}; "
                f"generated={int(values.get('proofs_generated', 0))}"
            )
        elif component == "convergence":
            detail = (
                f"chains={int(values.get('chains_generated', 0))}; "
                f"pruned={int(values.get('pruned_prefixes', 0))}; "
                f"time={values.get('matching_seconds', 0.0):.2f}s"
            )
        elif component == "pareto":
            detail = (
                f"frontier={int(values.get('frontier_size', 0))}; "
                f"filtered={int(values.get('filtered_count', 0))}; "
                f"time={values.get('filtering_seconds', 0.0):.2f}s"
            )
        else:
            detail = (
                f"repairs={int(values.get('repair_attempts', 0))}; "
                f"recovered={int(values.get('recovered', 0))}; "
                f"time={values.get('repair_seconds', 0.0):.2f}s"
            )
        lines.append(f"| {component} | {calls} | {detail} |")
    lines.extend(
        [
            "",
            "## Failure matrix",
            "",
            "| Category | Attempts |",
            "|---|---:|",
        ]
    )
    if summary["failure_categories"]:
        lines.extend(
            f"| {category} | {count} |"
            for category, count in summary["failure_categories"].items()
        )
    else:
        lines.append("| none | 0 |")
    lines.extend(
        [
            "",
            "A pass requires both a clean Lean verification and preservation of the pinned",
            "reference theorem declaration. Informal dataset proofs are never exposed to QEDAI.",
            "",
        ]
    )
    return "\n".join(lines)
