"""Model alone vs QEDAI + model: solved problems, overlap, significance and cost.

Usage (from the QEDAI checkout):

    python scripts/compare_runs.py benchmark_results/proofbench/compare-calibration
    python scripts/compare_runs.py DIR [DIR ...] --markdown comparison.md

Each DIR holds one run per arm, named ``alone-<model>`` (QEDAI_PIPELINE_MODE=
prover-only: the model fills the ``sorry`` on its own) and ``qedai-<model>``
(the full pipeline with that model as its prover), as written by
``scripts/hpc/proofbench_compare.sbatch``.  Several DIRs (for example one per
difficulty stage) are merged per arm.

Only problems that both arms of a model have finished are compared.  A problem
counts as solved when its latest attempt is a benchmark pass; when the run has
an ``axiom_recheck.json`` (scripts/recheck_axioms.py) its verdicts win.  The
p-value is the exact two-sided McNemar test on the problems exactly one arm
solved.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from math import comb
from pathlib import Path
from statistics import mean, median
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

# alone-<model>: the model alone; loop-<model>: the plain edit-and-recompile loop
# (QEDAI_PIPELINE_MODE=loop); each is compared with qedai-<model>.
ARM_PREFIXES = ("alone-", "loop-", "qedai-")
BASELINES = {"alone": "Model alone", "loop": "Plain loop"}


def load_run(run: Path) -> Dict[str, Dict[str, Any]]:
    """``problem_key -> latest record`` with the axiom re-check applied."""

    records: Dict[str, Dict[str, Any]] = {}
    attempts = run / "attempts.jsonl"
    if not attempts.is_file():
        return records
    for line in attempts.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            records[str(record["problem_key"])] = record
    recheck = run / "axiom_recheck.json"
    if recheck.is_file():
        for item in json.loads(recheck.read_text(encoding="utf-8")).get("results", []):
            record = records.get(str(item["problem_key"]))
            if record is not None:
                record["benchmark_success"] = bool(item["ok"])
                record["axiom_recheck_verdict"] = item["verdict"]
    return records


def discover(directories: Iterable[str]) -> Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]:
    """``model -> arm -> problem_key -> record`` merged over all directories."""

    arms: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for directory in directories:
        for run in sorted(Path(directory).iterdir()):
            if not run.is_dir():
                continue
            for prefix in ARM_PREFIXES:
                if run.name.startswith(prefix):
                    arms[run.name[len(prefix):]][prefix.rstrip("-")].update(load_run(run))
    return arms


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""

    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _solved(record: Optional[Mapping[str, Any]]) -> bool:
    return bool(record and record.get("benchmark_success"))


def _cost(records: Iterable[Mapping[str, Any]]) -> Tuple[float, float, float]:
    rows = list(records)
    if not rows:
        return 0.0, 0.0, 0.0
    tokens = [int(row.get("total_tokens") or 0) for row in rows]
    seconds = [float(row.get("wall_time_seconds") or 0.0) for row in rows]
    return mean(tokens), median(tokens), mean(seconds)


def compare(alone: Mapping[str, Mapping[str, Any]], qedai: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    keys = sorted(set(alone) & set(qedai))
    groups: Dict[str, List[str]] = defaultdict(list)
    for key in keys:
        groups[str(qedai[key].get("category") or alone[key].get("category") or "other")].append(key)

    def counts(selection: List[str]) -> Dict[str, Any]:
        both = [k for k in selection if _solved(alone[k]) and _solved(qedai[k])]
        only_alone = [k for k in selection if _solved(alone[k]) and not _solved(qedai[k])]
        only_qedai = [k for k in selection if _solved(qedai[k]) and not _solved(alone[k])]
        return {
            "problems": len(selection),
            "alone": len(both) + len(only_alone),
            "qedai": len(both) + len(only_qedai),
            "both": len(both),
            "only_alone": [alone[k].get("problem_id", k) for k in only_alone],
            "only_qedai": [qedai[k].get("problem_id", k) for k in only_qedai],
            "p_value": mcnemar_exact(len(only_alone), len(only_qedai)),
        }

    summary = counts(keys)
    summary["by_group"] = {group: counts(members) for group, members in sorted(groups.items())}
    summary["cost_alone"] = _cost(alone[k] for k in keys)
    summary["cost_qedai"] = _cost(qedai[k] for k in keys)
    summary["unfinished"] = {
        "alone_only": len(set(alone) - set(qedai)),
        "qedai_only": len(set(qedai) - set(alone)),
    }
    return summary


def render(results: Mapping[str, Mapping[str, Any]], baseline: str = "alone") -> str:
    name = BASELINES.get(baseline, baseline)
    lines = [
        f"# {name} vs QEDAI + model",
        "",
        f"| Model | Problems | {name} | QEDAI + model | Both | Only {baseline} | Only QEDAI | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, item in results.items():
        lines.append(
            f"| {model} | {item['problems']} | {item['alone']} | {item['qedai']} | {item['both']} | "
            f"{len(item['only_alone'])} | {len(item['only_qedai'])} | {item['p_value']:.3f} |"
        )
    lines += [
        "",
        f"| Model | Tokens/problem {baseline} (mean, median) | QEDAI (mean, median) | Seconds/problem {baseline} | QEDAI |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, item in results.items():
        a_mean, a_median, a_seconds = item["cost_alone"]
        q_mean, q_median, q_seconds = item["cost_qedai"]
        lines.append(
            f"| {model} | {a_mean:,.0f}, {a_median:,.0f} | {q_mean:,.0f}, {q_median:,.0f} | "
            f"{a_seconds:,.0f} | {q_seconds:,.0f} |"
        )
    for model, item in results.items():
        lines += ["", f"## {model}", "", f"| Group | Problems | {name} | QEDAI + model | Only {baseline} | Only QEDAI |", "|---|---:|---:|---:|---|---|"]
        for group, row in item["by_group"].items():
            lines.append(
                f"| {group} | {row['problems']} | {row['alone']} | {row['qedai']} | "
                f"{', '.join(row['only_alone']) or '-'} | {', '.join(row['only_qedai']) or '-'} |"
            )
        pending = item["unfinished"]
        if pending["alone_only"] or pending["qedai_only"]:
            lines.append(
                f"\nNot yet compared (finished by one arm only): {pending['alone_only']} {baseline}, "
                f"{pending['qedai_only']} QEDAI."
            )
    lines += [
        "",
        "Solved = benchmark pass (Lean re-verification, unchanged statement and preamble, "
        "`#print axioms` within the permitted axioms). McNemar p: exact two-sided test on "
        "the problems exactly one arm solved.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("directories", nargs="+", help="directories holding alone-<model> and qedai-<model> runs")
    parser.add_argument("--markdown", default="", help="also write the report to this file")
    parser.add_argument("--json", default="", help="also write the numbers to this file")
    args = parser.parse_args(argv)

    arms = discover(args.directories)
    reports: List[str] = []
    numbers: Dict[str, Dict[str, Any]] = {}
    for baseline in BASELINES:
        results = {
            model: compare(sides[baseline], sides["qedai"])
            for model, sides in sorted(arms.items())
            if baseline in sides and "qedai" in sides
        }
        if results:
            reports.append(render(results, baseline))
            numbers[baseline] = results
    missing = sorted(model for model, sides in arms.items() if "qedai" not in sides or len(sides) < 2)
    if not reports:
        print("No model has both a baseline (alone-<model> or loop-<model>) and a qedai-<model> run with records yet.", file=sys.stderr)
        return 1
    report = "\n".join(reports)
    print(report, end="")
    if missing:
        print(f"Runs without a counterpart (skipped): {', '.join(missing)}", file=sys.stderr)
    if args.markdown:
        Path(args.markdown).write_text(report, encoding="utf-8", newline="\n")
    if args.json:
        # One baseline: the numbers as before; several: keyed by baseline.
        payload = numbers["alone"] if list(numbers) == ["alone"] else numbers
        Path(args.json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
