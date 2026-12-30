"""One-screen summary of QEDAI's components across many runs.

Usage (from the QEDAI checkout):

    python scripts/component_summary.py benchmark_results/minif2f/compare-test benchmark_results/minif2f/compare-test-full
    python scripts/component_summary.py benchmark_results/*/compare-* --all-arms

Each argument is a run folder (holding attempts.jsonl) or a folder of runs, such
as a comparison stage with one folder per arm.  By default only arms that run
QEDAI's pipeline are shown (``qedai-*``, ``classic-*`` and plain runs);
``--all-arms`` adds the ``alone-*`` baselines.

Table 1 attributes every solved problem to the stage that produced it:

* prover, first round: a whole-proof candidate verified without Lean feedback;
* prover, revision: verified after one or more Lean-error revision rounds;
* sketch: sketch-and-prove (a Lean-checked sketch whose gaps the prover filled);
* completion: verified subgoal islands completed by the model;
* classic: planner -> PGTM -> DPPS -> convergence -> Pareto -> SERA.

Table 2 shows how much work each component did and how often it succeeded,
summed over all problems of the run.  Axiom re-check verdicts
(``axiom_recheck.json``, scripts/recheck_axioms.py) override recorded ones,
exactly as in scripts/compare_runs.py.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping


def load_run(run: Path) -> Dict[str, Dict[str, Any]]:
    """``problem_key -> latest record`` with the axiom re-check applied."""
    records: Dict[str, Dict[str, Any]] = {}
    for line in (run / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a record still being written
        records[str(record["problem_key"])] = record
    recheck = run / "axiom_recheck.json"
    if recheck.is_file():
        for item in json.loads(recheck.read_text(encoding="utf-8")).get("results", []):
            record = records.get(str(item["problem_key"]))
            if record is not None:
                record["benchmark_success"] = bool(item["ok"])
    return records


def find_runs(arguments: Iterable[str], all_arms: bool) -> List[Path]:
    runs: List[Path] = []
    for argument in arguments:
        path = Path(argument)
        candidates = [path] if (path / "attempts.jsonl").is_file() else sorted(
            child for child in path.iterdir() if child.is_dir() and (child / "attempts.jsonl").is_file()
        ) if path.is_dir() else []
        for run in candidates:
            if not all_arms and run.name.startswith("alone-"):
                continue
            if run.name.endswith("-crashed"):
                continue  # runs kept only as a record of a server crash
            if run.resolve() not in {item.resolve() for item in runs}:
                runs.append(run)
    return runs


def stage(record: Mapping[str, Any]) -> str:
    strategy = str(record.get("planning_strategy") or "")
    used = record.get("components_used") or []
    if strategy in ("refinement", "sketch_prove_replan"):
        return "refine"
    if strategy == "plain_loop":
        return "loop"
    if strategy == "sketch_prove":
        return "sketch"
    if strategy == "partial_completion" or "PartialProofCompletion" in used:
        return "completion"
    if strategy == "whole_proof" or ("WholeProofStep" in used and "ProofPlanningStep" not in used):
        rounds = int(((record.get("component_metrics") or {}).get("whole_proof") or {}).get("revision_rounds", 0) or 0)
        return "revision" if rounds > 0 else "first"
    return "classic"


def totals(records: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, float]]:
    summed: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for record in records:
        for component, values in (record.get("component_metrics") or {}).items():
            if isinstance(values, Mapping):
                for key, value in values.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        summed[component][key] += float(value)
    return summed


def ratio(done: float, total: float) -> str:
    return f"{int(done)}/{int(total)}" if total else "-"


def label(run: Path) -> str:
    parts = run.resolve().parts
    if "benchmark_results" in parts:
        return "/".join(parts[parts.index("benchmark_results") + 1:])
    return run.name


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("paths", nargs="+", help="run folders or folders of runs")
    parser.add_argument("--all-arms", action="store_true", help="also show the alone-<model> baselines")
    args = parser.parse_args(argv)
    runs = find_runs(args.paths, args.all_arms)
    if not runs:
        print("no runs with records found")
        return 1

    rows = []
    for run in runs:
        records = list(load_run(run).values())
        solved = [r for r in records if r.get("benchmark_success")]
        stages = defaultdict(int)
        for record in solved:
            stages[stage(record)] += 1
        tokens = [int(r.get("total_tokens", 0) or 0) for r in records]
        rows.append((run, records, solved, stages, totals(records), mean(tokens) if tokens else 0))

    width = max(len(label(row[0])) for row in rows)
    print("Table 1: where the solved problems come from\n")
    print(f"{'run':{width}}  {'done':>5} {'solved':>6}  {'1st try':>7} {'revision':>8} {'sketch':>6} {'refine':>6} {'complet.':>8} {'classic':>7} {'loop':>5}  {'tokens/problem':>14}")
    for run, records, solved, stages, _, tokens in rows:
        print(
            f"{label(run):{width}}  {len(records):5d} {len(solved):6d}  {stages['first']:7d} {stages['revision']:8d} "
            f"{stages['sketch']:6d} {stages['refine']:6d} {stages['completion']:8d} {stages['classic']:7d} {stages['loop']:5d}  {tokens:14,.0f}"
        )

    print("\nTable 2: component activity (successes / attempts, summed over the run)\n")
    print(
        f"{'run':{width}}  {'sketches ok':>12} {'gaps proved':>12} {'gaps refuted':>12} {'repaired':>9} {'DPPS closed':>12} "
        f"{'completion':>10} {'converg.':>8} {'pareto':>6} {'SERA':>6}"
    )
    for run, records, _, _, summed, _ in rows:
        sketch, planner, dpps = summed.get("sketch", {}), summed.get("planner", {}), summed.get("dpps", {})
        completion, convergence = summed.get("completion", {}), summed.get("convergence", {})
        pareto, sera = summed.get("pareto", {}), summed.get("sera", {})
        print(
            f"{label(run):{width}}  {ratio(sketch.get('sketches_valid', 0), sketch.get('sketch_checks', 0)):>12} "
            f"{ratio(sketch.get('holes_proved', 0), sketch.get('holes', 0)):>12} "
            f"{ratio(sketch.get('holes_refuted', 0), sketch.get('refutation_checks', 0)):>12} "
            f"{ratio(planner.get('repaired_subgoals', 0), planner.get('rejected_subgoals', 0)):>9} "
            f"{ratio(dpps.get('verified_subgoals', 0), dpps.get('subgoals', 0)):>12} "
            f"{ratio(completion.get('verified', 0), completion.get('calls', 0)):>10} "
            f"{ratio(convergence.get('chains_generated', 0), convergence.get('calls', 0)):>8} "
            f"{int(pareto.get('calls', 0)):>6} {ratio(sera.get('recovered', 0), sera.get('calls', 0)):>6}"
        )
    print(
        "\nsketches ok: sketches Lean accepted / checked; gaps proved: sketch gaps the prover proved / gaps; "
        "gaps refuted: gaps with a counterexample / gaps checked; "
        "repaired: Lean-rejected subgoals the planner restated / rejected; DPPS closed: subgoals proved / searched; "
        "completion: verified / attempts; converg.: proof chains / calls; pareto: calls; SERA: recovered / calls."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
