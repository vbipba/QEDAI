"""Re-check the saved proofs of a finished benchmark run with ``#print axioms``.

Usage (from the QEDAI checkout, with ``lake`` on PATH):

    python scripts/recheck_axioms.py benchmark_results/proofbench/glm-all
    python scripts/recheck_axioms.py benchmark_results/minif2f/full-qwen30b-goedel32b

Every attempt whose proof passed the strict Lean re-verification is compiled
again with ``#print axioms <full theorem name>`` appended, in the project the
run used (ProofBench: the manifest's ``proofbench_root``; miniF2F: the current
directory, i.e. the QEDAI Lake project).  A proof counts only when Lean reports
nothing beyond the problem's permitted axioms (normally propext,
Classical.choice, Quot.sound); ``sorryAx`` means the proof used ``sorry`` in
some form.

This repairs two defects of runs made before the fix: ProofBench's check read
the bare theorem name while Lean prints the namespaced one (every namespaced
target was rejected), and miniF2F runs had no axiom check at all.  The run's
own files are not modified; the verdicts go to ``<run>/axiom_recheck.json``,
which ``scripts/compare_runs.py`` reads.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.proofbench.lean_env import check_axioms  # noqa: E402

STANDARD_AXIOMS = ("propext", "Classical.choice", "Quot.sound")


def latest_attempts(path: Path) -> Dict[tuple, Dict[str, Any]]:
    latest: Dict[tuple, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            latest[(str(record["problem_key"]), int(record.get("attempt", 1)))] = record
    return latest


def proof_path(run: Path, record: Mapping[str, Any]) -> Path:
    if record.get("proof_file"):
        return run / str(record["proof_file"])
    return run / "proofs" / str(record["problem_id"]) / f"attempt_{int(record.get('attempt', 1))}.lean"


def permitted_axioms(manifest: Mapping[str, Any]) -> Dict[str, tuple]:
    """``problem_id -> permitted axioms`` for ProofBench-format runs (else empty)."""

    if "proofbench_root" not in manifest:
        return {}
    try:
        from benchmarks.proofbench.adapters import load_benchmark

        root = Path(str(manifest["proofbench_root"]))
        data_dir = REPO_ROOT / "data" / "benchmark_cache" / "arxivlean"
        problems, _ = load_benchmark(
            str(manifest.get("benchmark") or "proofbench"), root, str(manifest.get("subset") or ""), data_dir
        )
        return {item.problem_id: tuple(item.permitted_axioms) for item in problems}
    except Exception as exc:  # fall back to the standard axioms, loudly
        print(f"warning: could not load the problems' permitted axioms ({exc}); using {STANDARD_AXIOMS}", file=sys.stderr)
        return {}


def verdict(axioms: List[str], ok: bool) -> str:
    if ok:
        return "pass"
    if "sorryAx" in axioms:
        return "uses_sorry"
    if axioms:
        return "other_axioms"
    return "check_failed"  # did not compile, or Lean printed no axiom report for the theorem


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("run", help="benchmark run directory (holds attempts.jsonl and proofs/)")
    parser.add_argument("--project", default="", help="Lean project to compile in (default: from the manifest, else the current directory)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument(
        "--ids", default="",
        help="comma-separated problem ids or keys (e.g. test/amc12_2000_p20) to re-check only those; "
             "their verdicts are merged into an existing axiom_recheck.json instead of replacing it",
    )
    args = parser.parse_args(argv)

    run = Path(args.run).resolve()
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    project = Path(args.project or manifest.get("proofbench_root") or Path.cwd()).expanduser().resolve()
    permitted = permitted_axioms(manifest)
    wanted = {item.strip() for item in args.ids.split(",") if item.strip()}
    candidates = [
        record for record in latest_attempts(run / "attempts.jsonl").values()
        if record.get("final_verification_success")
        and (not wanted or wanted & {
            str(record["problem_key"]), str(record.get("problem_id") or ""), str(record.get("dataset_id") or ""),
            str(record["problem_key"]).split("/", 1)[-1],
        })
    ]
    if wanted and not candidates:
        print(f"none of {sorted(wanted)} passed the strict re-verification in {run.name}; nothing to re-check")
        return 1
    print(f"{run.name}: {len(candidates)} attempts passed the strict re-verification; checking axioms in {project}")

    def one(record: Dict[str, Any]) -> Dict[str, Any]:
        path = proof_path(run, record)
        problem_id = str(record.get("problem_id") or record.get("dataset_id") or record["problem_key"])
        base = {
            "problem_key": record["problem_key"],
            "problem_id": problem_id,
            "attempt": int(record.get("attempt", 1)),
            "recorded_success": bool(record.get("benchmark_success")),
            "recorded_failure": str(record.get("failure_category") or ""),
        }
        if not path.is_file():
            return {**base, "verdict": "proof_file_missing", "axioms": [], "ok": False}
        check = check_axioms(
            path.read_text(encoding="utf-8"),
            str(record["theorem_name"]),
            permitted.get(problem_id, STANDARD_AXIOMS),
            cwd=project,
            timeout=args.timeout,
        )
        return {
            **base,
            "verdict": verdict(list(check.axioms), check.ok),
            "axioms": list(check.axioms),
            "ok": bool(check.ok),
            "output_tail": check.output[-600:],
        }

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = sorted(pool.map(one, candidates), key=lambda item: (item["problem_key"], item["attempt"]))

    written = results
    target = run / "axiom_recheck.json"
    if wanted and target.is_file():
        # Partial re-check: keep the other problems' earlier verdicts.
        fresh = {(item["problem_key"], item["attempt"]) for item in results}
        earlier = json.loads(target.read_text(encoding="utf-8")).get("results", [])
        written = sorted(
            [item for item in earlier if (item["problem_key"], item.get("attempt", 1)) not in fresh] + results,
            key=lambda item: (item["problem_key"], item.get("attempt", 1)),
        )
    target.write_text(
        json.dumps({"project": str(project), "results": written}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    before = sum(item["recorded_success"] for item in results)
    after = sum(item["ok"] for item in results)
    print(f"accepted by the run: {before}   accepted after the axiom re-check: {after}")
    for item in results:
        if item["ok"] != item["recorded_success"]:
            change = "now accepted" if item["ok"] else "now rejected"
            print(f"  {item['problem_id']}: {change} ({item['verdict']}; axioms {', '.join(item['axioms']) or 'none reported'})")
    print(f"wrote {run / 'axiom_recheck.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
