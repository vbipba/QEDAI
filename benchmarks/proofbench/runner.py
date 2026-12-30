"""Command-line runner for QEDAI on ProofBench.

Differences from the miniF2F runner that matter:

* the benchmark executes *inside the ProofBench project* (``os.chdir``), so
  every Lean check, the REPL pool and the final verification use ProofBench's
  own toolchain, Mathlib pin and the Matroid fork;
* the toolchain of the project, of ``lake env lean`` and of the REPL binary
  must agree, or the run stops before any model is called;
* a pass needs the statement guard, the preamble guard, the strict Lean check
  and a ``#print axioms`` check against the problem's permitted axioms.

Usage (from the QEDAI repository root, with the model servers configured in
the environment):

    python -m benchmarks.proofbench --root ~/ProofBench --difficulty calibration \
        --output-dir benchmark_results/proofbench/calibration-1
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Mapping, Optional, Sequence

from benchmarks.minif2f.runner import (
    BUDGET_PROFILES,
    _estimated_cost,
    _failure_category,
    _git_metadata,
    _package_version,
    _safe_command,
    apply_budget_profile,
)

from .dataset import (
    REPO_ROOT,
    ProofBenchProblem,
    declaration_matches_reference,
    load_problems,
    prefix_matches_reference,
    resolve_root,
    select_problems,
    with_extra_imports,
)
from .adapters import BENCHMARKS, load_benchmark, olean_path
from .lean_env import check_axioms, check_toolchain, validate_statements
from .metrics import build_summary, render_markdown


class ResultStore:
    def __init__(self, output_dir: Path, *, resume: bool) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.attempts_path = output_dir / "attempts.jsonl"
        self.manifest_path = output_dir / "manifest.json"
        self.summary_path = output_dir / "summary.json"
        self.report_path = output_dir / "performance_report.md"
        self._lock = asyncio.Lock()
        if self.attempts_path.exists() and not resume:
            raise FileExistsError(
                f"{self.attempts_path} exists; use --resume or choose another output directory"
            )
        self.records = self._load_records()

    def _load_records(self) -> list[dict[str, Any]]:
        if not self.attempts_path.exists():
            return []
        records: list[dict[str, Any]] = []
        lines = self.attempts_path.read_text(encoding="utf-8").splitlines()
        last_nonempty = max((i for i, line in enumerate(lines, start=1) if line.strip()), default=0)
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if number == last_nonempty:
                    continue  # interrupted while writing the last record
                raise
        return records

    @property
    def completed_keys(self) -> set[tuple[str, int]]:
        return {(str(item["problem_key"]), int(item["attempt"])) for item in self.records}

    async def append(self, record: dict[str, Any], proof_source: str = "") -> None:
        async with self._lock:
            if proof_source:
                proof_path = (
                    self.output_dir / "proofs" / record["problem_id"] / f"attempt_{record['attempt']}.lean"
                )
                proof_path.parent.mkdir(parents=True, exist_ok=True)
                proof_path.write_text(proof_source, encoding="utf-8", newline="\n")
                record["proof_file"] = str(proof_path.relative_to(self.output_dir))
            with self.attempts_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self.records.append(record)

    def write_manifest(self, manifest: Mapping[str, Any], *, resume: bool) -> None:
        if resume and self.manifest_path.exists():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            immutable = ("proofbench_root", "attempts", "budget_profile", "problem_keys", "model_name", "extra_imports")
            # Manifests written before a key existed resume as its default.
            defaults = {"extra_imports": []}
            mismatches = [
                key for key in immutable
                if existing.get(key, defaults.get(key)) != manifest.get(key, defaults.get(key))
            ]
            if mismatches:
                raise ValueError("Resume configuration differs for: " + ", ".join(mismatches))
            return
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8", newline="\n",
        )

    def finalise(self, manifest: Mapping[str, Any], catalogue: Sequence[Mapping[str, str]]) -> dict[str, Any]:
        summary = build_summary(self.records, catalogue)
        self.summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8", newline="\n",
        )
        self.report_path.write_text(render_markdown(summary, manifest), encoding="utf-8", newline="\n")
        return summary


def _catalogue(problems: Sequence[ProofBenchProblem]) -> list[dict[str, str]]:
    return [
        {
            "key": item.key,
            "problem_id": item.problem_id,
            "name": item.name,
            "category": item.difficulty_group,
            "difficulty": item.difficulty,
            "theorem_name": item.theorem_name,
            "variants": ",".join(item.variants),
            "group_key": item.group_key,
        }
        for item in problems
    ]


def _extra_imports(args: argparse.Namespace) -> list[str]:
    return list(dict.fromkeys(item.strip() for item in str(args.extra_imports or "").split(",") if item.strip()))


def _select(problems: Sequence[ProofBenchProblem], args: argparse.Namespace) -> list[ProofBenchProblem]:
    selected = select_problems(
        problems,
        ids=[item for item in args.ids.split(",") if item.strip()],
        difficulties=[item for item in args.difficulty.split(",") if item.strip()],
    )
    selected.sort(key=lambda item: item.problem_id)
    if args.shuffle:
        random.Random(args.seed).shuffle(selected)
    if args.offset:
        selected = selected[args.offset:]
    if args.limit:
        selected = selected[: args.limit]
    if args.num_shards > 1:
        selected = [item for index, item in enumerate(selected) if index % args.num_shards == args.shard_index]
    if not selected:
        raise ValueError("Problem selection is empty")
    return selected


def _proofbench_commit(root: Path) -> str:
    try:
        import subprocess

        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, timeout=15, check=False
        )
        return completed.stdout.strip() or "unknown"
    except (OSError, Exception):
        return "unknown"


def _build_manifest(
    args: argparse.Namespace,
    root: Path,
    problems: Sequence[ProofBenchProblem],
    skipped: Sequence[Mapping[str, str]],
    toolchain: Mapping[str, Any],
) -> dict[str, Any]:
    git_commit, git_dirty = _git_metadata()
    return {
        "schema_version": 1,
        "benchmark": args.benchmark,
        "subset": args.subset,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "proofbench_root": str(root),
        "proofbench_commit": _proofbench_commit(root),
        "toolchain": dict(toolchain),
        "attempts": args.attempts,
        "workers": args.workers,
        "max_iterations": args.max_iterations,
        "problem_timeout_seconds": args.problem_timeout,
        "final_verification_timeout_seconds": args.final_verification_timeout,
        "check_axioms": args.check_axioms,
        "extra_imports": _extra_imports(args),
        "budget_profile": args.budget_profile,
        "budget": BUDGET_PROFILES[args.budget_profile],
        "difficulty_filter": args.difficulty,
        "model_name": args.model_name or os.getenv("QEDAI_MODEL_NAME", ""),
        "model_endpoint": args.model_endpoint or os.getenv("QEDAI_MODEL_ENDPOINT", ""),
        "role_models": {
            role: os.getenv(f"QEDAI_{role.upper()}_MODEL_NAME", "") for role in ("formalizer", "planner", "dpps")
        },
        "pipeline_mode": os.getenv("QEDAI_PIPELINE_MODE", "full").strip().lower() or "full",
        "fallback_strategy": os.getenv("QEDAI_FALLBACK", "classic").strip().lower() or "classic",
        "prover": {
            name: os.getenv(f"QEDAI_PROVER_{name.upper()}", "")
            for name in (
                "model_name", "endpoint", "samples", "revisions", "max_tokens", "context_tokens",
                "temperature", "time_budget", "prompt_profile",
            )
        },
        "further_provers": [
            os.getenv(f"QEDAI_PROVER{index}_MODEL_NAME", "")
            for index in range(2, 5)
            if os.getenv(f"QEDAI_PROVER{index}_MODEL_NAME", "")
        ],
        "lean_repl_binary": os.getenv("QEDAI_LEAN_REPL_BIN", ""),
        "seed": args.seed,
        "shuffle": args.shuffle,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "problem_keys": [item.key for item in problems],
        "skipped_problems": [dict(item) for item in skipped],
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python_version": sys.version.split()[0],
        "chromadb_version": _package_version("chromadb"),
        "solution_fields_exposed": False,
        "hidden_library_exposed": False,
        "reference_statement_guard": True,
        "preamble_guard": True,
    }


async def _run_attempt(
    system: Any,
    problem: ProofBenchProblem,
    attempt: int,
    args: argparse.Namespace,
    root: Path,
) -> tuple[dict[str, Any], str]:
    system.reset_adaptive_state()
    started = time.perf_counter()
    timed_out = False
    result = None
    runner_error = ""
    try:
        result = await asyncio.wait_for(
            system.solve_problem(
                problem.natural_language,
                max_iterations=args.max_iterations,
                model_name=args.model_name,
                use_multi_agent=False,
                formal_statement=problem.formal_source,
            ),
            timeout=args.problem_timeout,
        )
    except asyncio.TimeoutError:
        timed_out = True
        runner_error = f"Benchmark wall-clock timeout after {args.problem_timeout}s"
    except Exception as exc:  # defensive boundary around external model clients
        runner_error = f"{type(exc).__name__}: {exc}"

    wall_time = time.perf_counter() - started
    proof_source = str(getattr(result, "lean_proof", "") or "")
    pipeline_success = bool(getattr(result, "success", False))
    statement_match = bool(proof_source and declaration_matches_reference(proof_source, problem))
    prefix_match = bool(proof_source and prefix_matches_reference(proof_source, problem))
    error_message = runner_error or str(getattr(result, "error_message", "") or "")
    pipeline_lean_output = str(getattr(result, "lean_output", "") or "")

    final_attempted = False
    final_success = False
    final_time = 0.0
    final_output = ""
    axiom_report: dict[str, Any] = {"attempted": False, "axioms": [], "ok": True}
    if pipeline_success and statement_match and prefix_match:
        final_attempted = True
        verifier = getattr(system, "lean_verifier", None)
        if verifier is None or not hasattr(verifier, "verify_proof"):
            error_message = (error_message + "\n" if error_message else "") + "Benchmark strict verifier is unavailable"
        else:
            try:
                verification = await verifier.verify_proof(
                    proof_source, timeout=max(1, int(args.final_verification_timeout))
                )
                final_success = bool(verification.success)
                final_time = float(getattr(verification, "verification_time", 0.0) or 0.0)
                final_output = str(getattr(verification, "lean_output", "") or "")
                if not final_success:
                    error_message = (error_message + "\n" if error_message else "") + str(
                        getattr(verification, "error_message", "") or "Independent strict Lean re-verification failed"
                    )
            except Exception as exc:  # independent evaluator trust boundary
                error_message = (error_message + "\n" if error_message else "") + f"Strict verifier error: {type(exc).__name__}: {exc}"
        if final_success and args.check_axioms:
            check = await asyncio.to_thread(
                check_axioms,
                proof_source,
                problem.theorem_name,
                problem.permitted_axioms,
                cwd=root,
                timeout=args.final_verification_timeout,
            )
            axiom_report = check.to_dict()
            if not check.ok:
                error_message = (error_message + "\n" if error_message else "") + (
                    "Axiom check failed: " + (", ".join(check.axioms) or check.output[-300:])
                )
    elif pipeline_success and statement_match and not prefix_match:
        error_message = (error_message + "\n" if error_message else "") + (
            "Preamble guard: the proof changed a definition, instance, variable or notation of the problem file"
        )

    # QED_LEAF (V2 stage 8): statement match against the protected statement,
    # axiom policy and kernel-level facts, independent of the pipeline's checks.
    gate_mode = str(getattr(args, "qed_leaf", "off") or "off")
    gate_report: dict[str, Any] = {"attempted": False, "status": "skipped"}
    if final_success and axiom_report.get("ok", True) and gate_mode != "off":
        from backend.src.verifier.qed_leaf_gate import QEDLeafGate
        from .lean_env import qualified_theorem_name

        verdict = await asyncio.to_thread(
            QEDLeafGate().check,
            proof_source,
            problem.formal_source,
            qualified_theorem_name(proof_source, problem.theorem_name),
            root,
        )
        gate_report = verdict.to_dict()
        if gate_mode == "require" and not verdict.passed:
            error_message = (error_message + "\n" if error_message else "") + (
                f"QED_LEAF gate {verdict.status}: {verdict.reason}"
            )
    gate_ok = gate_mode != "require" or gate_report.get("status") == "passed"
    benchmark_success = bool(
        pipeline_success and statement_match and prefix_match and final_success and axiom_report.get("ok", True)
        and gate_ok
    )
    lean_output = final_output or pipeline_lean_output
    if benchmark_success:
        failure = ""
    elif pipeline_success and statement_match and not prefix_match:
        failure = "preamble_changed"
    elif final_success and not axiom_report.get("ok", True):
        failure = "axioms_not_permitted"
    elif final_success and not gate_ok:
        failure = f"qed_leaf_{gate_report.get('status', 'inconclusive')}"
    else:
        failure = _failure_category(
            pipeline_success=pipeline_success,
            statement_match=statement_match,
            timed_out=timed_out,
            error_message=error_message,
            lean_output=lean_output,
            final_verification_attempted=final_attempted,
            final_verification_success=final_success,
        )
    strategy = dict(getattr(result, "strategy", {}) or {})
    input_tokens = int(getattr(result, "input_tokens", 0) or 0)
    output_tokens = int(getattr(result, "output_tokens", 0) or 0)
    record = {
        "schema_version": 1,
        "benchmark": problem.benchmark,
        "group_key": problem.group_key,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "problem_key": problem.key,
        "problem_id": problem.problem_id,
        "name": problem.name,
        "theorem_name": problem.theorem_name,
        "difficulty": problem.difficulty,
        "category": problem.difficulty_group,
        "variants": list(problem.variants),
        "attempt": attempt,
        "pipeline_success": pipeline_success,
        "statement_match": statement_match,
        "prefix_match": prefix_match,
        "benchmark_success": benchmark_success,
        "final_verification_attempted": final_attempted,
        "final_verification_success": final_success,
        "axioms": axiom_report,
        "axioms_ok": bool(axiom_report.get("ok", True)),
        "qed_leaf": gate_report,
        "timed_out": timed_out,
        "failure_category": failure,
        "error_message": error_message[:4000],
        "lean_output_tail": lean_output[-8000:],
        "wall_time_seconds": wall_time,
        "reported_total_time_seconds": float(getattr(result, "total_time", 0.0) or 0.0),
        "verification_time_seconds": float(getattr(result, "verification_time", 0.0) or 0.0),
        "benchmark_reverification_time_seconds": final_time,
        "iterations": int(getattr(result, "iterations", 0) or 0),
        "planning_strategy": str(strategy.get("planning_strategy", "")),
        "whole_proof_model": str(strategy.get("whole_proof_model", "")),
        "components_used": list(getattr(result, "components_used", []) or []),
        "component_metrics": dict(getattr(result, "component_metrics", {}) or {}),
        "llm_calls": int(getattr(result, "llm_calls", 0) or 0),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": int(getattr(result, "total_tokens", 0) or 0),
        "estimated_cost_usd": _estimated_cost(
            input_tokens, output_tokens, args.input_price_per_million, args.output_price_per_million
        ),
        "proof_sha256": hashlib.sha256(proof_source.encode("utf-8")).hexdigest() if proof_source else "",
    }
    return record, proof_source


def _absolute_env_path(name: str, default: str) -> None:
    """Make a path-valued setting absolute before the working directory changes."""
    value = os.getenv(name, default)
    if value and not Path(value).is_absolute():
        os.environ[name] = str((REPO_ROOT / value).resolve())


async def _run(args: argparse.Namespace) -> int:
    root = _project_root(args)
    data_dir = Path(args.data_dir).resolve() if args.data_dir else REPO_ROOT / "data" / "benchmark_cache" / "arxivlean"
    problems, skipped = load_benchmark(args.benchmark, root, args.subset, data_dir)
    selected = _select(problems, args)
    extra_imports = _extra_imports(args)
    if extra_imports:
        selected = [with_extra_imports(item, extra_imports) for item in selected]
    if args.list_modules:
        modules = sorted({item.module for item in selected if item.module})
        print(" ".join(modules))
        return 0
    catalogue = _catalogue(selected)
    output_dir = Path(args.output_dir or f"benchmark_results/{args.benchmark}/{_TIMESTAMP}").resolve()
    store = ResultStore(output_dir, resume=args.resume)

    repl_binary = os.getenv("QEDAI_LEAN_REPL_BIN", "").strip() or None
    toolchain = check_toolchain(root, repl_binary, run_lake=not args.skip_toolchain_check)
    if args.validate_lean:
        missing = [
            item.problem_id for item in selected
            if (path := olean_path(root, item)) is not None and not path.is_file()
        ]
        toolchain_dict = toolchain.to_dict()
        toolchain_dict["unbuilt_modules"] = missing
        if missing:
            toolchain.problems.append(
                f"{len(missing)} selected problem module(s) have no .olean (run `lake build` in {root}): "
                + ", ".join(missing[:10])
            )
    manifest = _build_manifest(args, root, selected, skipped, toolchain.to_dict())
    store.write_manifest(manifest, resume=args.resume)
    (output_dir / "problems.json").write_text(
        json.dumps(catalogue, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    if skipped:
        print(f"Skipped {len(skipped)} problem file(s) that cannot be targets:", file=sys.stderr)
        for item in skipped:
            print(f"  {item['problem_id']}: {item['reason']}", file=sys.stderr)
    for problem_text in toolchain.problems:
        print(f"Toolchain: {problem_text}", file=sys.stderr)
    if toolchain.problems and not args.allow_toolchain_mismatch:
        print("Refusing to run with a toolchain problem; pass --allow-toolchain-mismatch to override.", file=sys.stderr)
        return 2
    if not repl_binary:
        print(
            "Warning: QEDAI_LEAN_REPL_BIN is unset; every search-time check will start a fresh Lean "
            "process inside ProofBench (minutes per check).", file=sys.stderr,
        )
    if args.validate_statements:
        if not repl_binary:
            print("--validate-statements needs QEDAI_LEAN_REPL_BIN.", file=sys.stderr)
            return 2
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        failures = await validate_statements(
            selected, repl_binary, root, pool_size=args.workers or 2, timeout=args.final_verification_timeout
        )
        (output_dir / "statement_validation.json").write_text(
            json.dumps(failures, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"Statements that elaborate: {len(selected) - len(failures)} of {len(selected)}.")
        for problem_id, message in sorted(failures.items())[:20]:
            print(f"  {problem_id}: {message}")
    if args.dry_run:
        print(
            f"Validated {len(selected)} {args.benchmark} problems in {root}; "
            f"toolchain {toolchain.project_toolchain}."
        )
        return 0

    configured_model = args.model_name or os.getenv("QEDAI_MODEL_NAME", "")
    if not configured_model:
        raise RuntimeError("Set QEDAI_MODEL_NAME or pass --model-name; QEDAI needs an explicit model.")
    if args.model_name:
        os.environ["QEDAI_MODEL_NAME"] = args.model_name
    if args.model_endpoint:
        os.environ["QEDAI_MODEL_ENDPOINT"] = args.model_endpoint

    # QEDAI's checkers run in the current directory; from here on that is the
    # ProofBench project.  Repository-relative settings are pinned first.
    _absolute_env_path("QEDAI_VECTOR_DB_PATH", "./data/vector_db")
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    os.chdir(root)

    from backend.src.core.qedai_orchestrator import QEDAIOrchestrator
    from backend.src.utils.config import AIConfig

    config = AIConfig.from_env()
    queue: asyncio.Queue[tuple[ProofBenchProblem, int]] = asyncio.Queue()
    completed = store.completed_keys
    for problem in selected:
        for attempt in range(1, args.attempts + 1):
            if (problem.key, attempt) not in completed:
                queue.put_nowait((problem, attempt))
    total_pending = queue.qsize()
    progress_lock = asyncio.Lock()
    progress = 0

    async def worker(worker_id: int) -> None:
        nonlocal progress
        system = QEDAIOrchestrator(config)
        apply_budget_profile(system, args.budget_profile)
        while True:
            try:
                problem, attempt = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                record, proof = await _run_attempt(system, problem, attempt, args, root)
                await store.append(record, proof)
                async with progress_lock:
                    progress += 1
                    print(
                        f"[{progress}/{total_pending}] worker={worker_id} {problem.problem_id} "
                        f"({problem.difficulty_group}) attempt={attempt} "
                        f"status={'PASS' if record['benchmark_success'] else record['failure_category']} "
                        f"time={record['wall_time_seconds']:.1f}s",
                        flush=True,
                    )
            finally:
                queue.task_done()

    try:
        await asyncio.gather(*(worker(index + 1) for index in range(args.workers)))
    finally:
        summary = store.finalise(manifest, catalogue)
        overall = summary["overall"]
        print(f"Report: {store.report_path}")
        print(
            f"solved={overall['solved_problems']}/{overall['problems']} "
            f"solve_rate={overall['solve_rate']:.3f} axiom_failures={overall['axiom_check_failed_problems']}"
        )
    return 0


_TIMESTAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _project_root(args: argparse.Namespace) -> Path:
    """The Lean project the benchmark runs in (ArXivLean borrows ProofBench's Mathlib)."""
    if args.benchmark in ("proofbench", "arxivlean"):
        return resolve_root(args.root) if args.benchmark == "proofbench" else _lake_project(args.root or str(REPO_ROOT / "ProofBench"))
    if not args.root:
        raise ValueError(f"--root is required for {args.benchmark} (the benchmark's Lean checkout)")
    return _lake_project(args.root)


def _lake_project(path: str) -> Path:
    root = Path(path).expanduser().resolve()
    if not any((root / name).is_file() for name in ("lakefile.toml", "lakefile.lean")):
        raise ValueError(f"{root} is not a Lake project (no lakefile)")
    return root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run QEDAI on a Lean benchmark inside the benchmark's own Lean project.")
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="proofbench")
    parser.add_argument(
        "--subset", default="",
        help="lean-eval: v1 (default), active, all; arxivlean: all (default) or 0326,0626,0926; "
             "formal-conjectures: FC100SolvedSet1 (default), FC100SolvedSet2, FC100OpenSet1, FC100OpenSet2",
    )
    parser.add_argument("--data-dir", default="", help="arxivlean: where the pinned dataset files are cached")
    parser.add_argument("--list-modules", action="store_true", help="print the Lean modules the selection needs built, then exit")
    parser.add_argument(
        "--validate-statements", action="store_true",
        help="compile every selected statement with `sorry` through the REPL and report those that do not elaborate",
    )
    parser.add_argument("--root", default="", help="the benchmark's Lean project (ProofBench: QEDAI_PROOFBENCH_ROOT or ./ProofBench)")
    parser.add_argument("--ids", default="", help="comma-separated problem ids, e.g. P013,P014")
    parser.add_argument(
        "--difficulty", default="all",
        help="comma-separated groups: calibration, undergraduate, research, open, other, all",
    )
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--problem-timeout", type=float, default=3600.0)
    parser.add_argument("--final-verification-timeout", type=float, default=900.0)
    parser.add_argument("--budget-profile", choices=tuple(BUDGET_PROFILES), default="standard")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--model-name", default="")
    parser.add_argument("--model-endpoint", default="")
    parser.add_argument("--check-axioms", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--qed-leaf", choices=("off", "record", "require"), default=os.getenv("QEDAI_QED_LEAF", "off"),
        help="run QED_LEAF on every verified proof (docs/QED_LEAF_GATE.md): record its verdict, "
             "or require `passed` for a solve; needs QEDAI_QED_LEAF_POLICY",
    )
    parser.add_argument(
        "--extra-imports", default="",
        help="comma-separated modules added to every target's imports, e.g. Mathlib "
             "(ProofBench allows Mathlib proper and ProofBench.Mathlib_Problems.*)",
    )
    parser.add_argument("--validate-lean", action="store_true", help="also require built .olean files for the selection")
    parser.add_argument("--skip-toolchain-check", action="store_true", help="do not run `lake env lean --version`")
    parser.add_argument("--allow-toolchain-mismatch", action="store_true")
    parser.add_argument("--input-price-per-million", type=float, default=None)
    parser.add_argument("--output-price-per-million", type=float, default=None)
    parser.add_argument("--output-dir", default="", help="default benchmark_results/<benchmark>/<timestamp>")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    for name in ("attempts", "workers", "max_iterations", "num_shards"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be >= 1")
    if args.problem_timeout <= 0 or args.final_verification_timeout <= 0:
        parser.error("timeouts must be > 0")
    if args.offset < 0 or args.limit < 0:
        parser.error("--offset and --limit must be >= 0")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must satisfy 0 <= index < --num-shards")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        print("Benchmark interrupted; completed JSONL records can be resumed.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
