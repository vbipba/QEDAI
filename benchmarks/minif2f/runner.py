"""Command-line runner for strict, resumable QEDAI miniF2F evaluation."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Optional, Sequence

from .dataset import (
    default_revision,
    expected_split_size,
    is_pinned_dataset,
    DATASET_ID,
    DATASET_REVISION,
    EXPECTED_SPLIT_SIZES,
    MATHLIB_COMPAT_PROFILE,
    MiniF2FProblem,
    declaration_matches_reference,
    load_problems,
    validate_reference_signatures,
)
from .metrics import build_summary, render_markdown

# The axioms of ordinary Mathlib proofs; anything else (sorryAx,
# Lean.ofReduceBool, a custom axiom) makes a verified proof not a pass.
STANDARD_AXIOMS = ("propext", "Classical.choice", "Quot.sound")


BUDGET_PROFILES: dict[str, dict[str, int]] = {
    "smoke": {
        "dpps_candidates": 1,
        "dpps_beam": 2,
        "dpps_iterations": 3,
        "dpps_verification_calls": 12,
        "convergence_chains": 2,
        "convergence_beam": 3,
        "convergence_verification_calls": 16,
        "sera_beam": 2,
        "sera_depth": 1,
        "sera_verification_calls": 4,
    },
    "economy": {
        "dpps_candidates": 2,
        "dpps_beam": 4,
        "dpps_iterations": 6,
        "dpps_verification_calls": 32,
        "convergence_chains": 4,
        "convergence_beam": 6,
        "convergence_verification_calls": 48,
        "sera_beam": 3,
        "sera_depth": 2,
        "sera_verification_calls": 8,
    },
    "standard": {
        "dpps_candidates": 3,
        "dpps_beam": 8,
        "dpps_iterations": 12,
        "dpps_verification_calls": 96,
        "convergence_chains": 10,
        "convergence_beam": 12,
        "convergence_verification_calls": 128,
        "sera_beam": 5,
        "sera_depth": 3,
        "sera_verification_calls": 20,
    },
}


def apply_budget_profile(system: Any, profile_name: str) -> dict[str, int]:
    profile = dict(BUDGET_PROFILES[profile_name])
    system.dpps.num_candidates = profile["dpps_candidates"]
    system.dpps.beam_size = profile["dpps_beam"]
    system.dpps.iteration_limit = profile["dpps_iterations"]
    system.dpps.max_verification_calls_per_subgoal = profile[
        "dpps_verification_calls"
    ]
    system.convergence_matcher.max_chains_to_generate = profile[
        "convergence_chains"
    ]
    system.convergence_matcher.beam_size = profile["convergence_beam"]
    system.convergence_matcher.max_verification_calls = profile[
        "convergence_verification_calls"
    ]
    system.error_repair.repair_beam_size = profile["sera_beam"]
    system.error_repair.max_repair_depth = profile["sera_depth"]
    system.error_repair.max_verification_calls = profile[
        "sera_verification_calls"
    ]
    return profile


def _safe_command(command: Sequence[str]) -> str:
    try:
        completed = subprocess.run(
            list(command), capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return (completed.stdout or completed.stderr).strip() or "unknown"


def _git_metadata() -> tuple[str, bool]:
    commit = os.getenv("QEDAI_GIT_COMMIT") or _safe_command(["git", "rev-parse", "HEAD"])
    dirty_output = _safe_command(["git", "status", "--porcelain"])
    dirty = dirty_output not in {"", "unknown"}
    return commit, dirty


def _mathlib_revision() -> str:
    try:
        payload = json.loads(Path("lake-manifest.json").read_text(encoding="utf-8"))
        for package in payload.get("packages", []):
            if package.get("name") == "mathlib":
                return str(package.get("rev", "unknown"))
    except (OSError, ValueError, TypeError):
        pass
    return "unknown"


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _catalogue(problems: Sequence[MiniF2FProblem]) -> list[dict[str, str]]:
    return [
        {
            "key": problem.key,
            "dataset_id": problem.dataset_id,
            "theorem_name": problem.theorem_name,
            "category": problem.category,
        }
        for problem in problems
    ]


def _read_excluded(path: str) -> set[str]:
    if not path:
        return set()
    return {
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


def _select_problems(
    problems: Sequence[MiniF2FProblem],
    args: argparse.Namespace,
) -> list[MiniF2FProblem]:
    selected = sorted(problems, key=lambda item: item.dataset_id)
    excluded = _read_excluded(getattr(args, "exclude_file", ""))
    if excluded:
        selected = [item for item in selected if item.dataset_id not in excluded]
    if args.ids:
        requested = {item.strip() for item in args.ids.split(",") if item.strip()}
        selected = [item for item in selected if item.dataset_id in requested]
        missing = requested - {item.dataset_id for item in selected}
        if missing:
            raise ValueError("Unknown miniF2F ids: " + ", ".join(sorted(missing)))
    if args.shuffle:
        random.Random(args.seed).shuffle(selected)
    if args.offset:
        selected = selected[args.offset :]
    if args.limit:
        selected = selected[: args.limit]
    if args.num_shards > 1:
        selected = [
            item
            for index, item in enumerate(selected)
            if index % args.num_shards == args.shard_index
        ]
    if not selected:
        raise ValueError("Problem selection is empty")
    return selected


def _failure_category(
    *,
    pipeline_success: bool,
    statement_match: bool,
    timed_out: bool,
    error_message: str,
    lean_output: str,
    final_verification_attempted: bool = False,
    final_verification_success: bool = False,
) -> str:
    if timed_out:
        return "benchmark_timeout"
    if pipeline_success and not statement_match:
        return "statement_mismatch"
    text = f"{error_message}\n{lean_output}".lower()
    # The model-alone baseline ends here by design; its prover errors would
    # otherwise be read as type mismatches and the like.
    if not pipeline_success and "prover-only mode" in text:
        return "prover_only_unsolved"
    if not pipeline_success and text.startswith("plain loop"):
        return "loop_unsolved"
    if not pipeline_success and text.startswith("sketch-and-prove"):
        return "sketch_unsolved"
    patterns = (
        ("configuration_error", ("missing required llm", "missing required api", "not configured")),
        ("model_api_error", ("rate limit", "unauthorized", "authentication", "api error", "connection error")),
        ("lean_timeout", ("verification timeout", "lean execution timed out", "timed out")),
        ("lean_infrastructure_error", ("unknown package", "no such file", "lean executable", "infrastructure_error")),
        ("formalization_error", ("autoformalization failed", "formalization recheck failed")),
        ("planning_error", ("proof planning failed", "replanning failed", "no subgoals")),
        ("retrieval_error", ("pgtm", "retrieval")),
        ("type_mismatch", ("type mismatch", "application type mismatch")),
        ("unknown_identifier", ("unknown identifier", "unknown constant")),
        ("missing_instance", ("failed to synthesize", "typeclass")),
        ("unsolved_goals", ("unsolved goal", "no complete chain")),
        ("forbidden_construct", ("forbidden construct", "forbidden proof")),
    )
    for category, needles in patterns:
        if any(needle in text for needle in needles):
            return category
    if final_verification_attempted and not final_verification_success:
        return "strict_reverification_failed"
    return "proof_search_exhausted" if not pipeline_success else "unknown"


def _estimated_cost(
    input_tokens: int,
    output_tokens: int,
    input_price: Optional[float],
    output_price: Optional[float],
) -> Optional[float]:
    if input_price is None and output_price is None:
        return None
    return (
        input_tokens * float(input_price or 0.0)
        + output_tokens * float(output_price or 0.0)
    ) / 1_000_000.0


class ResultStore:
    def __init__(self, output_dir: Path, *, resume: bool) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.attempts_path = output_dir / "attempts.jsonl"
        self.manifest_path = output_dir / "manifest.json"
        self.summary_path = output_dir / "summary.json"
        self.report_path = output_dir / "performance_report.md"
        self.matrix_path = output_dir / "performance_matrix.csv"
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
        last_nonempty = max(
            (index for index, line in enumerate(lines, start=1) if line.strip()),
            default=0,
        )
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # A process can be interrupted between writing and flushing its
                # final JSONL record.  Only that final non-empty line is safe to
                # ignore; corruption earlier in the run must stop resume.
                if line_number == last_nonempty:
                    continue
                raise
        return records

    @property
    def completed_keys(self) -> set[tuple[str, int]]:
        return {
            (str(item["problem_key"]), int(item["attempt"])) for item in self.records
        }

    async def append(self, record: dict[str, Any], proof_source: str = "") -> None:
        async with self._lock:
            if proof_source:
                safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", record["dataset_id"])
                proof_path = (
                    self.output_dir
                    / "proofs"
                    / record["split"]
                    / safe_id
                    / f"attempt_{record['attempt']}.lean"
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
            immutable = (
                "dataset_id",
                "dataset_revision",
                "split",
                "mode",
                "attempts",
                "model_name",
                "budget_profile",
                "component_profile",
                "final_verification_timeout_seconds",
                "problem_keys",
            )
            mismatches = [key for key in immutable if existing.get(key) != manifest.get(key)]
            if mismatches:
                raise ValueError(
                    "Resume configuration differs for: " + ", ".join(mismatches)
                )
            return
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    def finalise(
        self,
        manifest: Mapping[str, Any],
        catalogue: Sequence[Mapping[str, str]],
        args: argparse.Namespace,
    ) -> dict[str, Any]:
        summary = build_summary(
            self.records,
            catalogue,
            attempts_requested=args.attempts,
            expected_split_size=expected_split_size(args.dataset_id, args.split),
            mode=args.mode,
            split=args.split,
            pinned_dataset=is_pinned_dataset(args.dataset_id, args.dataset_revision),
        )
        self.summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        self.report_path.write_text(
            render_markdown(summary, manifest), encoding="utf-8", newline="\n"
        )
        rows = [{"scope": "overall", **summary["overall"]}] + [
            {"scope": item["category"], **item} for item in summary["by_category"]
        ]
        fields = (
            "scope",
            "problems",
            "complete_problems",
            "solved_problems",
            "solve_rate",
            "attempt_success_rate",
            "pipeline_success_rate",
            "statement_match_rate",
            "independent_lean_pass_rate",
            "mean_latency_seconds",
            "p95_latency_seconds",
            "mean_iterations",
            "input_tokens",
            "output_tokens",
            "estimated_cost_usd",
            "cost_accounting_coverage",
        )
        with self.matrix_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return summary


def _build_manifest(
    args: argparse.Namespace,
    problems: Sequence[MiniF2FProblem],
) -> dict[str, Any]:
    git_commit, git_dirty = _git_metadata()
    return {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": args.dataset_id,
        "dataset_revision": args.dataset_revision,
        "mathlib_compatibility_profile": MATHLIB_COMPAT_PROFILE,
        "mathlib_compatibility_transforms": dict(
            sorted(
                Counter(
                    transform
                    for problem in problems
                    for transform in problem.compatibility_transforms
                ).items()
            )
        ),
        "expected_split_size": expected_split_size(args.dataset_id, args.split),
        "excluded_statements": len(_read_excluded(getattr(args, "exclude_file", ""))),
        "split": args.split,
        "mode": args.mode,
        "attempts": args.attempts,
        "workers": args.workers,
        "max_iterations": args.max_iterations,
        "problem_timeout_seconds": args.problem_timeout,
        "final_verification_timeout_seconds": args.final_verification_timeout,
        "budget_profile": args.budget_profile,
        "component_profile": os.getenv("QEDAI_COMPONENT_PROFILE", "full"),
        "pipeline_mode": os.getenv("QEDAI_PIPELINE_MODE", "full").strip().lower() or "full",
        "fallback_strategy": os.getenv("QEDAI_FALLBACK", "classic").strip().lower() or "classic",
        "check_axioms": bool(getattr(args, "check_axioms", True)),
        "budget": BUDGET_PROFILES[args.budget_profile],
        "model_name": args.model_name or os.getenv("QEDAI_MODEL_NAME", ""),
        "model_endpoint": args.model_endpoint or os.getenv("QEDAI_MODEL_ENDPOINT", ""),
        "role_models": {
            role: os.getenv(f"QEDAI_{role.upper()}_MODEL_NAME", "")
            for role in ("formalizer", "planner", "dpps")
        },
        "prover": {
            name: os.getenv(f"QEDAI_PROVER_{name.upper()}", "")
            for name in (
                "model_name", "endpoint", "samples", "revisions", "max_tokens",
                "context_tokens", "temperature", "time_budget",
            )
        },
        "multi_agent": args.multi_agent,
        "seed": args.seed,
        "shuffle": args.shuffle,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "problem_keys": [item.key for item in problems],
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "lean_version": _safe_command(["lean", "--version"]),
        "mathlib_revision": _mathlib_revision(),
        "python_version": sys.version.split()[0],
        "datasets_version": _package_version("datasets"),
        "pyarrow_version": _package_version("pyarrow"),
        "input_price_per_million": args.input_price_per_million,
        "output_price_per_million": args.output_price_per_million,
        "solution_fields_exposed": False,
        "reference_statement_guard": True,
    }


async def _run_attempt(
    system: Any,
    problem: MiniF2FProblem,
    attempt: int,
    args: argparse.Namespace,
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
                use_multi_agent=args.multi_agent,
                formal_statement=(problem.formal_source if args.mode == "formal" else None),
            ),
            timeout=args.problem_timeout,
        )
    except asyncio.TimeoutError:
        timed_out = True
        runner_error = f"Benchmark wall-clock timeout after {args.problem_timeout}s"
    except Exception as exc:  # defensive boundary around external model clients
        runner_error = f"{type(exc).__name__}: {exc}"

    if result is None:
        # Cancelled (timeout) or crashed: keep what the pipeline had done so far,
        # which steps ran, their counters and the tokens, so the record is not empty.
        snapshot = getattr(system, "progress_snapshot", None)
        if callable(snapshot):
            try:
                result = SimpleNamespace(success=False, **snapshot())
            except Exception:  # telemetry must never fail the record
                result = None

    wall_time = time.perf_counter() - started
    proof_source = str(getattr(result, "lean_proof", "") or "")
    formalized_source = str(getattr(result, "formalized_code", "") or "")
    pipeline_success = bool(getattr(result, "success", False))
    formalization_match = bool(
        formalized_source and declaration_matches_reference(formalized_source, problem)
    )
    statement_match = bool(
        proof_source and declaration_matches_reference(proof_source, problem)
    )
    error_message = runner_error or str(getattr(result, "error_message", "") or "")
    pipeline_lean_output = str(getattr(result, "lean_output", "") or "")
    final_verification_attempted = False
    final_verification_success = False
    final_verification_time = 0.0
    final_lean_output = ""
    if pipeline_success and statement_match:
        final_verification_attempted = True
        verifier = getattr(system, "lean_verifier", None)
        if verifier is None or not hasattr(verifier, "verify_proof"):
            error_message = (
                error_message + "\n" if error_message else ""
            ) + "Benchmark strict verifier is unavailable"
        else:
            try:
                verification = await verifier.verify_proof(
                    proof_source,
                    timeout=max(1, int(args.final_verification_timeout)),
                )
                final_verification_success = bool(verification.success)
                final_verification_time = float(
                    getattr(verification, "verification_time", 0.0) or 0.0
                )
                final_lean_output = str(
                    getattr(verification, "lean_output", "") or ""
                )
                if not final_verification_success:
                    verification_error = str(
                        getattr(verification, "error_message", "")
                        or "Independent strict Lean re-verification failed"
                    )
                    error_message = (
                        error_message + "\n" if error_message else ""
                    ) + verification_error
            except Exception as exc:  # independent evaluator trust boundary
                error_message = (
                    error_message + "\n" if error_message else ""
                ) + f"Strict verifier error: {type(exc).__name__}: {exc}"
    # `#print axioms` is the semantic check: a proof that reached sorryAx,
    # Lean.ofReduceBool (native code) or a custom axiom is not a pass, however
    # it got past the token scan.
    axiom_report: dict[str, Any] = {"attempted": False, "axioms": [], "ok": True}
    if final_verification_success and getattr(args, "check_axioms", True):
        from benchmarks.proofbench.lean_env import check_axioms

        check = await asyncio.to_thread(
            check_axioms,
            proof_source,
            problem.theorem_name,
            STANDARD_AXIOMS,
            cwd=Path.cwd(),
            timeout=args.final_verification_timeout,
        )
        axiom_report = check.to_dict()
        if not check.ok:
            error_message = (error_message + "\n" if error_message else "") + (
                "Axiom check failed: " + (", ".join(check.axioms) or check.output[-300:])
            )
    # QED_LEAF (V2 stage 8): statement match against the protected statement,
    # axiom policy and kernel-level facts, independent of the pipeline's checks.
    gate_mode = str(getattr(args, "qed_leaf", "off") or "off")
    gate_report: dict[str, Any] = {"attempted": False, "status": "skipped"}
    if final_verification_success and axiom_report.get("ok", True) and gate_mode != "off":
        from backend.src.verifier.qed_leaf_gate import QEDLeafGate
        from benchmarks.proofbench.lean_env import qualified_theorem_name

        verdict = await asyncio.to_thread(
            QEDLeafGate().check,
            proof_source,
            problem.formal_source,
            qualified_theorem_name(proof_source, problem.theorem_name),
            Path.cwd(),
        )
        gate_report = verdict.to_dict()
        if gate_mode == "require" and not verdict.passed:
            error_message = (error_message + "\n" if error_message else "") + (
                f"QED_LEAF gate {verdict.status}: {verdict.reason}"
            )
    gate_ok = gate_mode != "require" or gate_report.get("status") == "passed"
    benchmark_success = bool(
        pipeline_success
        and statement_match
        and final_verification_success
        and axiom_report.get("ok", True)
        and gate_ok
    )
    lean_output = final_lean_output or pipeline_lean_output
    strategy = dict(getattr(result, "strategy", {}) or {})
    component_metrics = dict(getattr(result, "component_metrics", {}) or {})
    input_tokens = int(getattr(result, "input_tokens", 0) or 0)
    output_tokens = int(getattr(result, "output_tokens", 0) or 0)
    total_tokens = int(getattr(result, "total_tokens", 0) or 0)
    reported_calls = int(getattr(result, "llm_usage_reported_calls", 0) or 0)
    cost = _estimated_cost(
        input_tokens,
        output_tokens,
        args.input_price_per_million,
        args.output_price_per_million,
    )
    failure = (
        "none"
        if benchmark_success
        else "axioms_not_permitted"
        if final_verification_success and not axiom_report.get("ok", True)
        else f"qed_leaf_{gate_report.get('status', 'inconclusive')}"
        if final_verification_success and not gate_ok
        else _failure_category(
            pipeline_success=pipeline_success,
            statement_match=statement_match,
            timed_out=timed_out,
            error_message=error_message,
            lean_output=lean_output,
            final_verification_attempted=final_verification_attempted,
            final_verification_success=final_verification_success,
        )
    )
    record = {
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "problem_key": problem.key,
        "dataset_id": problem.dataset_id,
        "theorem_name": problem.theorem_name,
        "split": problem.split,
        "category": problem.category,
        "attempt": attempt,
        "mode": args.mode,
        "pipeline_success": pipeline_success,
        "formalization_match": formalization_match,
        "statement_match": statement_match,
        "benchmark_success": benchmark_success,
        "zero_error_verified": final_verification_success,
        "final_verification_attempted": final_verification_attempted,
        "final_verification_success": final_verification_success,
        "axioms": axiom_report,
        "axioms_ok": bool(axiom_report.get("ok", True)),
        "qed_leaf": gate_report,
        "timed_out": timed_out,
        "failure_category": failure,
        "error_message": error_message[:4000],
        "lean_output_tail": lean_output[-8000:],
        "wall_time_seconds": wall_time,
        "reported_total_time_seconds": float(getattr(result, "total_time", 0.0) or 0.0),
        "verification_time_seconds": float(
            getattr(result, "verification_time", 0.0) or 0.0
        ),
        "benchmark_reverification_time_seconds": final_verification_time,
        "iterations": int(getattr(result, "iterations", 0) or 0),
        "sera_verification_calls": int(strategy.get("sera_verification_calls", 0) or 0),
        "sera_repaired": bool(strategy.get("sera_repaired", False)),
        "sera_repair_actions": int(strategy.get("sera_repair_actions", 0) or 0),
        "sera_stop_reason": str(strategy.get("sera_stop_reason", "")),
        "planning_strategy": str(strategy.get("planning_strategy", "")),
        "whole_proof_model": str(strategy.get("whole_proof_model", "")),
        "components_used": list(getattr(result, "components_used", ()) or ()),
        "component_metrics": component_metrics,
        "llm_calls": int(getattr(result, "llm_calls", 0) or 0),
        "llm_usage_reported_calls": reported_calls,
        "token_usage_available": reported_calls > 0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": cost,
        "proof_sha256": (
            hashlib.sha256(proof_source.encode("utf-8")).hexdigest()
            if proof_source
            else ""
        ),
    }
    return record, proof_source


async def _run(args: argparse.Namespace) -> int:
    problems = load_problems(
        args.split,
        dataset_id=args.dataset_id,
        revision=args.dataset_revision,
        cache_dir=args.dataset_cache,
        offline=args.offline,
    )
    selected = _select_problems(problems, args)
    catalogue = _catalogue(selected)
    output_dir = Path(args.output_dir).resolve()
    store = ResultStore(output_dir, resume=args.resume)
    manifest = _build_manifest(args, selected)
    if args.validate_lean:
        validation = await asyncio.to_thread(
            validate_reference_signatures,
            selected,
            timeout_seconds=args.signature_timeout,
        )
        manifest["lean_signature_validation"] = validation.to_dict()
    store.write_manifest(manifest, resume=args.resume)
    (output_dir / "problems.json").write_text(
        json.dumps(catalogue, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    validation = manifest.get("lean_signature_validation")
    if validation and not validation["success"]:
        print(validation["output"], file=sys.stderr)
        return 2
    if validation and validation.get("failed_ids"):
        failed_ids = sorted(validation["failed_ids"])
        (output_dir / "uncompilable_ids.txt").write_text(
            "\n".join(failed_ids) + "\n", encoding="utf-8", newline="\n"
        )
        print(
            f"Statements that do not elaborate: {len(failed_ids)} of {len(selected)}; "
            f"ids in {output_dir / 'uncompilable_ids.txt'}"
        )
    elif validation and args.validate_lean:
        (output_dir / "uncompilable_ids.txt").write_text("", encoding="utf-8")
    if args.dry_run:
        print(
            f"Validated {len(selected)} {args.split} problems; no solution field was exposed."
        )
        return 0

    configured_model = args.model_name or os.getenv("QEDAI_MODEL_NAME", "")
    if not configured_model:
        raise RuntimeError(
            "A real benchmark requires an explicit model. Set QEDAI_MODEL_NAME "
            "or pass --model-name; QEDAI is an orchestration architecture, not "
            "a standalone checkpoint."
        )

    if args.model_name:
        os.environ["QEDAI_MODEL_NAME"] = args.model_name
    if args.model_endpoint:
        os.environ["QEDAI_MODEL_ENDPOINT"] = args.model_endpoint

    from backend.src.core.qedai_orchestrator import QEDAIOrchestrator
    from backend.src.utils.config import AIConfig

    config = AIConfig.from_env()
    queue: asyncio.Queue[tuple[MiniF2FProblem, int]] = asyncio.Queue()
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
                record, proof = await _run_attempt(system, problem, attempt, args)
                await store.append(record, proof)
                async with progress_lock:
                    progress += 1
                    print(
                        f"[{progress}/{total_pending}] worker={worker_id} "
                        f"{problem.dataset_id} attempt={attempt} "
                        f"status={'PASS' if record['benchmark_success'] else record['failure_category']} "
                        f"time={record['wall_time_seconds']:.1f}s",
                        flush=True,
                    )
            finally:
                queue.task_done()

    try:
        await asyncio.gather(*(worker(index + 1) for index in range(args.workers)))
    finally:
        summary = store.finalise(manifest, catalogue, args)
        print(f"Report: {store.report_path}")
        print(
            f"Coverage={summary['coverage']:.3f} "
            f"solve_rate={summary['overall']['solve_rate']:.3f} "
            f"official_eligible={summary['official_eligible']}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser = argparse.ArgumentParser(
        description="Run QEDAI against the pinned miniF2F Lean 4 benchmark."
    )
    parser.add_argument("--split", choices=("test", "valid"), default="test")
    parser.add_argument("--mode", choices=("formal", "end-to-end"), default="formal")
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument(
        "--dataset-revision",
        default=None,
        help="pinned revision; default: the pin of the chosen dataset",
    )
    parser.add_argument("--dataset-cache", default="data/benchmark_cache")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--problem-timeout", type=float, default=1800.0)
    parser.add_argument("--final-verification-timeout", type=float, default=300.0)
    parser.add_argument(
        "--check-axioms", action=argparse.BooleanOptionalAction, default=True,
        help="require `#print axioms` to report only propext, Classical.choice and Quot.sound",
    )
    parser.add_argument(
        "--qed-leaf", choices=("off", "record", "require"), default=os.getenv("QEDAI_QED_LEAF", "off"),
        help="run QED_LEAF on every verified proof (docs/QED_LEAF_GATE.md): record its verdict, "
             "or require `passed` for a solve; needs QEDAI_QED_LEAF_POLICY",
    )
    parser.add_argument(
        "--budget-profile", choices=tuple(BUDGET_PROFILES), default="standard"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--ids", default="")
    parser.add_argument(
        "--exclude-file",
        default="",
        help="file with one dataset id per line to leave out (statements that do not compile)",
    )
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--model-name", default="")
    parser.add_argument("--model-endpoint", default="")
    parser.add_argument("--multi-agent", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--input-price-per-million",
        type=float,
        default=(
            float(os.environ["QEDAI_BENCH_INPUT_PRICE_PER_MILLION"])
            if os.getenv("QEDAI_BENCH_INPUT_PRICE_PER_MILLION")
            else None
        ),
    )
    parser.add_argument(
        "--output-price-per-million",
        type=float,
        default=(
            float(os.environ["QEDAI_BENCH_OUTPUT_PRICE_PER_MILLION"])
            if os.getenv("QEDAI_BENCH_OUTPUT_PRICE_PER_MILLION")
            else None
        ),
    )
    parser.add_argument(
        "--output-dir", default=f"benchmark_results/minif2f/{timestamp}"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-lean", action="store_true")
    parser.add_argument("--signature-timeout", type=float, default=900.0)
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    for name in ("attempts", "workers", "max_iterations", "num_shards"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be >= 1")
    if args.problem_timeout <= 0:
        parser.error("--problem-timeout must be > 0")
    if args.final_verification_timeout <= 0:
        parser.error("--final-verification-timeout must be > 0")
    if args.signature_timeout <= 0:
        parser.error("--signature-timeout must be > 0")
    if args.offset < 0 or args.limit < 0:
        parser.error("--offset and --limit must be >= 0")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must satisfy 0 <= index < --num-shards")
    for name in ("input_price_per_million", "output_price_per_million"):
        value = getattr(args, name)
        if value is not None and value < 0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.dataset_revision = args.dataset_revision or default_revision(args.dataset_id)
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
