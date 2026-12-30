"""Robust SERA-VGP verification, repair, and retry controller.

This module implements the white-paper boundary between the global Pareto
frontier and the final Lean trust boundary.  It deliberately treats every
generated edit as untrusted: a repair is never returned as a proof until Lean
accepts it and a second clean reconstruction accepts the same source.

The controller implements six policies:

* portfolio-first verification of the global Pareto frontier;
* structured Lean-error parsing and error-directed routing;
* a verifier-gated local repair beam (B <= 5, depth <= 3, <= 20 Lean calls);
* optional, tightly-scoped LLM repair only after deterministic repair stalls;
* re-Pareto filtering of verifier-accepted repairs; and
* selective PGTM/DPPS restart directives with explicit stopping reasons.

The historical ``ErrorRepairModule.analyze_and_repair`` interface remains
available for callers that have not migrated.  That compatibility method only
returns *proposals* and never labels an unverified patch successful.
"""

from __future__ import annotations

import asyncio
import copy
import difflib
import hashlib
import inspect
import logging
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


FORBIDDEN_PROOF_TOKENS = re.compile(
    r"\b(?:sorry|admit|axiom|unsafe|native_decide)\b", re.IGNORECASE
)
LEAN_LOCATION = re.compile(
    r"(?P<path>(?:[A-Za-z]:)?[^\n:]*?\.lean):(?P<line>\d+):(?P<column>\d+)"
)
LEAN_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*")


class RepairRoute(str, Enum):
    """The smallest upstream component that should be restarted."""

    LOCAL_REPAIR = "LOCAL_REPAIR"
    PGTM_REFRESH = "PGTM_REFRESH"
    DPPS_RESUME = "DPPS_RESUME"
    PLANNER_REPLAN = "PLANNER_REPLAN"
    FORMALIZATION_RECHECK = "FORMALIZATION_RECHECK"
    STOP = "STOP"


class StopReason(str, Enum):
    """Auditable terminal conditions for one SERA-VGP invocation."""

    VERIFIED = "VERIFIED"
    EMPTY_PORTFOLIO = "EMPTY_PORTFOLIO"
    UNSAFE_PORTFOLIO = "UNSAFE_PORTFOLIO"
    VERIFICATION_BUDGET_EXHAUSTED = "VERIFICATION_BUDGET_EXHAUSTED"
    REPEATED_ERROR = "REPEATED_ERROR"
    NO_PROGRESS = "NO_PROGRESS"
    MAX_REPAIR_DEPTH = "MAX_REPAIR_DEPTH"
    NO_SAFE_REPAIR = "NO_SAFE_REPAIR"
    INFRASTRUCTURE_FAILURE = "INFRASTRUCTURE_FAILURE"


@dataclass
class ErrorAnalysis:
    """Structured Lean failure evidence used by repair and routing."""

    # Backward-compatible fields.
    error_type: str
    severity: str
    error_message: str
    location: str
    suggested_fix: str
    extraction_confidence: float = 0.8

    # Robust SERA-VGP fields.
    line: Optional[int] = None
    column: Optional[int] = None
    fingerprint: str = ""
    failed_tactic: str = ""
    unknown_identifier: str = ""
    expected_type: str = ""
    actual_type: str = ""
    unresolved_goals: int = 0
    recoverable: bool = True
    verifier_distance: float = math.inf
    repeated_count: int = 1
    affected_subgoal_ids: Tuple[int, ...] = ()
    route: RepairRoute = RepairRoute.DPPS_RESUME


@dataclass
class RepairAction:
    """One local proof edit and its verifier outcome."""

    repair_id: int = 0
    repair_type: str = ""
    original_proof: str = ""
    repaired_proof: Optional[str] = None
    confidence: float = 0.0
    explanation: str = ""
    error_location: Optional[str] = None
    depth: int = 1
    source: str = "deterministic"
    replacement: str = ""
    memory_key: Tuple[str, str, str] = ()
    parent_hash: str = ""
    verifier_checked: bool = False
    verified: bool = False
    lean_output: str = ""
    verifier_distance: float = math.inf


@dataclass
class VerificationAttempt:
    """Trace entry for a portfolio, repair, or clean-recheck Lean call."""

    proof_id: int
    chain_id: int
    proof_hash: str
    source: str
    depth: int
    is_valid: bool
    verification_time: float
    lean_output: str = ""
    error_fingerprint: str = ""
    clean_recheck: bool = False
    repair_id: Optional[int] = None


@dataclass
class RetryDirective:
    """Selective restart command consumed by the QEDAI orchestrator."""

    route: RepairRoute
    affected_subgoal_ids: Tuple[int, ...] = ()
    invalidate_subgoal_ids: Tuple[int, ...] = ()
    blacklist_tactics: Tuple[str, ...] = ()
    feedback: Tuple[str, ...] = ()
    reason: str = ""
    refresh_retrieval: bool = False
    resume_dpps: bool = False
    replan: bool = False
    reformalize: bool = False


@dataclass
class ErrorRepairResult:
    """Complete output of ROBUST-SERA-VGP."""

    # Historical API.
    errors_analyzed: List[ErrorAnalysis] = field(default_factory=list)
    repair_actions: List[RepairAction] = field(default_factory=list)
    repaired_proofs: List[str] = field(default_factory=list)
    require_replanning: bool = False
    replanning_suggestions: List[str] = field(default_factory=list)
    repair_time: float = 0.0
    success: bool = False
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    # Robust controller output.
    verified_proof: Optional[str] = None
    verified_chain: Optional[Any] = None
    verified_chain_id: Optional[int] = None
    verified_result: Optional[Any] = None
    verification_calls: int = 0
    verification_attempts: List[VerificationAttempt] = field(default_factory=list)
    retry_directive: Optional[RetryDirective] = None
    stop_reason: StopReason = StopReason.NO_PROGRESS
    pareto_result: Optional[Any] = None
    failure_evidence: List[str] = field(default_factory=list)

    @property
    def successful_repairs_count(self) -> int:
        """Count only repairs that were actually accepted by Lean."""

        return sum(1 for action in self.repair_actions if action.verified)


@dataclass
class RepairMemoryEntry:
    """Positive/negative verifier evidence for a contextual repair tactic."""

    tactic: str
    successes: int = 0
    failures: int = 0
    mean_distance_gain: float = 0.0

    @property
    def score(self) -> float:
        return (self.successes + 1.0) / (self.successes + self.failures + 2.0)


@dataclass
class _RepairNode:
    chain: Any
    proof_code: str
    analysis: ErrorAnalysis
    depth: int
    baseline_distance: float
    action: Optional[RepairAction] = None


@dataclass
class _VerificationOutcome:
    chain: Any
    proof_code: str
    action: Optional[RepairAction]
    result: Any
    analysis: Optional[ErrorAnalysis]
    source: str
    depth: int


class _VerifierFailure:
    """VerifiedProof-compatible result for a verifier infrastructure exception."""

    def __init__(self, proof_id: int, proof_code: str, message: str, elapsed: float):
        self.proof_id = proof_id
        self.proof_code = proof_code
        self.is_valid = False
        self.verification_time = elapsed
        self.error_details = None
        self.lean_output = f"error: verifier infrastructure failure: {message}"
        self.confidence_score = 0.0


def stable_proof_hash(proof_code: str) -> str:
    """Canonical hash used to prevent repair and verification loops."""

    material = "\n".join(line.rstrip() for line in str(proof_code).replace("\r", "").split("\n")).strip()
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def dependency_descendants(
    subgoal_specs: Optional[Mapping[int, Mapping[str, Any]] | Sequence[Mapping[str, Any]]],
    affected_subgoal_ids: Iterable[int],
) -> Tuple[int, ...]:
    """Return affected subgoals and all transitive dependency descendants."""

    affected = {int(item) for item in affected_subgoal_ids}
    if not subgoal_specs:
        return tuple(sorted(affected))
    if isinstance(subgoal_specs, Mapping):
        specs = {int(key): value for key, value in subgoal_specs.items()}
    else:
        specs = {
            int(item.get("subgoal_id", item.get("id", index))): item
            for index, item in enumerate(subgoal_specs)
        }
    dependents: Dict[int, Set[int]] = {subgoal_id: set() for subgoal_id in specs}
    for subgoal_id, spec in specs.items():
        raw_dependencies = (
            spec.get("dependencies", ())
            if isinstance(spec, Mapping)
            else getattr(spec, "dependencies", ())
        )
        for dependency in raw_dependencies or ():
            dependents.setdefault(int(dependency), set()).add(subgoal_id)
    queue = list(affected)
    while queue:
        current = queue.pop(0)
        for dependent in dependents.get(current, ()):
            if dependent not in affected:
                affected.add(dependent)
                queue.append(dependent)
    return tuple(sorted(affected))


def merge_subgoal_candidate_cache(
    cache: Mapping[int, Sequence[Any]],
    updates: Mapping[int, Sequence[Any]],
    refreshed_subgoal_ids: Optional[Iterable[int]] = None,
    max_candidates_per_subgoal: int = 8,
    blacklist_tactics: Iterable[str] = (),
) -> Dict[int, List[Any]]:
    """Merge selective DPPS results while preserving unaffected verified work."""

    output = {int(key): list(value) for key, value in cache.items()}
    refreshed = (
        {int(item) for item in refreshed_subgoal_ids}
        if refreshed_subgoal_ids is not None
        else {int(key) for key in updates}
    )
    blacklist = {str(item).strip() for item in blacklist_tactics if str(item).strip()}

    for subgoal_id in refreshed:
        combined = [*updates.get(subgoal_id, ()), *output.get(subgoal_id, ())]
        unique: Dict[str, Any] = {}
        for candidate in combined:
            if not getattr(candidate, "verified", True):
                continue
            tactics = _candidate_tactics(candidate)
            if any(tactic in blacklist for tactic in tactics):
                continue
            key = str(getattr(candidate, "lean_state_hash", "")).strip()
            if not key:
                key = stable_proof_hash(
                    str(getattr(candidate, "proof_script", "")) or "\n".join(tactics)
                )
            previous = unique.get(key)
            if previous is None or _candidate_quality(candidate) > _candidate_quality(previous):
                unique[key] = candidate
        ranked = sorted(
            unique.values(),
            key=lambda item: (-_candidate_quality(item), stable_proof_hash(str(getattr(item, "proof_script", "")))),
        )
        if ranked:
            output[subgoal_id] = ranked[: max(1, int(max_candidates_per_subgoal))]
        else:
            output.pop(subgoal_id, None)
    return output


class RobustSERAVGPController:
    """Portfolio verifier plus bounded Structured Error Repair controller."""

    def __init__(
        self,
        portfolio_batch_size: int = 3,
        max_portfolio_candidates: int = 8,
        repair_beam_size: int = 5,
        max_repair_depth: int = 3,
        max_verification_calls: int = 20,
        max_repeated_errors: int = 3,
        no_progress_patience: int = 2,
        max_llm_proposals: int = 2,
        max_llm_changed_lines: int = 3,
    ) -> None:
        self.portfolio_batch_size = max(1, int(portfolio_batch_size))
        self.max_portfolio_candidates = max(1, int(max_portfolio_candidates))
        self.repair_beam_size = min(5, max(1, int(repair_beam_size)))
        self.max_repair_depth = min(3, max(1, int(max_repair_depth)))
        self.max_verification_calls = min(20, max(2, int(max_verification_calls)))
        self.max_repeated_errors = max(2, int(max_repeated_errors))
        self.no_progress_patience = max(1, int(no_progress_patience))
        self.max_llm_proposals = min(2, max(0, int(max_llm_proposals)))
        self.max_llm_changed_lines = max(1, int(max_llm_changed_lines))
        self.logger = logging.getLogger(__name__)
        self.repair_counter = 0
        self.repair_memory: Dict[Tuple[str, str, str], Dict[str, RepairMemoryEntry]] = {}
        self._session_error_counts: Counter[str] = Counter()
        self._session_seen_proofs: Set[str] = set()
        self.error_patterns = self._init_error_patterns()

    def begin_problem(self) -> None:
        """Reset loop-detection state while retaining learned repair memory."""

        self._session_error_counts.clear()
        self._session_seen_proofs.clear()

    @staticmethod
    def _init_error_patterns() -> Dict[str, str]:
        return {
            "unknown identifier": "unknown_identifier",
            "unknown constant": "unknown_identifier",
            "unknown module prefix": "import_error",
            "could not find": "import_error",
            "application type mismatch": "type_mismatch",
            "type mismatch": "type_mismatch",
            "failed to synthesize": "missing_instance",
            "did not find instance of the pattern": "failed_rewrite",
            "rewrite tactic failed": "failed_rewrite",
            "unsolved metavariable": "metavariable_unsolved",
            "declaration has metavariables": "metavariable_unsolved",
            "unexpected token": "syntax_error",
            "invalid syntax": "syntax_error",
            "unexpected identifier; expected tactic": "tactic_failure",
            "unknown tactic": "tactic_failure",
            "tactic '": "tactic_failure",
            "tactic failed": "tactic_failure",
            "no goals to be solved": "unchanged_state",
            "timeout": "timeout",
            "unsolved goals": "unsolved_goals",
            "unsolved goal": "unsolved_goals",
            "vacuous": "semantic_drift",
            "contains 'sorry'": "forbidden_construct",
            "uses sorry": "forbidden_construct",
        }

    async def verify_repair_portfolio(
        self,
        proof_chains: Sequence[Any],
        selected_proofs: Sequence[Tuple[int, Any]],
        subgoal_candidates: Mapping[int, Sequence[Any]],
        verifier: Callable[[int, str], Awaitable[Any]],
        pareto_filter: Optional[Any] = None,
        subgoal_specs: Optional[Mapping[int, Mapping[str, Any]] | Sequence[Mapping[str, Any]]] = None,
        llm_repair_callback: Optional[
            Callable[[str, ErrorAnalysis, Mapping[int, Sequence[Any]]], Awaitable[Sequence[str] | str]]
        ] = None,
    ) -> ErrorRepairResult:
        """Verify Pareto candidates, repair locally, and emit a selective retry.

        ``verifier`` must execute the complete source in a fresh Lean process.
        Every accepted source is sent through it twice before being returned.
        """

        started = time.time()
        attempts: List[VerificationAttempt] = []
        analyses: List[ErrorAnalysis] = []
        repair_actions: List[RepairAction] = []
        failure_nodes: List[_RepairNode] = []
        failure_evidence: List[str] = []
        warnings: List[str] = []
        verification_calls = 0
        last_pareto_result: Optional[Any] = None

        chain_by_id = {int(getattr(chain, "chain_id", index)): chain for index, chain in enumerate(proof_chains)}
        ordered_ids: List[int] = []
        for item in selected_proofs or ():
            try:
                chain_id = int(item[0])
            except (TypeError, ValueError, IndexError):
                continue
            if chain_id in chain_by_id and chain_id not in ordered_ids:
                ordered_ids.append(chain_id)
        for chain_id in chain_by_id:
            if chain_id not in ordered_ids:
                ordered_ids.append(chain_id)

        if not ordered_ids:
            directive = self._build_retry_directive(
                [], subgoal_specs, StopReason.EMPTY_PORTFOLIO, fallback_ids=subgoal_candidates.keys()
            )
            return ErrorRepairResult(
                require_replanning=True,
                replanning_suggestions=self._directive_suggestions(directive),
                repair_time=time.time() - started,
                success=False,
                error_message="No proof chains were provided to SERA-VGP",
                retry_directive=directive,
                stop_reason=StopReason.EMPTY_PORTFOLIO,
            )

        async def verify_batch(
            items: Sequence[Tuple[Any, str, Optional[RepairAction]]],
            source: str,
            depth: int,
            clean_recheck: bool = False,
        ) -> List[_VerificationOutcome]:
            nonlocal verification_calls
            capacity = self.max_verification_calls - verification_calls
            selected = list(items[:capacity])
            if not selected:
                return []

            async def call_one(chain: Any, proof_code: str, action: Optional[RepairAction]) -> Any:
                proof_id = int(getattr(chain, "chain_id", 0))
                call_started = time.perf_counter()
                try:
                    result = verifier(proof_id, proof_code)
                    if inspect.isawaitable(result):
                        result = await result
                    return result
                except Exception as exc:  # Lean workers are outside this trust boundary.
                    self.logger.exception("SERA-VGP verifier call failed")
                    return _VerifierFailure(
                        proof_id, proof_code, str(exc), time.perf_counter() - call_started
                    )

            raw_results = await asyncio.gather(
                *(call_one(chain, proof_code, action) for chain, proof_code, action in selected)
            )
            verification_calls += len(raw_results)
            outcomes: List[_VerificationOutcome] = []
            for (chain, proof_code, action), result in zip(selected, raw_results):
                valid = _result_is_valid(result) and _proof_is_safe(proof_code)
                output = _verification_output(result)
                analysis = None
                if not valid:
                    if _result_is_valid(result) and not _proof_is_safe(proof_code):
                        output = "error: proof contains a forbidden trust-bypass construct"
                    analysis = self.analyze_error(output, proof_code, chain)
                    analyses.append(analysis)
                    failure_evidence.append(output[:1600])
                attempt = VerificationAttempt(
                    proof_id=int(getattr(result, "proof_id", getattr(chain, "chain_id", 0))),
                    chain_id=int(getattr(chain, "chain_id", 0)),
                    proof_hash=stable_proof_hash(proof_code),
                    source=source,
                    depth=depth,
                    is_valid=valid,
                    verification_time=float(getattr(result, "verification_time", 0.0) or 0.0),
                    lean_output=output,
                    error_fingerprint=analysis.fingerprint if analysis else "",
                    clean_recheck=clean_recheck,
                    repair_id=action.repair_id if action else None,
                )
                attempts.append(attempt)
                if action is not None:
                    action.verifier_checked = True
                    # ``verified`` means the repair survived the mandatory
                    # clean reconstruction, not merely its first Lean pass.
                    action.verified = bool(valid and clean_recheck)
                    action.lean_output = output
                    action.verifier_distance = 0.0 if valid else analysis.verifier_distance
                outcomes.append(
                    _VerificationOutcome(chain, proof_code, action, result, analysis, source, depth)
                )
            return outcomes

        async def clean_confirm(
            valid_outcomes: Sequence[_VerificationOutcome],
        ) -> Optional[_VerificationOutcome]:
            nonlocal last_pareto_result
            if not valid_outcomes:
                return None
            ranked, pareto_result = self._repareto_outcomes(
                valid_outcomes, subgoal_candidates, pareto_filter
            )
            if pareto_result is not None:
                last_pareto_result = pareto_result
            for outcome in ranked:
                if verification_calls >= self.max_verification_calls:
                    return None
                clean = await verify_batch(
                    [(outcome.chain, outcome.proof_code, outcome.action)],
                    "clean_recheck",
                    outcome.depth,
                    clean_recheck=True,
                )
                if clean and clean[0].analysis is None:
                    if outcome.action is not None:
                        outcome.action.verified = True
                        self._record_memory(outcome.action, None, success=True, distance_gain=1.0)
                    return clean[0]
                if clean:
                    failed = clean[0]
                    if outcome.action is not None:
                        outcome.action.verified = False
                        self._record_memory(outcome.action, failed.analysis, success=False, distance_gain=0.0)
                    if failed.analysis is not None:
                        failure_nodes.append(
                            _RepairNode(
                                failed.chain,
                                failed.proof_code,
                                failed.analysis,
                                failed.depth,
                                failed.analysis.verifier_distance,
                                failed.action,
                            )
                        )
            return None

        # Phase A: verify the ranked portfolio before spending any repair calls.
        portfolio: List[Tuple[Any, str, Optional[RepairAction]]] = []
        unsafe_count = 0
        for chain_id in ordered_ids:
            chain = chain_by_id[chain_id]
            proof_code = str(getattr(chain, "complete_proof", ""))
            proof_hash = stable_proof_hash(proof_code)
            if not proof_code or proof_hash in self._session_seen_proofs:
                continue
            self._session_seen_proofs.add(proof_hash)
            if not _proof_is_safe(proof_code):
                unsafe_count += 1
                analysis = self.analyze_error(
                    "error: proof contains sorry, admit, axiom, unsafe, or native_decide",
                    proof_code,
                    chain,
                )
                analyses.append(analysis)
                failure_nodes.append(
                    _RepairNode(chain, proof_code, analysis, 0, analysis.verifier_distance)
                )
                continue
            portfolio.append((chain, proof_code, None))
            if len(portfolio) >= self.max_portfolio_candidates:
                break

        for offset in range(0, len(portfolio), self.portfolio_batch_size):
            # Preserve one call for the required clean reconstruction.
            if verification_calls >= self.max_verification_calls - 1:
                break
            batch = portfolio[offset : offset + self.portfolio_batch_size]
            batch = batch[: self.max_verification_calls - verification_calls - 1]
            outcomes = await verify_batch(batch, "pareto_portfolio", 0)
            valid = [outcome for outcome in outcomes if outcome.analysis is None]
            for outcome in outcomes:
                if outcome.analysis is not None:
                    failure_nodes.append(
                        _RepairNode(
                            outcome.chain,
                            outcome.proof_code,
                            outcome.analysis,
                            0,
                            outcome.analysis.verifier_distance,
                        )
                    )
            confirmed = await clean_confirm(valid)
            if confirmed is not None:
                return self._success_result(
                    confirmed,
                    analyses,
                    repair_actions,
                    attempts,
                    verification_calls,
                    started,
                    last_pareto_result,
                    failure_evidence,
                )

        if not portfolio and unsafe_count:
            stop_reason = StopReason.UNSAFE_PORTFOLIO
        elif any(analysis.error_type == "infrastructure_error" for analysis in analyses):
            stop_reason = StopReason.INFRASTRUCTURE_FAILURE
        elif verification_calls >= self.max_verification_calls:
            stop_reason = StopReason.VERIFICATION_BUDGET_EXHAUSTED
        else:
            stop_reason = StopReason.NO_SAFE_REPAIR

        # Phase B: bounded deterministic repair beam.  A failed edit can stay
        # in the beam only if its verifier distance is below the original D0.
        beam = sorted(
            [node for node in failure_nodes if node.analysis.recoverable],
            key=lambda node: (node.analysis.verifier_distance, node.analysis.fingerprint),
        )[: self.repair_beam_size]
        no_progress_rounds = 0
        reached_depth = 0
        repeated_stall = False

        repair_depths = range(1, self.max_repair_depth + 1) if beam else ()
        for depth in repair_depths:
            reached_depth = depth
            if verification_calls >= self.max_verification_calls - 1:
                stop_reason = StopReason.VERIFICATION_BUDGET_EXHAUSTED
                break
            proposals: List[Tuple[Any, str, Optional[RepairAction]]] = []
            for node in beam:
                if node.analysis.repeated_count >= self.max_repeated_errors:
                    repeated_stall = True
                    continue
                for action in self._generate_local_repairs(
                    node.proof_code, node.analysis, subgoal_candidates, depth
                ):
                    proof_hash = stable_proof_hash(action.repaired_proof or "")
                    if not action.repaired_proof or proof_hash in self._session_seen_proofs:
                        continue
                    self._session_seen_proofs.add(proof_hash)
                    action.parent_hash = stable_proof_hash(node.proof_code)
                    repair_actions.append(action)
                    proposals.append((node.chain, action.repaired_proof, action))
                    if len(proposals) >= self.repair_beam_size:
                        break
                if len(proposals) >= self.repair_beam_size:
                    break

            if not proposals:
                no_progress_rounds += 1
                stop_reason = StopReason.REPEATED_ERROR if repeated_stall else StopReason.NO_SAFE_REPAIR
                break

            proposals = proposals[: self.max_verification_calls - verification_calls - 1]
            outcomes = await verify_batch(proposals, "deterministic_repair", depth)
            valid_repairs: List[_VerificationOutcome] = []
            next_nodes: List[_RepairNode] = []
            for outcome in outcomes:
                action = outcome.action
                if outcome.analysis is None:
                    repaired_chain = self._clone_repaired_chain(
                        outcome.chain,
                        outcome.proof_code,
                        action,
                        proof_chains,
                        verification_calls,
                    )
                    valid_repairs.append(
                        _VerificationOutcome(
                            repaired_chain,
                            outcome.proof_code,
                            action,
                            outcome.result,
                            None,
                            outcome.source,
                            outcome.depth,
                        )
                    )
                    continue

                if outcome.analysis.repeated_count >= self.max_repeated_errors:
                    repeated_stall = True
                self._record_memory(action, outcome.analysis, success=False, distance_gain=0.0)
                if (
                    outcome.analysis.verifier_distance < self._baseline_for_action(action, beam)
                    and outcome.analysis.repeated_count < self.max_repeated_errors
                ):
                    parent_baseline = self._baseline_for_action(action, beam)
                    next_nodes.append(
                        _RepairNode(
                            outcome.chain,
                            outcome.proof_code,
                            outcome.analysis,
                            depth,
                            parent_baseline,
                            action,
                        )
                    )

            confirmed = await clean_confirm(valid_repairs)
            if confirmed is not None:
                return self._success_result(
                    confirmed,
                    analyses,
                    repair_actions,
                    attempts,
                    verification_calls,
                    started,
                    last_pareto_result,
                    failure_evidence,
                )

            if next_nodes:
                no_progress_rounds = 0
                beam = self._select_repair_beam(next_nodes)
                stop_reason = StopReason.MAX_REPAIR_DEPTH
            else:
                no_progress_rounds += 1
                if no_progress_rounds >= self.no_progress_patience or not beam:
                    stop_reason = StopReason.REPEATED_ERROR if repeated_stall else StopReason.NO_PROGRESS
                    break

        # Phase C: targeted LLM patching is a last resort, restricted to the
        # failed line/local block and at most two proposals.
        if (
            llm_repair_callback is not None
            and self.max_llm_proposals > 0
            and verification_calls < self.max_verification_calls - 1
            and failure_nodes
        ):
            llm_items: List[Tuple[Any, str, Optional[RepairAction]]] = []
            sources = sorted(
                (node for node in failure_nodes if node.analysis.recoverable),
                key=lambda node: (node.analysis.verifier_distance, node.analysis.fingerprint),
            )
            for node in sources[: self.max_llm_proposals]:
                try:
                    raw = llm_repair_callback(node.proof_code, node.analysis, subgoal_candidates)
                    if inspect.isawaitable(raw):
                        raw = await raw
                except Exception as exc:
                    warnings.append(f"Targeted LLM repair failed: {exc}")
                    continue
                for repaired, replacement in self._normalize_llm_repairs(
                    node.proof_code, node.analysis, raw
                ):
                    proof_hash = stable_proof_hash(repaired)
                    if proof_hash in self._session_seen_proofs:
                        continue
                    self._session_seen_proofs.add(proof_hash)
                    action = self._new_action(
                        "targeted_llm",
                        node.proof_code,
                        repaired,
                        0.35,
                        "Targeted model patch restricted to the failed Lean line/block",
                        node.analysis,
                        min(self.max_repair_depth, node.depth + 1),
                        "llm",
                        replacement,
                    )
                    repair_actions.append(action)
                    llm_items.append((node.chain, repaired, action))
                    if len(llm_items) >= self.max_llm_proposals:
                        break
                if len(llm_items) >= self.max_llm_proposals:
                    break

            llm_items = llm_items[: self.max_verification_calls - verification_calls - 1]
            llm_outcomes = await verify_batch(
                llm_items, "targeted_llm_repair", self.max_repair_depth
            )
            valid_llm: List[_VerificationOutcome] = []
            for outcome in llm_outcomes:
                if outcome.analysis is None:
                    repaired_chain = self._clone_repaired_chain(
                        outcome.chain,
                        outcome.proof_code,
                        outcome.action,
                        proof_chains,
                        verification_calls,
                    )
                    valid_llm.append(
                        _VerificationOutcome(
                            repaired_chain,
                            outcome.proof_code,
                            outcome.action,
                            outcome.result,
                            None,
                            outcome.source,
                            outcome.depth,
                        )
                    )
                else:
                    self._record_memory(outcome.action, outcome.analysis, False, 0.0)
            confirmed = await clean_confirm(valid_llm)
            if confirmed is not None:
                return self._success_result(
                    confirmed,
                    analyses,
                    repair_actions,
                    attempts,
                    verification_calls,
                    started,
                    last_pareto_result,
                    failure_evidence,
                )

        if any(analysis.error_type == "infrastructure_error" for analysis in analyses):
            stop_reason = StopReason.INFRASTRUCTURE_FAILURE
        elif verification_calls >= self.max_verification_calls:
            stop_reason = StopReason.VERIFICATION_BUDGET_EXHAUSTED
        elif repeated_stall:
            stop_reason = StopReason.REPEATED_ERROR
        elif reached_depth >= self.max_repair_depth and beam:
            stop_reason = StopReason.MAX_REPAIR_DEPTH

        directive = self._build_retry_directive(
            analyses,
            subgoal_specs,
            stop_reason,
            fallback_ids=(
                subgoal_id
                for chain in proof_chains
                for subgoal_id in getattr(chain, "subgoal_proof_indices", {}).keys()
            ),
        )
        return ErrorRepairResult(
            errors_analyzed=analyses,
            repair_actions=repair_actions,
            repaired_proofs=[
                action.repaired_proof
                for action in repair_actions
                if action.verified and action.repaired_proof
            ],
            require_replanning=directive.route in {
                RepairRoute.PLANNER_REPLAN,
                RepairRoute.FORMALIZATION_RECHECK,
            },
            replanning_suggestions=self._directive_suggestions(directive),
            repair_time=time.time() - started,
            success=False,
            error_message=directive.reason or "No proof passed clean Lean verification",
            warnings=warnings,
            verification_calls=verification_calls,
            verification_attempts=attempts,
            retry_directive=directive,
            stop_reason=stop_reason,
            pareto_result=last_pareto_result,
            failure_evidence=_deduplicate_text(failure_evidence)[-32:],
        )

    def analyze_error(
        self,
        lean_error_message: str,
        failing_proof: str = "",
        chain: Optional[Any] = None,
    ) -> ErrorAnalysis:
        """Parse a Lean diagnostic into a normalized repair/routing record."""

        message = str(lean_error_message or "Unknown Lean verification error")
        lower = message.lower()
        category = "unknown_error"

        # Trust-boundary failures outrank ordinary compiler categories.
        if FORBIDDEN_PROOF_TOKENS.search(failing_proof) or any(
            needle in lower
            for needle in ("contains 'sorry'", "uses sorry", "forbidden trust-bypass")
        ):
            category = "forbidden_construct"
        elif any(needle in lower for needle in ("vacuous", "vacuousdefinition", "vacuuoustheorem")):
            category = "semantic_drift"
        elif "verifier infrastructure failure" in lower:
            category = "infrastructure_error"
        else:
            for pattern, candidate in self.error_patterns.items():
                if pattern in lower:
                    category = candidate
                    break
            if category == "unknown_error" and "error:" not in lower:
                category = "infrastructure_error"

        location_match = LEAN_LOCATION.search(message)
        line = int(location_match.group("line")) if location_match else None
        column = int(location_match.group("column")) if location_match else None
        location = location_match.group(0) if location_match else "unknown"

        unknown_identifier = ""
        identifier_match = re.search(
            r"(?:unknown identifier|unknown constant)\s+['`\"]?([^'`\"\s]+)",
            message,
            re.IGNORECASE,
        )
        if identifier_match:
            unknown_identifier = identifier_match.group(1).strip("'`\".,")

        failed_tactic = ""
        tactic_match = re.search(r"tactic\s+['`\"]([^'`\"]+)['`\"]\s+failed", message, re.IGNORECASE)
        if tactic_match:
            failed_tactic = tactic_match.group(1).strip()
        elif line is not None:
            proof_lines = failing_proof.replace("\r", "").split("\n")
            if 1 <= line <= len(proof_lines) and _is_tactic_line(proof_lines[line - 1]):
                failed_tactic = proof_lines[line - 1].strip()

        expected_type = _capture_after_label(message, "expected")
        actual_type = _capture_after_label(message, "has type") or _capture_after_label(message, "actual")
        unresolved_goals = _extract_goal_count(message)
        affected = _infer_affected_subgoals(message, failing_proof, line, chain)
        route = self._route_for_category(category)
        recoverable = category not in {
            "forbidden_construct",
            "semantic_drift",
            "infrastructure_error",
            "syntax_error",
        }
        distance = _verifier_distance(category, unresolved_goals, message)
        fingerprint_material = "|".join(
            (
                category,
                _normalize_diagnostic(message),
                failed_tactic.split(maxsplit=1)[0] if failed_tactic else "",
                unknown_identifier,
                ",".join(str(item) for item in affected),
            )
        )
        fingerprint = hashlib.sha256(fingerprint_material.encode("utf-8")).hexdigest()[:20]
        self._session_error_counts[fingerprint] += 1
        repeated = self._session_error_counts[fingerprint]
        if repeated >= self.max_repeated_errors and failed_tactic:
            category = "repeated_tactic"
            route = RepairRoute.DPPS_RESUME

        severity = "critical" if category in {
            "forbidden_construct",
            "semantic_drift",
            "formalization_error",
            "infrastructure_error",
        } else "warning"
        return ErrorAnalysis(
            error_type=category,
            severity=severity,
            error_message=message,
            location=location,
            suggested_fix=self._suggest_fix(category, message),
            extraction_confidence=0.95 if category != "unknown_error" else 0.45,
            line=line,
            column=column,
            fingerprint=fingerprint,
            failed_tactic=failed_tactic,
            unknown_identifier=unknown_identifier,
            expected_type=expected_type,
            actual_type=actual_type,
            unresolved_goals=unresolved_goals,
            recoverable=recoverable,
            verifier_distance=distance,
            repeated_count=repeated,
            affected_subgoal_ids=affected,
            route=route,
        )

    # Backward-compatible parser name.
    def _analyze_lean_error(self, lean_error_message: str, failing_proof: str = "") -> ErrorAnalysis:
        return self.analyze_error(lean_error_message, failing_proof)

    async def analyze_and_repair(
        self,
        lean_error_message: str,
        failing_proof: str,
        subgoal_candidates: Dict[int, List[Any]],
        pareto_ranking: Optional[List[Tuple[int, Dict[str, Any]]]] = None,
    ) -> ErrorRepairResult:
        """Compatibility API that returns safe proposals, never fake success."""

        started = time.time()
        analysis = self.analyze_error(lean_error_message, failing_proof)
        actions = self._generate_local_repairs(
            failing_proof, analysis, subgoal_candidates, depth=1
        )
        directive = self._build_retry_directive(
            [analysis], None, StopReason.NO_SAFE_REPAIR, fallback_ids=subgoal_candidates.keys()
        )
        return ErrorRepairResult(
            errors_analyzed=[analysis],
            repair_actions=actions,
            repaired_proofs=[],
            require_replanning=directive.route in {
                RepairRoute.PLANNER_REPLAN,
                RepairRoute.FORMALIZATION_RECHECK,
            },
            replanning_suggestions=self._directive_suggestions(directive),
            repair_time=time.time() - started,
            success=False,
            warnings=["Repair proposals require Lean verification before use"],
            retry_directive=directive,
            stop_reason=StopReason.NO_SAFE_REPAIR,
        )

    async def _attempt_repair(
        self,
        error_analysis: ErrorAnalysis,
        failing_proof: str,
        subgoal_candidates: Dict[int, List[Any]],
    ) -> List[RepairAction]:
        return self._generate_local_repairs(failing_proof, error_analysis, subgoal_candidates, 1)

    def _repair_tactic_failure(
        self, failing_proof: str, subgoal_candidates: Dict[int, List[Any]]
    ) -> Optional[RepairAction]:
        analysis = self.analyze_error("error: tactic failed", failing_proof)
        actions = self._generate_local_repairs(failing_proof, analysis, subgoal_candidates, 1)
        return actions[0] if actions else None

    def _repair_missing_import(
        self, failing_proof: str, error_analysis: ErrorAnalysis
    ) -> Optional[RepairAction]:
        actions = self._generate_import_repairs(failing_proof, error_analysis, 1)
        return actions[0] if actions else None

    def _repair_type_error(self, failing_proof: str) -> Optional[RepairAction]:
        analysis = self.analyze_error("error: type mismatch", failing_proof)
        actions = self._generate_local_repairs(failing_proof, analysis, {}, 1)
        return actions[0] if actions else None

    def _generate_local_repairs(
        self,
        failing_proof: str,
        analysis: ErrorAnalysis,
        subgoal_candidates: Mapping[int, Sequence[Any]],
        depth: int,
    ) -> List[RepairAction]:
        if not analysis.recoverable or not _proof_is_safe(failing_proof):
            return []

        actions: List[RepairAction] = []
        if analysis.error_type in {"unknown_identifier", "import_error", "missing_instance"}:
            actions.extend(self._generate_import_repairs(failing_proof, analysis, depth))

        alternatives = self._repair_tactics(analysis, subgoal_candidates)
        target_indices = _target_tactic_indices(failing_proof, analysis.line)
        for alternative in alternatives:
            if analysis.failed_tactic and alternative == analysis.failed_tactic:
                continue
            repaired = ""
            repair_type = "tactic_replacement"
            if target_indices:
                repaired = _replace_line(failing_proof, target_indices[0], alternative)
            elif analysis.error_type in {
                "unsolved_goals",
                "metavariable_unsolved",
                "missing_instance",
            }:
                repaired = _insert_closing_tactic(
                    failing_proof,
                    analysis.affected_subgoal_ids[0] if analysis.affected_subgoal_ids else None,
                    alternative,
                )
                repair_type = "bounded_goal_closure"
            if not repaired or repaired == failing_proof or not _proof_is_safe(repaired):
                continue
            actions.append(
                self._new_action(
                    repair_type,
                    failing_proof,
                    repaired,
                    0.65 if alternative in {"assumption", "rfl", "simp", "simpa"} else 0.5,
                    f"Replace only the failing tactic with `{alternative}`",
                    analysis,
                    depth,
                    "repair_memory" if alternative in self._memory_tactics(analysis) else "deterministic",
                    alternative,
                )
            )
            if len(actions) >= self.repair_beam_size:
                break

        # If Lean reports goals at the end of a local have-block, insertion is
        # often more faithful than replacing the previous successful tactic.
        if analysis.error_type in {"unsolved_goals", "metavariable_unsolved"}:
            for alternative in alternatives:
                repaired = _insert_closing_tactic(
                    failing_proof,
                    analysis.affected_subgoal_ids[0] if analysis.affected_subgoal_ids else None,
                    alternative,
                )
                if not repaired or repaired == failing_proof or not _proof_is_safe(repaired):
                    continue
                if any(action.repaired_proof == repaired for action in actions):
                    continue
                actions.append(
                    self._new_action(
                        "bounded_goal_closure",
                        failing_proof,
                        repaired,
                        0.55,
                        f"Insert one local goal-closing tactic `{alternative}`",
                        analysis,
                        depth,
                        "deterministic",
                        alternative,
                    )
                )
                if len(actions) >= self.repair_beam_size:
                    break
        return actions[: self.repair_beam_size]

    def _generate_import_repairs(
        self, failing_proof: str, analysis: ErrorAnalysis, depth: int
    ) -> List[RepairAction]:
        imports = {line.strip() for line in failing_proof.splitlines() if line.strip().startswith("import ")}
        if "import Mathlib" in imports:
            return []
        repaired = f"import Mathlib\n{failing_proof.lstrip()}"
        if not _proof_is_safe(repaired):
            return []
        return [
            self._new_action(
                "import_completion",
                failing_proof,
                repaired,
                0.45,
                "Add the broad Mathlib import as a bounded diagnostic repair",
                analysis,
                depth,
                "deterministic",
                "import Mathlib",
            )
        ]

    def _repair_tactics(
        self,
        analysis: ErrorAnalysis,
        subgoal_candidates: Mapping[int, Sequence[Any]],
    ) -> List[str]:
        deterministic = {
            "type_mismatch": ("assumption", "simpa", "exact?", "aesop"),
            "tactic_failure": ("assumption", "rfl", "simp", "aesop"),
            "failed_rewrite": ("simp", "simpa", "simp_all", "aesop"),
            "missing_instance": ("synth_instance", "exact inferInstance", "simp", "aesop"),
            "metavariable_unsolved": ("assumption", "simp_all", "aesop"),
            "unsolved_goals": ("assumption", "simp_all", "aesop", "all_goals simp_all"),
            "unchanged_state": ("assumption", "simp", "aesop"),
            "repeated_tactic": ("assumption", "rfl", "simp_all", "aesop"),
        }
        tactics: List[str] = [*self._memory_tactics(analysis)]
        selected_ids = set(analysis.affected_subgoal_ids) or {int(key) for key in subgoal_candidates}
        for subgoal_id in selected_ids:
            for candidate in subgoal_candidates.get(subgoal_id, ()):
                tactics.extend(_candidate_tactics(candidate))
        tactics.extend(deterministic.get(analysis.error_type, ()))

        output: List[str] = []
        failed = analysis.failed_tactic.strip()
        failed_head = failed.split(maxsplit=1)[0] if failed else ""
        for tactic in tactics:
            cleaned = _clean_tactic(tactic)
            if not cleaned or cleaned in output or FORBIDDEN_PROOF_TOKENS.search(cleaned):
                continue
            if cleaned in {"exact", "apply", "rw", "refine", "skip"}:
                continue
            if cleaned == failed:
                continue
            if analysis.error_type == "repeated_tactic" and failed_head and cleaned.split(maxsplit=1)[0] == failed_head:
                continue
            output.append(cleaned)
        return output[: max(self.repair_beam_size * 2, 8)]

    def _normalize_llm_repairs(
        self,
        original: str,
        analysis: ErrorAnalysis,
        raw: Sequence[str] | str | Any,
    ) -> List[Tuple[str, str]]:
        if raw is None:
            return []
        proposals = [raw] if isinstance(raw, str) else list(raw)
        output: List[Tuple[str, str]] = []
        for proposal in proposals[: self.max_llm_proposals]:
            cleaned = _strip_code_fence(str(proposal)).strip()
            if not cleaned or FORBIDDEN_PROOF_TOKENS.search(cleaned):
                continue
            is_full_source = bool(re.search(r"(?m)^\s*(?:theorem|lemma|example|import)\b", cleaned))
            if is_full_source:
                if not _same_root_declaration(original, cleaned):
                    continue
                if not _bounded_diff(original, cleaned, self.max_llm_changed_lines):
                    continue
                repaired = cleaned
                replacement = "targeted source patch"
            else:
                tactic = next((_clean_tactic(line) for line in cleaned.splitlines() if _clean_tactic(line)), "")
                indices = _target_tactic_indices(original, analysis.line)
                if not tactic or not indices:
                    continue
                repaired = _replace_line(original, indices[0], tactic)
                replacement = tactic
            if repaired != original and _proof_is_safe(repaired):
                output.append((repaired, replacement))
        return output[: self.max_llm_proposals]

    def _new_action(
        self,
        repair_type: str,
        original: str,
        repaired: str,
        confidence: float,
        explanation: str,
        analysis: ErrorAnalysis,
        depth: int,
        source: str,
        replacement: str,
    ) -> RepairAction:
        self.repair_counter += 1
        return RepairAction(
            repair_id=self.repair_counter,
            repair_type=repair_type,
            original_proof=original,
            repaired_proof=repaired,
            confidence=confidence,
            explanation=explanation,
            error_location=analysis.location,
            depth=depth,
            source=source,
            replacement=replacement,
            memory_key=self._memory_key(analysis),
            parent_hash=stable_proof_hash(original),
        )

    def _memory_key(self, analysis: ErrorAnalysis) -> Tuple[str, str, str]:
        failed_head = analysis.failed_tactic.split(maxsplit=1)[0] if analysis.failed_tactic else ""
        return (analysis.error_type, failed_head, analysis.unknown_identifier)

    def _memory_tactics(self, analysis: ErrorAnalysis) -> List[str]:
        entries = self.repair_memory.get(self._memory_key(analysis), {})
        ranked = sorted(entries.values(), key=lambda item: (-item.score, -item.successes, item.tactic))
        return [item.tactic for item in ranked if item.successes > 0 and item.score >= 0.5]

    def _record_memory(
        self,
        action: Optional[RepairAction],
        analysis: Optional[ErrorAnalysis],
        success: bool,
        distance_gain: float,
    ) -> None:
        if (
            action is None
            or not action.replacement
            or action.repair_type not in {"tactic_replacement", "bounded_goal_closure"}
        ):
            return
        key = action.memory_key or (
            self._memory_key(analysis) if analysis is not None else (action.repair_type, "", "")
        )
        entries = self.repair_memory.setdefault(key, {})
        entry = entries.setdefault(action.replacement, RepairMemoryEntry(action.replacement))
        if success:
            previous = entry.successes
            entry.successes += 1
            entry.mean_distance_gain = (
                entry.mean_distance_gain * previous + max(0.0, distance_gain)
            ) / entry.successes
        else:
            entry.failures += 1

    @staticmethod
    def _baseline_for_action(action: Optional[RepairAction], beam: Sequence[_RepairNode]) -> float:
        if action is None:
            return math.inf
        for node in beam:
            if stable_proof_hash(node.proof_code) == action.parent_hash:
                return node.baseline_distance
        return math.inf

    def _select_repair_beam(self, nodes: Sequence[_RepairNode]) -> List[_RepairNode]:
        unique: Dict[Tuple[str, str], _RepairNode] = {}
        for node in nodes:
            key = (stable_proof_hash(node.proof_code), node.analysis.fingerprint)
            previous = unique.get(key)
            if previous is None or node.analysis.verifier_distance < previous.analysis.verifier_distance:
                unique[key] = node
        ranked = sorted(
            unique.values(),
            key=lambda node: (
                node.analysis.verifier_distance,
                node.analysis.repeated_count,
                stable_proof_hash(node.proof_code),
            ),
        )
        selected: List[_RepairNode] = []
        seen_heads: Set[str] = set()
        for node in ranked:
            head = (
                node.action.replacement.split(maxsplit=1)[0]
                if node.action and node.action.replacement
                else ""
            )
            if head and head in seen_heads and len(ranked) > self.repair_beam_size:
                continue
            selected.append(node)
            seen_heads.add(head)
            if len(selected) >= self.repair_beam_size:
                break
        return selected

    def _clone_repaired_chain(
        self,
        chain: Any,
        proof_code: str,
        action: Optional[RepairAction],
        original_chains: Sequence[Any],
        verification_calls: int,
    ) -> Any:
        repaired = copy.copy(chain)
        highest_id = max((int(getattr(item, "chain_id", 0)) for item in original_chains), default=0)
        repaired.chain_id = highest_id + (action.repair_id if action else self.repair_counter) + 1
        repaired.complete_proof = proof_code
        repaired.proof_length = len([line for line in proof_code.splitlines() if line.strip()])
        repaired.prefix_verified = True
        repaired.full_verified = True
        repaired.unresolved_goals = 0
        repaired.lean_state_hash = stable_proof_hash(proof_code)[:24]
        repaired.verification_calls = int(getattr(chain, "verification_calls", 0)) + verification_calls
        repaired.repair_distance = float(getattr(chain, "repair_distance", 0.0)) + float(
            action.depth if action else 1
        )
        signature = tuple(getattr(chain, "tactic_signature", ()) or ())
        repaired.tactic_signature = (*signature, f"sera:{action.replacement if action else 'repair'}")
        repaired.structured_failures = list(getattr(chain, "structured_failures", ()) or ())
        return repaired

    def _repareto_outcomes(
        self,
        outcomes: Sequence[_VerificationOutcome],
        subgoal_candidates: Mapping[int, Sequence[Any]],
        pareto_filter: Optional[Any],
    ) -> Tuple[List[_VerificationOutcome], Optional[Any]]:
        if not outcomes:
            return [], None
        by_id = {int(getattr(outcome.chain, "chain_id", index)): outcome for index, outcome in enumerate(outcomes)}
        if pareto_filter is None:
            return list(outcomes), None
        try:
            result = pareto_filter.filter_proofs(
                [outcome.chain for outcome in outcomes], dict(subgoal_candidates)
            )
            ranked = [
                by_id[chain_id]
                for chain_id, _metrics in result.pareto_optimal_proofs
                if chain_id in by_id
            ]
            for outcome in outcomes:
                if outcome not in ranked:
                    ranked.append(outcome)
            return ranked, result
        except Exception as exc:
            self.logger.warning("SERA-VGP re-Pareto filtering failed: %s", exc)
            return list(outcomes), None

    def _success_result(
        self,
        confirmed: _VerificationOutcome,
        analyses: List[ErrorAnalysis],
        repair_actions: List[RepairAction],
        attempts: List[VerificationAttempt],
        verification_calls: int,
        started: float,
        pareto_result: Optional[Any],
        failure_evidence: List[str],
    ) -> ErrorRepairResult:
        repaired = confirmed.action is not None
        return ErrorRepairResult(
            errors_analyzed=analyses,
            repair_actions=repair_actions,
            repaired_proofs=[confirmed.proof_code] if repaired else [],
            require_replanning=False,
            replanning_suggestions=[],
            repair_time=time.time() - started,
            success=True,
            verified_proof=confirmed.proof_code,
            verified_chain=confirmed.chain,
            verified_chain_id=int(getattr(confirmed.chain, "chain_id", 0)),
            verified_result=confirmed.result,
            verification_calls=verification_calls,
            verification_attempts=attempts,
            retry_directive=None,
            stop_reason=StopReason.VERIFIED,
            pareto_result=pareto_result,
            failure_evidence=_deduplicate_text(failure_evidence)[-32:],
        )

    @staticmethod
    def _route_for_category(category: str) -> RepairRoute:
        if category in {"forbidden_construct", "semantic_drift", "formalization_error"}:
            return RepairRoute.FORMALIZATION_RECHECK
        if category == "infrastructure_error":
            return RepairRoute.STOP
        if category in {"unknown_identifier", "import_error", "missing_instance", "premise_gap"}:
            return RepairRoute.PGTM_REFRESH
        if category == "unsolved_goals":
            return RepairRoute.PLANNER_REPLAN
        if category == "type_mismatch":
            return RepairRoute.FORMALIZATION_RECHECK
        if category in {
            "tactic_failure",
            "failed_rewrite",
            "metavariable_unsolved",
            "unchanged_state",
            "repeated_tactic",
            "timeout",
            "unknown_error",
        }:
            return RepairRoute.DPPS_RESUME
        if category == "syntax_error":
            return RepairRoute.FORMALIZATION_RECHECK
        return RepairRoute.DPPS_RESUME

    def _build_retry_directive(
        self,
        analyses: Sequence[ErrorAnalysis],
        subgoal_specs: Optional[Mapping[int, Mapping[str, Any]] | Sequence[Mapping[str, Any]]],
        stop_reason: StopReason,
        fallback_ids: Iterable[int] = (),
    ) -> RetryDirective:
        route_priority = {
            RepairRoute.STOP: 6,
            RepairRoute.FORMALIZATION_RECHECK: 5,
            RepairRoute.PLANNER_REPLAN: 4,
            RepairRoute.PGTM_REFRESH: 3,
            RepairRoute.DPPS_RESUME: 2,
            RepairRoute.LOCAL_REPAIR: 1,
        }
        routes = [analysis.route for analysis in analyses]
        route = max(routes, key=lambda item: route_priority[item]) if routes else RepairRoute.DPPS_RESUME
        if stop_reason == StopReason.INFRASTRUCTURE_FAILURE:
            route = RepairRoute.STOP
        affected = {
            subgoal_id
            for analysis in analyses
            for subgoal_id in analysis.affected_subgoal_ids
        }
        if not affected:
            affected = {int(item) for item in fallback_ids}
        invalidated = dependency_descendants(subgoal_specs, affected)
        blacklist = tuple(
            dict.fromkeys(
                analysis.failed_tactic
                for analysis in analyses
                if analysis.error_type in {"repeated_tactic", "unchanged_state"}
                and analysis.failed_tactic
            )
        )
        feedback = tuple(
            _deduplicate_text(
                f"[SERA:{analysis.error_type}] {analysis.error_message[:700]}"
                for analysis in analyses[-8:]
            )
        )
        reason = (
            f"{stop_reason.value}: route {route.value} for subgoals "
            f"{list(invalidated or tuple(sorted(affected)))}"
        )
        return RetryDirective(
            route=route,
            affected_subgoal_ids=tuple(sorted(affected)),
            invalidate_subgoal_ids=invalidated or tuple(sorted(affected)),
            blacklist_tactics=blacklist,
            feedback=feedback,
            reason=reason,
            refresh_retrieval=route == RepairRoute.PGTM_REFRESH,
            resume_dpps=route in {RepairRoute.PGTM_REFRESH, RepairRoute.DPPS_RESUME},
            replan=route == RepairRoute.PLANNER_REPLAN,
            reformalize=route == RepairRoute.FORMALIZATION_RECHECK,
        )

    @staticmethod
    def _directive_suggestions(directive: RetryDirective) -> List[str]:
        suggestions = {
            RepairRoute.PGTM_REFRESH: "Refresh Mathlib declarations/imports for only the affected subgraph, then resume DPPS",
            RepairRoute.DPPS_RESUME: "Resume DPPS from affected subgoals with failed tactics blacklisted",
            RepairRoute.PLANNER_REPLAN: "Split or replan the affected unsolved subgoal and invalidate its descendants",
            RepairRoute.FORMALIZATION_RECHECK: "Recheck NL/Lean semantic alignment before rebuilding the proof plan",
            RepairRoute.STOP: "Stop automatic retries and inspect verifier infrastructure",
            RepairRoute.LOCAL_REPAIR: "Retry the bounded local repair beam",
        }
        return [suggestions[directive.route], directive.reason]

    @staticmethod
    def _suggest_fix(error_type: str, error_message: str = "") -> str:
        fixes = {
            "unknown_identifier": "Refresh PGTM retrieval and imports; use only declarations available in the active Mathlib environment",
            "import_error": "Validate and refresh the Mathlib module selected by PGTM",
            "type_mismatch": "Recheck the formal subgoal and try a type-compatible local tactic before re-formalizing",
            "missing_instance": "Retrieve the required instance/import, then try synth_instance or an explicit instance",
            "failed_rewrite": "Use a type-compatible rewrite lemma or a bounded simp/simpa repair",
            "tactic_failure": "Replace only the failed tactic and verify the transition immediately",
            "metavariable_unsolved": "Instantiate the metavariable locally or resume DPPS from the current goal",
            "unsolved_goals": "Split/replan the remaining goal if bounded local closure fails",
            "repeated_tactic": "Blacklist the repeated tactic and resume a diverse DPPS beam",
            "forbidden_construct": "Reject the proof; never repair with sorry, admit, axioms, unsafe, or native_decide",
            "semantic_drift": "Regenerate the Lean statement from the natural-language specification",
            "infrastructure_error": "Stop search and repair the Lean execution environment",
        }
        return fixes.get(error_type, "Resume verifier-guided search with the structured failure evidence")

    def _suggest_replanning(
        self, error_analysis: ErrorAnalysis, subgoal_candidates: Dict[int, List[Any]]
    ) -> List[str]:
        directive = self._build_retry_directive(
            [error_analysis], None, StopReason.NO_PROGRESS, subgoal_candidates.keys()
        )
        return self._directive_suggestions(directive)


class ErrorRepairModule(RobustSERAVGPController):
    """Backward-compatible name for the robust SERA-VGP controller."""


def _result_is_valid(result: Any) -> bool:
    return bool(getattr(result, "is_valid", getattr(result, "success", False)))


def _verification_output(result: Any) -> str:
    output = str(getattr(result, "lean_output", "") or "")
    details = getattr(result, "error_details", None)
    messages: List[str] = []
    if isinstance(details, Mapping):
        categories = details.get("categories", {})
        if isinstance(categories, Mapping):
            for values in categories.values():
                if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
                    for value in values:
                        if isinstance(value, Mapping):
                            messages.append(str(value.get("message", "")))
                        else:
                            messages.append(str(value))
        if details.get("message"):
            messages.append(str(details["message"]))
    combined = "\n".join(item for item in (output, *messages) if item.strip())
    return combined or "error: unknown Lean verification failure"


def _proof_is_safe(proof_code: str) -> bool:
    return bool(str(proof_code).strip()) and FORBIDDEN_PROOF_TOKENS.search(str(proof_code)) is None


def _candidate_tactics(candidate: Any) -> List[str]:
    raw = getattr(candidate, "tactics", None)
    if raw is None:
        raw = str(getattr(candidate, "proof_script", "")).splitlines()
    output: List[str] = []
    for tactic in raw or ():
        for line in str(tactic).splitlines():
            cleaned = _clean_tactic(line)
            if cleaned:
                output.append(cleaned)
    return output


def _candidate_quality(candidate: Any) -> float:
    vector = tuple(getattr(candidate, "score_vector", ()) or ())
    finite = [float(value) for value in vector if math.isfinite(float(value))]
    if finite:
        return sum(max(0.0, min(1.0, value)) for value in finite) / len(finite)
    return max(0.0, min(1.0, float(getattr(candidate, "confidence_score", 0.0) or 0.0)))


def _clean_tactic(tactic: str) -> str:
    cleaned = str(tactic).strip().strip("`").strip()
    cleaned = re.sub(r"^(?:\d+[.)]|[-*])\s*", "", cleaned)
    if not cleaned or cleaned in {"by", "begin", "end"}:
        return ""
    if re.match(r"^(?:theorem|lemma|example|import|namespace|section|variable)\b", cleaned):
        return ""
    return cleaned


def _is_tactic_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith(("--", "/-", "import ", "namespace ", "section ", "end")):
        return False
    if re.match(r"^(?:theorem|lemma|example|def|structure|class|inductive|variable|have)\b", stripped):
        return False
    if ":= by" in stripped:
        return False
    return len(line) - len(line.lstrip()) >= 2


def _target_tactic_indices(proof_code: str, line: Optional[int]) -> List[int]:
    lines = proof_code.replace("\r", "").split("\n")
    candidates: List[int] = []
    if line is not None:
        index = line - 1
        for candidate in (index, index - 1, index + 1):
            if 0 <= candidate < len(lines) and _is_tactic_line(lines[candidate]):
                candidates.append(candidate)
    if not candidates:
        for index in range(len(lines) - 1, -1, -1):
            if _is_tactic_line(lines[index]):
                candidates.append(index)
                break
    return list(dict.fromkeys(candidates))


def _replace_line(proof_code: str, index: int, tactic: str) -> str:
    lines = proof_code.replace("\r", "").split("\n")
    if not (0 <= index < len(lines)):
        return ""
    indentation = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
    lines[index] = f"{indentation}{tactic}"
    return "\n".join(lines)


def _insert_closing_tactic(
    proof_code: str, subgoal_id: Optional[int], tactic: str
) -> str:
    lines = proof_code.replace("\r", "").split("\n")
    if subgoal_id is not None:
        marker = re.compile(rf"^\s*have\s+qedai_sg_{int(subgoal_id)}\b")
        start = next((index for index, line in enumerate(lines) if marker.search(line)), None)
        if start is not None:
            base_indent = len(lines[start]) - len(lines[start].lstrip())
            insert_at = len(lines)
            for index in range(start + 1, len(lines)):
                stripped = lines[index].strip()
                indent = len(lines[index]) - len(lines[index].lstrip())
                if stripped and indent <= base_indent:
                    insert_at = index
                    break
            lines.insert(insert_at, " " * (base_indent + 2) + tactic)
            return "\n".join(lines)

    insert_at = len(lines)
    while insert_at > 0 and (not lines[insert_at - 1].strip() or lines[insert_at - 1].strip().startswith("end")):
        insert_at -= 1
    lines.insert(insert_at, f"  {tactic}")
    return "\n".join(lines)


def _infer_affected_subgoals(
    message: str,
    proof_code: str,
    line: Optional[int],
    chain: Optional[Any],
) -> Tuple[int, ...]:
    explicit = {int(item) for item in re.findall(r"qedai_sg_(\d+)", message)}
    proof_lines = proof_code.replace("\r", "").split("\n")
    if line is not None and 1 <= line <= len(proof_lines):
        for index in range(line - 1, -1, -1):
            match = re.search(r"\bhave\s+qedai_sg_(\d+)\b", proof_lines[index])
            if match:
                explicit.add(int(match.group(1)))
                break
    available = {
        int(item)
        for item in getattr(chain, "subgoal_proof_indices", {}).keys()
    } if chain is not None else set()
    if explicit and available:
        explicit &= available
    return tuple(sorted(explicit or available))


def _extract_goal_count(message: str) -> int:
    matches = [int(item) for item in re.findall(r"\b(\d+)\s+unsolved goals?\b", message, re.IGNORECASE)]
    if matches:
        return max(matches)
    case_count = len(re.findall(r"(?m)^\s*case\s+", message))
    if case_count:
        return case_count
    return 1 if "unsolved goal" in message.lower() else 0


def _verifier_distance(category: str, unresolved_goals: int, message: str) -> float:
    weights = {
        "unsolved_goals": 1.0,
        "metavariable_unsolved": 1.5,
        "failed_rewrite": 2.0,
        "tactic_failure": 2.2,
        "unchanged_state": 2.5,
        "missing_instance": 2.8,
        "unknown_identifier": 3.0,
        "type_mismatch": 3.2,
        "syntax_error": 4.0,
        "import_error": 4.0,
        "timeout": 5.0,
        "formalization_error": 6.0,
        "semantic_drift": 7.0,
        "forbidden_construct": 8.0,
        "infrastructure_error": 10.0,
        "unknown_error": 4.5,
        "repeated_tactic": 4.0,
    }
    diagnostic_count = max(1, len(re.findall(r"(?im)^.*\berror:", message)))
    return weights.get(category, 4.5) + float(unresolved_goals) + 0.1 * (diagnostic_count - 1)


def _normalize_diagnostic(message: str) -> str:
    text = LEAN_LOCATION.sub("<lean-location>", str(message).lower())
    text = re.sub(r"\b\d+(?:\.\d+)?\b", "#", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:1200]


def _capture_after_label(message: str, label: str) -> str:
    match = re.search(rf"{re.escape(label)}\s*[:\n]\s*([^\n]+)", message, re.IGNORECASE)
    return match.group(1).strip()[:500] if match else ""


def _strip_code_fence(text: str) -> str:
    return re.sub(r"^\s*```(?:lean4?|Lean4?)?\s*|\s*```\s*$", "", text, flags=re.IGNORECASE | re.DOTALL)


def _same_root_declaration(original: str, repaired: str) -> bool:
    def declaration(code: str) -> str:
        without_imports = "\n".join(
            line for line in code.splitlines() if not line.strip().startswith("import ")
        )
        prefix = re.split(r"\s*:=\s*by\b", without_imports, maxsplit=1)[0]
        return re.sub(r"\s+", " ", prefix).strip()

    return declaration(original) == declaration(repaired)


def _bounded_diff(original: str, repaired: str, max_changed_lines: int) -> bool:
    left = original.replace("\r", "").split("\n")
    right = repaired.replace("\r", "").split("\n")
    if abs(len(left) - len(right)) > 2:
        return False
    changed = 0
    for tag, left_start, left_end, right_start, right_end in difflib.SequenceMatcher(
        None, left, right
    ).get_opcodes():
        if tag != "equal":
            changed += max(left_end - left_start, right_end - right_start)
    return changed <= max_changed_lines


def _deduplicate_text(items: Iterable[str]) -> List[str]:
    output: List[str] = []
    seen: Set[str] = set()
    for item in items:
        cleaned = str(item).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            output.append(cleaned)
    return output


__all__ = [
    "ErrorAnalysis",
    "ErrorRepairModule",
    "ErrorRepairResult",
    "RepairAction",
    "RepairMemoryEntry",
    "RepairRoute",
    "RetryDirective",
    "RobustSERAVGPController",
    "StopReason",
    "VerificationAttempt",
    "dependency_descendants",
    "merge_subgoal_candidate_cache",
    "stable_proof_hash",
]
