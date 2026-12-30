"""Robust Distributed Parallel Proof Search (DPPS).

This module implements the verifier-in-the-loop search described in the QEDAI
white paper.  An LLM proposes actions, but Lean is the transition function:
only actions accepted by a fresh Lean process enter the search graph or beam.

The neural graph-controller boundary is represented by ``ProofGraphEncoder``.
The default is a deterministic graph-aware scorer; trained QEDAI-HEAT or other
compatible encoders can replace it without changing DPPS or the orchestrator
contract.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import math
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from ..formalizer.llm_formalizer import LLMFormalizer

try:
    from .pareto_utils import (
        bounded_vector,
        pareto_front_indices,
        select_diverse_frontier_indices,
    )
except ImportError:  # pragma: no cover - standalone focused-test loading
    import importlib.util

    _pareto_utility_path = Path(__file__).with_name("pareto_utils.py")
    _pareto_utility_spec = importlib.util.spec_from_file_location(
        "qedai_dpps_pareto_utils", _pareto_utility_path
    )
    if _pareto_utility_spec is None or _pareto_utility_spec.loader is None:
        raise
    _pareto_utility_module = importlib.util.module_from_spec(_pareto_utility_spec)
    _pareto_utility_spec.loader.exec_module(_pareto_utility_module)
    bounded_vector = _pareto_utility_module.bounded_vector
    pareto_front_indices = _pareto_utility_module.pareto_front_indices
    select_diverse_frontier_indices = _pareto_utility_module.select_diverse_frontier_indices


try:
    from .lean_text import normalize_diagnostics
except ImportError:  # pragma: no cover - standalone focused-test loading
    import importlib.util

    _lean_text_spec = importlib.util.spec_from_file_location(
        "qedai_dpps_lean_text", Path(__file__).with_name("lean_text.py")
    )
    if _lean_text_spec is None or _lean_text_spec.loader is None:
        raise
    _lean_text_module = importlib.util.module_from_spec(_lean_text_spec)
    _lean_text_spec.loader.exec_module(_lean_text_module)
    normalize_diagnostics = _lean_text_module.normalize_diagnostics

FORBIDDEN_PROOF_TOKENS = re.compile(
    r"\b(sorry|admit|axiom|unsafe|native_decide)\b", re.IGNORECASE
)
ERROR_CATEGORIES = (
    "unknown_identifier",
    "type_mismatch",
    "failed_rewrite",
    "missing_instance",
    "metavariable_unsolved",
    "syntax_error",
    "unsolved_goals",
    "timeout",
    "unchanged_state",
    "import_error",
    "formalization_error",
    "infrastructure_error",
    "premise_gap",
)

DPPS_OBJECTIVES = (
    "verifier_progress",
    "semantic_match",
    "formal_match",
    "lemma_relevance",
    "tactic_reliability",
    "proof_simplicity",
    "repairability",
)


def _clip(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _stable_hash(text: str) -> str:
    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]


@dataclass(frozen=True)
class StructuredLeanError:
    category: str
    message: str
    action: str = ""
    raw_output: str = ""
    recoverable: bool = True


@dataclass
class LeanExecutionResult:
    accepted: bool
    closed: bool
    goals: Tuple[str, ...]
    state_hash: str
    errors: List[StructuredLeanError]
    output: str
    elapsed: float
    timed_out: bool = False


@dataclass(frozen=True)
class ProofGraphNode:
    id: str
    kind: str
    label: str
    provenance: str
    confidence: float = 1.0


@dataclass(frozen=True)
class ProofGraphEdge:
    source: str
    target: str
    kind: str
    confidence: float = 1.0
    # Continuous evidence consumed by edge-aware encoders. The standard order
    # is verifier progress, execution cost, and recency/success evidence.
    attributes: Tuple[float, ...] = ()


@dataclass
class ProofHypergraph:
    nodes: Dict[str, ProofGraphNode] = field(default_factory=dict)
    edges: List[ProofGraphEdge] = field(default_factory=list)

    def add_node(self, node: ProofGraphNode) -> None:
        existing = self.nodes.get(node.id)
        if existing is None or node.confidence >= existing.confidence:
            self.nodes[node.id] = node

    def add_edge(self, edge: ProofGraphEdge) -> None:
        if edge.source not in self.nodes or edge.target not in self.nodes:
            raise KeyError("Proof graph edges must reference existing nodes")
        if edge not in self.edges:
            self.edges.append(edge)


@dataclass
class SubgoalPackage:
    subgoal_id: int
    natural_language_statement: str
    formal_statement: str
    hypotheses: List[str]
    dependencies: List[int]
    imports: List[str]
    lemmas: List[Dict[str, Any]]
    tactics: List[str]
    compute_budget: float
    priority_score: float
    gap_flag: bool
    pgtm_fingerprint: str = ""
    pgtm_arm_keys: List[str] = field(default_factory=list)
    source_lineage: Tuple[str, ...] = ("proof_planner", "pgtm")
    # The context convergence will stitch this subgoal into: the root
    # theorem's binders and ``qedai_sg_j : <proposition>`` for each subgoal it
    # depends on.  Searching under the same context keeps the tactics valid
    # when they are replayed inside the root proof.
    context_binders: str = ""
    dependency_hypotheses: List[str] = field(default_factory=list)
    # Everything the problem file declares between its imports and the root
    # theorem (definitions, structures, `variable`s, `open`s).  Research-level
    # statements (ProofBench) are built from such definitions, so a subgoal
    # that mentions them can only be checked with the preamble in front of it.
    prelude: str = ""

    @staticmethod
    def _candidate_mapping(candidate: Any) -> Dict[str, Any]:
        """Normalize a PGTM candidate without weakening its retrieval metadata."""

        if isinstance(candidate, Mapping):
            return dict(candidate)
        return {
            "id": str(getattr(candidate, "id", "")),
            "statement": str(getattr(candidate, "statement", "")),
            "type": str(getattr(candidate, "type", "")),
            "relevance_score": float(getattr(candidate, "relevance_score", 0.0)),
            "rank": int(getattr(candidate, "rank", 0)),
            "retrieval_method": str(getattr(candidate, "retrieval_method", "")),
            "source": getattr(candidate, "source", None),
            "confidence": float(getattr(candidate, "confidence", 1.0)),
            "family": str(getattr(candidate, "family", "_")),
        }

    @classmethod
    def from_planner_and_pgtm(
        cls,
        planner_subgoal: Mapping[str, Any],
        pgtm_candidates: Any,
        fallback_imports: Sequence[str] = (),
    ) -> "SubgoalPackage":
        """Build the white-paper DPPS package from its two explicit inputs.

        Proof Planner is authoritative for the paired NL/Lean subgoal,
        hypotheses, and dependencies. PGTM is authoritative for retrieval,
        tactics, scheduling, and gap evidence. Keeping those responsibilities
        separate prevents a stale PGTM cache from silently replacing a
        replanned subgoal.
        """

        planner_id = int(
            planner_subgoal.get(
                "subgoal_id",
                planner_subgoal.get("id", getattr(pgtm_candidates, "subgoal_id", 0)),
            )
        )
        pgtm_id = int(getattr(pgtm_candidates, "subgoal_id", planner_id))
        if planner_id != pgtm_id:
            raise ValueError(
                f"Proof Planner/PGTM subgoal mismatch: planner={planner_id}, pgtm={pgtm_id}"
            )

        lemma_candidates = [
            cls._candidate_mapping(item)
            for item in getattr(pgtm_candidates, "lemmas", ())
        ]
        tactic_candidates = [
            str(
                item.get("statement", "")
                if isinstance(item, Mapping)
                else getattr(item, "statement", item)
            )
            for item in getattr(pgtm_candidates, "tactics", ())
        ]
        pgtm_imports = getattr(pgtm_candidates, "imports", ())

        return cls(
            subgoal_id=planner_id,
            natural_language_statement=str(
                planner_subgoal.get("natural_language_statement")
                or planner_subgoal.get("natural_language")
                or planner_subgoal.get("statement")
                or ""
            ),
            formal_statement=str(
                planner_subgoal.get("formal_statement")
                or planner_subgoal.get("statement")
                or ""
            ),
            hypotheses=[str(item) for item in planner_subgoal.get("hypotheses", ())],
            dependencies=[int(item) for item in planner_subgoal.get("dependencies", ())],
            context_binders=str(planner_subgoal.get("context_binders", "") or ""),
            dependency_hypotheses=[str(item) for item in planner_subgoal.get("dependency_hypotheses", ())],
            prelude=str(planner_subgoal.get("prelude", "") or ""),
            imports=_normalize_imports(pgtm_imports or fallback_imports),
            lemmas=lemma_candidates,
            tactics=[item for item in tactic_candidates if item],
            compute_budget=max(
                0.0, float(getattr(pgtm_candidates, "compute_budget", 60.0))
            ),
            priority_score=float(getattr(pgtm_candidates, "priority_score", 0.0)),
            gap_flag=bool(getattr(pgtm_candidates, "gap_flag", False)),
            pgtm_fingerprint=str(getattr(pgtm_candidates, "fingerprint", "")),
            pgtm_arm_keys=[
                str(item) for item in getattr(pgtm_candidates, "selected_arm_keys", ())
            ],
            source_lineage=("proof_planner", "pgtm"),
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], position: int) -> "SubgoalPackage":
        return cls(
            subgoal_id=int(raw.get("subgoal_id", raw.get("id", position))),
            natural_language_statement=str(
                raw.get("natural_language_statement")
                or raw.get("natural_language")
                or raw.get("statement")
                or ""
            ),
            formal_statement=str(raw.get("formal_statement") or raw.get("statement") or ""),
            hypotheses=[str(item) for item in raw.get("hypotheses", [])],
            dependencies=[int(item) for item in raw.get("dependencies", [])],
            context_binders=str(raw.get("context_binders", "") or ""),
            dependency_hypotheses=[str(item) for item in raw.get("dependency_hypotheses", [])],
            prelude=str(raw.get("prelude", "") or ""),
            imports=_normalize_imports(raw.get("imports", raw.get("required_imports", []))),
            lemmas=[dict(item) for item in raw.get("lemmas", [])],
            tactics=[str(item) for item in raw.get("tactics", [])],
            compute_budget=max(0.0, float(raw.get("compute_budget", 60.0))),
            priority_score=float(raw.get("priority_score", raw.get("priority", 0.0))),
            gap_flag=bool(raw.get("gap_flag", False)),
            pgtm_fingerprint=str(raw.get("pgtm_fingerprint", "")),
            pgtm_arm_keys=[str(item) for item in raw.get("pgtm_arm_keys", [])],
            source_lineage=tuple(
                str(item)
                for item in raw.get("source_lineage", ("legacy_flat_mapping",))
            ),
        )


@dataclass
class SearchState:
    state_hash: str
    goals: Tuple[str, ...]
    actions: Tuple[str, ...]
    score_vector: Tuple[float, ...]
    scalar_score: float
    verifier_distance: float
    total_cost: float
    depth: int
    last_error: Optional[StructuredLeanError] = None
    used_lemma_ids: Tuple[str, ...] = ()


@dataclass
class CandidateProof:
    """A Lean-verified or best-partial candidate for one subgoal."""

    subgoal_id: int
    proof_id: int
    proof_script: str
    tactics: List[str]
    rank: int
    confidence_score: float
    generation_time: float
    generation_strategy: str = "verifier_guided_pareto_beam"
    used_lemma_indices: List[int] = field(default_factory=list)
    llm_model: str = ""
    verified: bool = False
    lean_state_hash: str = ""
    score_vector: Tuple[float, ...] = ()
    verifier_trace: List[str] = field(default_factory=list)
    formal_statement: str = ""
    natural_language_statement: str = ""
    dependencies: List[int] = field(default_factory=list)
    hypotheses: List[str] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    verification_cost: float = 0.0
    unresolved_goals: int = 0
    repair_distance: float = 0.0
    repeated_error_penalty: float = 0.0
    semantic_faithfulness: float = 0.0
    lemma_relevance: float = 0.0
    tactic_reliability: float = 0.0
    proof_simplicity: float = 0.0
    repairability: float = 0.0


@dataclass
class SubgoalSearchResult:
    subgoal_id: int
    verified: List[CandidateProof]
    partial: List[CandidateProof]
    failures: List[StructuredLeanError]
    graph_nodes: int
    graph_edges: int
    verification_calls: int
    budget_exhausted: bool
    formalization_error: Optional[StructuredLeanError] = None
    action_outcomes: Dict[str, int] = field(default_factory=dict)
    # (Lean message, theorem line) when the subgoal failed its first check.
    preflight_rejection: Optional[Tuple[str, str]] = None


@dataclass
class DPPSResult:
    subgoal_proofs: Dict[int, List[CandidateProof]]
    total_proofs_generated: int
    search_time: float
    avg_confidence: float = 0.0
    total_subgoals_processed: int = 0
    subgoals_with_successful_generation: int = 0
    partial_candidates: Dict[int, List[CandidateProof]] = field(default_factory=dict)
    structured_failures: Dict[int, List[StructuredLeanError]] = field(default_factory=dict)
    graph_statistics: Dict[int, Dict[str, int]] = field(default_factory=dict)
    total_verification_calls: int = 0
    budget_exhausted_subgoals: List[int] = field(default_factory=list)
    formalization_errors: Dict[int, StructuredLeanError] = field(default_factory=dict)
    success: bool = True
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    action_outcomes: Dict[str, int] = field(default_factory=dict)
    preflight_rejections: Dict[int, Tuple[str, str]] = field(default_factory=dict)


class LeanExecutor(Protocol):
    async def preflight(self, package: SubgoalPackage) -> LeanExecutionResult: ...

    async def execute(self, package: SubgoalPackage, actions: Sequence[str]) -> LeanExecutionResult: ...


class ProofGraphEncoder(Protocol):
    def score_actions(
        self,
        graph: ProofHypergraph,
        state: SearchState,
        actions: Sequence[str],
        package: SubgoalPackage,
    ) -> Dict[str, float]: ...


class HeuristicLFHGTEncoder:
    """Deterministic fallback for the future trained LF-HGT checkpoint.

    It consumes the same typed graph and action interface, making replacement
    with a torch model an injection rather than a DPPS rewrite.
    """

    def score_actions(
        self,
        graph: ProofHypergraph,
        state: SearchState,
        actions: Sequence[str],
        package: SubgoalPackage,
    ) -> Dict[str, float]:
        lemma_names = {str(item.get("id", "")): float(item.get("relevance_score", 0.0)) for item in package.lemmas}
        scores: Dict[str, float] = {}
        for action in actions:
            score = 0.25
            if action in package.tactics:
                score += 0.15
            if action.startswith(("exact", "assumption", "rfl")):
                score += 0.18
            if action.startswith(("simp", "simpa")):
                score += 0.12
            for lemma_name, relevance in lemma_names.items():
                if lemma_name and lemma_name in action:
                    score += 0.30 * _clip(relevance)
            score += min(0.10, len(graph.edges) / 1000.0)
            score -= min(0.20, len(action) / 500.0)
            scores[action] = _clip(score)
        return scores


@dataclass(frozen=True)
class DPPSArchitectureProfile:
    """Explicit proposal/adapter/graph-controller deployment combination."""

    name: str
    proposal_family: str
    proposal_adapter: str
    graph_backend: str
    expected_tier: str


DPPS_ARCHITECTURE_PROFILES: Dict[str, DPPSArchitectureProfile] = {
    "premium_heat": DPPSArchitectureProfile(
        "premium_heat", "premium_api_llm", "none", "heat", "maximum-performance"
    ),
    "qwen_schwarz_heat": DPPSArchitectureProfile(
        "qwen_schwarz_heat", "qwen", "proof_schwarz", "heat", "performance-per-cost"
    ),
    "premium_schwarz": DPPSArchitectureProfile(
        "premium_schwarz", "premium_api_llm", "proof_schwarz", "proof_schwarz", "experimental"
    ),
    "qwen_schwarz": DPPSArchitectureProfile(
        "qwen_schwarz", "qwen", "proof_schwarz", "proof_schwarz", "economical-experimental"
    ),
}


def resolve_architecture_profile(name: str) -> DPPSArchitectureProfile:
    normalized = str(name).strip().lower().replace("-", "_")
    try:
        return DPPS_ARCHITECTURE_PROFILES[normalized]
    except KeyError as exc:
        choices = ", ".join(sorted(DPPS_ARCHITECTURE_PROFILES))
        raise ValueError(f"Unknown DPPS architecture profile {name!r}; choose one of: {choices}") from exc


class SubprocessLeanExecutor:
    """Fresh-process Lean transition executor.

    Every action sequence is compiled in a new file.  A Lean response that
    contains only ``unsolved goals`` is an accepted intermediate transition;
    any elaboration/tactic/import error rejects the action.  A zero exit code
    with no forbidden placeholder is a closed, clean proof.
    """

    def __init__(
        self,
        workspace_dir: Optional[str] = None,
        timeout_seconds: float = 20.0,
        lean_command: Optional[Sequence[str]] = None,
        temp_dir: Optional[str] = None,
    ):
        self.workspace_dir = Path(workspace_dir or os.getcwd()).resolve()
        self.timeout_seconds = max(0.1, float(timeout_seconds))
        self.lean_command = list(lean_command) if lean_command else self._detect_command()
        self.temp_dir = Path(temp_dir).resolve() if temp_dir else self.workspace_dir / ".dpps_tmp"
        self.logger = logging.getLogger(__name__)

    def _detect_command(self) -> List[str]:
        has_lake_project = any(
            (self.workspace_dir / filename).is_file()
            for filename in ("lakefile.lean", "lakefile.toml")
        )
        return ["lake", "env", "lean"] if has_lake_project else ["lean"]

    async def preflight(self, package: SubgoalPackage) -> LeanExecutionResult:
        return await self.execute(package, ())

    async def execute(self, package: SubgoalPackage, actions: Sequence[str]) -> LeanExecutionResult:
        started = time.perf_counter()
        unsafe = next((action for action in actions if FORBIDDEN_PROOF_TOKENS.search(action)), None)
        if unsafe is not None:
            error = StructuredLeanError(
                "syntax_error", f"Forbidden proof token in action: {unsafe}", unsafe, recoverable=False
            )
            return LeanExecutionResult(False, False, (), "", [error], error.message, 0.0)

        code = self._build_code(package, actions)
        try:
            returncode, output, timed_out = await self._run_lean(code)
            if timed_out:
                error = StructuredLeanError("timeout", "Lean execution timed out", actions[-1] if actions else "")
                return LeanExecutionResult(
                    False, False, (), "", [error], error.message,
                    time.perf_counter() - started, timed_out=True,
                )

            errors = _parse_lean_errors(output, actions[-1] if actions else "")
            only_unsolved = bool(errors) and all(error.category == "unsolved_goals" for error in errors)
            closed = returncode == 0 and not errors
            accepted = closed or only_unsolved
            goals = _extract_goals(output) if only_unsolved else ()
            state_material = "\n".join(goals) if goals else ("CLOSED" if closed else output)
            return LeanExecutionResult(
                accepted=accepted,
                closed=closed,
                goals=goals,
                state_hash=_stable_hash(state_material),
                errors=errors,
                output=output,
                elapsed=time.perf_counter() - started,
            )
        except OSError as exc:
            error = StructuredLeanError("infrastructure_error", str(exc), recoverable=False)
            return LeanExecutionResult(False, False, (), "", [error], str(exc), time.perf_counter() - started)

    async def _run_lean(self, code: str) -> Tuple[int, str, bool]:
        """Compile ``code`` in a fresh Lean process: (returncode, output, timed_out)."""

        self.temp_dir.mkdir(parents=True, exist_ok=True)
        fd, filename = tempfile.mkstemp(prefix="qedai_dpps_", suffix=".lean", dir=str(self.temp_dir))
        os.close(fd)
        path = Path(filename)
        try:
            path.write_text(code, encoding="utf-8")

            def run_lean():
                try:
                    completed = subprocess.run(
                        [*self.lean_command, str(path)],
                        cwd=str(self.workspace_dir),
                        capture_output=True,
                        timeout=self.timeout_seconds,
                        check=False,
                    )
                    return completed.returncode, completed.stdout, completed.stderr, False
                except subprocess.TimeoutExpired as exc:
                    return -1, exc.stdout or b"", exc.stderr or b"", True

            returncode, stdout, stderr, timed_out = await asyncio.to_thread(run_lean)
            output = normalize_diagnostics((stdout + b"\n" + stderr).decode("utf-8", errors="replace"))
            return returncode, output, timed_out
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                self.logger.debug("Could not remove temporary Lean file %s", path)

    def _build_code(self, package: SubgoalPackage, actions: Sequence[str]) -> str:
        imports = "\n".join(f"import {item}" for item in package.imports)
        declaration = _normalize_declaration(
            package.formal_statement,
            package.subgoal_id,
            package.hypotheses,
            context_binders=package.context_binders,
            dependency_hypotheses=package.dependency_hypotheses,
        )
        # ``skip`` is a syntactically valid no-op that leaves the initial goal
        # open, allowing Lean to print y_0 without introducing ``sorry``.
        body = "\n".join(f"  {action}" for action in actions) if actions else "  skip"
        prelude = f"{package.prelude.strip()}\n\n" if package.prelude.strip() else ""
        # Every variable of a subgoal must come from the root theorem or from
        # its own binders.  Without this, a name the planner invented (`s_5`)
        # is auto-bound to an arbitrary Sort and surfaces as the opaque
        # "typeclass instance problem is stuck" instead of "unknown identifier".
        return (
            f"{imports}\n\n{prelude}set_option autoImplicit false in\n"
            f"{declaration} := by\n{body}\n"
        )


DPPS_SYSTEM_PROMPT = (
    "You are the QEDAI tactic proposer for Lean 4 with Mathlib. Reply with at most "
    "four alternative single Lean 4 tactics for the current goal, one per line, with "
    "no numbering, commentary or code fences."
)


class ReplLeanExecutor(SubprocessLeanExecutor):
    """Lean transition executor backed by a persistent REPL pool.

    Same acceptance rules as :class:`SubprocessLeanExecutor`; only the way
    the source reaches Lean differs.  The header's imports are loaded once
    per REPL process instead of once per check.
    """

    def __init__(self, pool: Any, timeout_seconds: float = 20.0, workspace_dir: Optional[str] = None):
        super().__init__(
            workspace_dir=workspace_dir,
            timeout_seconds=timeout_seconds,
            lean_command=["lean-repl"],
        )
        self.pool = pool

    async def _run_lean(self, code: str) -> Tuple[int, str, bool]:
        check = await self.pool.check(code, timeout=self.timeout_seconds)
        return check.returncode, check.output, check.timed_out


FeedbackCallback = Callable[[Dict[str, Any]], Optional[Awaitable[None]]]
RetrievalRefreshCallback = Callable[[SubgoalPackage, Tuple[str, ...]], Any]


class DistributedParallelProofSearch:
    """Incremental verifier-guided Pareto beam search over Lean states."""

    def __init__(
        self,
        llm_formalizer: Optional["LLMFormalizer"],
        num_candidates: int = 3,
        max_parallel_generations: int = 8,
        beam_size: int = 8,
        iteration_limit: int = 12,
        max_verification_calls_per_subgoal: int = 96,
        verification_cost: float = 1.0,
        lean_executor: Optional[LeanExecutor] = None,
        graph_encoder: Optional[ProofGraphEncoder] = None,
        feedback_callback: Optional[FeedbackCallback] = None,
        retrieval_refresh_callback: Optional[RetrievalRefreshCallback] = None,
        architecture_profile: Optional[str] = None,
        heat_checkpoint_path: Optional[str] = None,
        proof_schwarz_encoder: Optional[ProofGraphEncoder] = None,
        allow_encoder_fallback: bool = True,
    ):
        self.formalizer = llm_formalizer
        self.num_candidates = max(1, int(num_candidates))
        self.max_parallel_generations = max(1, int(max_parallel_generations))
        self.beam_size = max(1, int(beam_size))
        self.iteration_limit = max(1, int(iteration_limit))
        self.max_verification_calls_per_subgoal = max(1, int(max_verification_calls_per_subgoal))
        # Spread a subgoal's budget over several rounds (depth) instead of one
        # wide round, and ask the model for proposals only for the best beam
        # states so LLM latency does not dominate the search.
        self.min_expansions_per_round = 6
        self.llm_states_per_round = 3
        self.library_search_oracle = True
        self.verification_cost = max(1e-6, float(verification_cost))
        self.executor = lean_executor or SubprocessLeanExecutor()
        self.logger = logging.getLogger(__name__)
        self.architecture_profile = (
            resolve_architecture_profile(architecture_profile) if architecture_profile else None
        )
        self.allow_encoder_fallback = bool(allow_encoder_fallback)
        self.encoder_warnings: List[str] = []
        self._fallback_graph_encoder = HeuristicLFHGTEncoder()
        self.graph_encoder = graph_encoder or self._create_profile_encoder(
            heat_checkpoint_path, proof_schwarz_encoder, allow_encoder_fallback
        )
        self.feedback_callback = feedback_callback
        self.retrieval_refresh_callback = retrieval_refresh_callback
        self._verification_semaphore = asyncio.Semaphore(self.max_parallel_generations)

    def _create_profile_encoder(
        self,
        heat_checkpoint_path: Optional[str],
        proof_schwarz_encoder: Optional[ProofGraphEncoder],
        allow_fallback: bool,
    ) -> ProofGraphEncoder:
        profile = self.architecture_profile
        if profile is None:
            return HeuristicLFHGTEncoder()
        try:
            if profile.graph_backend == "heat":
                try:
                    from ..encoder.heat_encoder import HEATProofGraphEncoder
                except ImportError:
                    # The focused DPPS tests load this file directly to avoid
                    # initializing unrelated API providers. Preserve that
                    # standalone execution path while normal package imports
                    # continue to use the relative import above.
                    import importlib.util

                    module_path = Path(__file__).resolve().parents[1] / "encoder" / "heat_encoder.py"
                    spec = importlib.util.spec_from_file_location("qedai_heat_encoder", module_path)
                    if spec is None or spec.loader is None:
                        raise ImportError(f"Could not load QEDAI-HEAT module from {module_path}")
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    HEATProofGraphEncoder = module.HEATProofGraphEncoder

                return HEATProofGraphEncoder(checkpoint_path=heat_checkpoint_path)
            if profile.graph_backend == "proof_schwarz":
                if proof_schwarz_encoder is None:
                    raise ValueError(
                        f"Profile {profile.name!r} requires an injected Proof-Schwarz score_actions encoder"
                    )
                return proof_schwarz_encoder
            raise ValueError(f"Unsupported graph backend: {profile.graph_backend}")
        except (ImportError, RuntimeError, ValueError, FileNotFoundError) as exc:
            if not allow_fallback:
                raise
            warning = f"{profile.name} graph backend unavailable ({exc}); using deterministic fallback"
            self.encoder_warnings.append(warning)
            self.logger.warning(warning)
            return HeuristicLFHGTEncoder()

    def _score_actions(
        self,
        graph: ProofHypergraph,
        state: SearchState,
        actions: Sequence[str],
        package: SubgoalPackage,
    ) -> Dict[str, float]:
        """Run the selected graph controller with validated, bounded output.

        A loaded neural checkpoint can still fail at inference because of a
        device, schema, or numerical problem.  When fallback is enabled DPPS
        records that degradation and continues with the deterministic scorer.
        """
        try:
            raw_scores = self.graph_encoder.score_actions(graph, state, actions, package)
            if not isinstance(raw_scores, Mapping):
                raise TypeError("graph encoder must return a mapping of action scores")
            scores: Dict[str, float] = {}
            for action in actions:
                value = float(raw_scores.get(action, 0.0))
                if not math.isfinite(value):
                    raise ValueError(f"non-finite graph score for action {action!r}")
                scores[action] = _clip(value)
            return scores
        except Exception as exc:
            if not self.allow_encoder_fallback:
                raise
            warning = (
                f"{type(self.graph_encoder).__name__} inference failed ({exc}); "
                "using deterministic fallback"
            )
            if warning not in self.encoder_warnings:
                self.encoder_warnings.append(warning)
                self.logger.warning(warning)
            return self._fallback_graph_encoder.score_actions(graph, state, actions, package)

    async def search_proofs(
        self,
        subgoals_with_candidates: Sequence[SubgoalPackage | Mapping[str, Any]],
        lean_feedback_history: Optional[List[str]] = None,
        use_feedback_aware_generation: bool = True,
        model_name: Optional[str] = None,
        beam_size: Optional[int] = None,
        iteration_limit: Optional[int] = None,
    ) -> DPPSResult:
        started = time.time()
        if not subgoals_with_candidates:
            return DPPSResult({}, 0, 0.0, success=False, error_message="No subgoals provided")

        packages = [
            raw
            if isinstance(raw, SubgoalPackage)
            else SubgoalPackage.from_mapping(raw, index)
            for index, raw in enumerate(subgoals_with_candidates)
        ]
        effective_beam = max(1, int(beam_size or self.beam_size))
        effective_iterations = max(1, int(iteration_limit or self.iteration_limit))
        feedback = lean_feedback_history or []

        tasks = [
            self._search_subgoal(package, feedback, use_feedback_aware_generation, model_name, effective_beam, effective_iterations)
            for package in packages
        ]
        try:
            outcomes = await asyncio.gather(*tasks)
        except Exception as exc:
            self.logger.exception("DPPS search failed")
            return DPPSResult({}, 0, time.time() - started, success=False, error_message=str(exc))

        proofs = {outcome.subgoal_id: outcome.verified for outcome in outcomes if outcome.verified}
        partial = {outcome.subgoal_id: outcome.partial for outcome in outcomes if outcome.partial}
        failures = {outcome.subgoal_id: outcome.failures for outcome in outcomes if outcome.failures}
        formalization_errors = {
            outcome.subgoal_id: outcome.formalization_error
            for outcome in outcomes if outcome.formalization_error is not None
        }
        action_outcomes: Dict[str, int] = {}
        for outcome in outcomes:
            for key, count in outcome.action_outcomes.items():
                action_outcomes[key] = action_outcomes.get(key, 0) + int(count)
        preflight_rejections = {
            outcome.subgoal_id: outcome.preflight_rejection
            for outcome in outcomes if outcome.preflight_rejection is not None
        }
        all_proofs = [proof for values in proofs.values() for proof in values]
        average = sum(item.confidence_score for item in all_proofs) / len(all_proofs) if all_proofs else 0.0
        successful = len(proofs)
        warnings: List[str] = list(self.encoder_warnings)
        if successful < len(packages):
            warnings.append(f"Verified {successful}/{len(packages)} subgoals; partial traces retained for the remainder")
        return DPPSResult(
            subgoal_proofs=proofs,
            total_proofs_generated=len(all_proofs),
            search_time=time.time() - started,
            avg_confidence=average,
            total_subgoals_processed=len(packages),
            subgoals_with_successful_generation=successful,
            partial_candidates=partial,
            structured_failures=failures,
            graph_statistics={
                item.subgoal_id: {"nodes": item.graph_nodes, "edges": item.graph_edges}
                for item in outcomes
            },
            total_verification_calls=sum(item.verification_calls for item in outcomes),
            budget_exhausted_subgoals=[item.subgoal_id for item in outcomes if item.budget_exhausted],
            formalization_errors=formalization_errors,
            success=successful == len(packages),
            error_message=None if successful == len(packages) else "One or more subgoals were not Lean-verified",
            warnings=warnings,
            action_outcomes=action_outcomes,
            preflight_rejections=preflight_rejections,
        )

    async def _search_subgoal(
        self,
        package: SubgoalPackage,
        feedback_history: Sequence[str],
        use_feedback: bool,
        model_name: Optional[str],
        beam_size: int,
        iteration_limit: int,
    ) -> SubgoalSearchResult:
        started = time.time()
        graph = self._initial_graph(package)
        failures: List[StructuredLeanError] = []
        outcomes: Dict[str, int] = {}

        def _note(action: str, outcome: str) -> None:
            key = f"{_action_head(action) if action else '<preflight>'}|{outcome}"
            outcomes[key] = outcomes.get(key, 0) + 1

        verification_calls = 0
        call_budget = min(
            self.max_verification_calls_per_subgoal,
            max(1, int(package.compute_budget / self.verification_cost)),
        )

        preflight = await self._preflight(package)
        verification_calls += 1
        if not preflight.accepted:
            error = preflight.errors[0] if preflight.errors else StructuredLeanError(
                "formalization_error", "Lean rejected the initial subgoal", recoverable=False
            )
            if error.category not in ("import_error", "infrastructure_error"):
                error = StructuredLeanError("formalization_error", error.message, raw_output=error.raw_output, recoverable=False)
            failures.extend(preflight.errors or [error])
            _note("", error.category)
            rejection = (_error_text(error.message), _declaration_header(package))
            self.logger.warning(
                "DPPS preflight rejected subgoal %s: %s | %s",
                package.subgoal_id, rejection[0][:160], _declaration_header(package, limit=4000),
            )
            return SubgoalSearchResult(
                package.subgoal_id, [], [], failures, len(graph.nodes), len(graph.edges),
                verification_calls, False, formalization_error=error,
                action_outcomes=outcomes, preflight_rejection=rejection,
            )

        initial_distance = _verifier_distance(preflight.goals, preflight.errors)
        initial = SearchState(
            state_hash=preflight.state_hash,
            goals=preflight.goals,
            actions=(),
            score_vector=(0.0,) * len(DPPS_OBJECTIVES),
            scalar_score=0.0,
            verifier_distance=initial_distance,
            total_cost=self.verification_cost,
            depth=0,
        )
        self._record_state(graph, package, initial, "verified")
        beam = [initial]
        visited = {initial.state_hash}
        verified: List[CandidateProof] = []
        best_partial: Dict[str, SearchState] = {initial.state_hash: initial}
        budget_exhausted = False
        probed: set = set()
        # Mathlib closers and library search apply whenever the imports go
        # beyond Lean's own libraries (a project module such as
        # `ProofBench.X` pulls Mathlib in transitively).
        has_mathlib = any(
            not str(item).startswith(("Init", "Lean", "Std")) for item in package.imports
        )
        oracle_enabled = self.library_search_oracle and has_mathlib

        for iteration in range(iteration_limit):
            if verification_calls >= call_budget:
                budget_exhausted = True
                break

            expansions: List[Tuple[SearchState, str, float]] = []
            for rank, state in enumerate(beam):
                actions = await self._ground_actions(
                    package, state, failures, feedback_history, use_feedback, model_name,
                    ask_llm=rank < self.llm_states_per_round,
                )
                if (
                    oracle_enabled
                    and rank < self.llm_states_per_round
                    and state.state_hash not in probed
                    and verification_calls + 2 < call_budget
                ):
                    # One `exact?` probe per state: its suggestion becomes an
                    # ordinary action that Lean verifies like any other, so no
                    # library-search tactic ever enters a proof script.
                    probed.add(state.state_hash)
                    suggestion, label = await self._oracle_suggestion(package, state)
                    verification_calls += 1
                    _note("exact?", label)
                    if suggestion:
                        actions = [suggestion, *(item for item in actions if item != suggestion)]
                    elif label == "timeout":
                        # Library search is building its index or the goal is
                        # too large; do not pay that again for this subgoal.
                        oracle_enabled = False
                        self.logger.warning(
                            "exact? probe timed out for subgoal %s; oracle disabled for this subgoal",
                            package.subgoal_id,
                        )
                self._record_repair_candidates(graph, failures, actions)
                encoder_scores = self._score_actions(graph, state, actions, package)
                total = max(1, len(actions))
                for position, action in enumerate(actions):
                    # Grounding order carries intent (model proposals, then
                    # closers, then premise variants).  Blend it with the
                    # controller score so a weak controller cannot bury the
                    # goal-specific proposals under twenty premise rewrites.
                    position_bonus = (total - position) / total
                    expansions.append((state, action, 0.5 * encoder_scores.get(action, 0.0) + 0.5 * position_bonus))

            # Reserve one verifier call for the mandatory clean reconstruction
            # of any proof-closing transition found in this batch, and spread
            # the budget over rounds so the search can go deeper than one tactic.
            remaining = max(0, call_budget - verification_calls - 1)
            per_round = max(self.min_expansions_per_round, call_budget // 4)
            expansions = sorted(expansions, key=lambda item: item[2], reverse=True)[:min(remaining, per_round)]
            if not expansions:
                refreshed = await self._refresh_retrieval(package, beam[0].goals if beam else ())
                if refreshed:
                    continue
                break

            results = await asyncio.gather(
                *[self._execute(package, state.actions + (action,)) for state, action, _ in expansions]
            )
            verification_calls += len(results)
            next_states: List[SearchState] = []
            made_progress = False

            for (parent, action, encoder_score), execution in zip(expansions, results):
                action_id = self._record_action(graph, parent, action, encoder_score)
                if not execution.accepted:
                    action_errors = execution.errors or [StructuredLeanError("lean_error", execution.output, action)]
                    failures.extend(action_errors)
                    _note(action, action_errors[0].category)
                    self._record_failure(graph, action_id, action_errors)
                    await self._emit_feedback(package, action, parent, execution, accepted=False)
                    continue

                if not execution.closed and execution.state_hash == parent.state_hash:
                    unchanged = StructuredLeanError("unchanged_state", "Lean accepted the action but the canonical goal state did not change", action)
                    failures.append(unchanged)
                    _note(action, "unchanged")
                    self._record_failure(graph, action_id, [unchanged])
                    continue

                distance = _verifier_distance(execution.goals, execution.errors)
                vector = self._score_state(package, parent, action, execution, encoder_score, distance)
                state = SearchState(
                    state_hash=execution.state_hash,
                    goals=execution.goals,
                    actions=parent.actions + (action,),
                    score_vector=vector,
                    scalar_score=sum(vector) / len(vector),
                    verifier_distance=distance,
                    total_cost=parent.total_cost + self.verification_cost,
                    depth=parent.depth + 1,
                    used_lemma_ids=tuple(sorted(set(parent.used_lemma_ids) | set(_used_lemmas(action, package.lemmas)))),
                )
                state_node = self._record_state(graph, package, state, "verified")
                graph.add_edge(ProofGraphEdge(
                    action_id,
                    state_node,
                    "transforms_to",
                    1.0,
                    (vector[0], _clip(execution.elapsed / 20.0), 1.0),
                ))
                await self._emit_feedback(package, action, parent, execution, accepted=True, score_vector=vector)

                if execution.closed:
                    _note(action, "closed")
                    # A second fresh process is the clean reconstruction check.
                    if verification_calls >= call_budget:
                        budget_exhausted = True
                        continue
                    clean = await self._execute(package, state.actions)
                    verification_calls += 1
                    if clean.closed and clean.accepted:
                        proof = self._candidate_from_state(package, state, len(verified), started, model_name, verified=True)
                        verified.append(proof)
                        self._record_verification(graph, state_node, True)
                        if len(verified) >= self.num_candidates:
                            break
                    else:
                        failures.extend(clean.errors)
                        self._record_verification(graph, state_node, False)
                    continue

                _note(action, "progress")
                if state.state_hash not in visited:
                    visited.add(state.state_hash)
                    next_states.append(state)
                    best_partial[state.state_hash] = state
                    made_progress = made_progress or distance < parent.verifier_distance or state.depth > parent.depth

            if len(verified) >= self.num_candidates:
                break
            if not next_states:
                refreshed = await self._refresh_retrieval(package, beam[0].goals if beam else ())
                if refreshed and verification_calls < call_budget:
                    continue
                if package.gap_flag:
                    failures.append(StructuredLeanError(
                        "premise_gap",
                        "PGTM premise-gap escalation requested after DPPS stagnation",
                        recoverable=True,
                    ))
                break
            beam = _select_diverse_pareto_beam(next_states, beam_size)
            if not made_progress:
                await self._refresh_retrieval(package, beam[0].goals if beam else ())

        partial_states = sorted(best_partial.values(), key=lambda item: item.scalar_score, reverse=True)
        partial = [
            self._candidate_from_state(package, state, index, started, model_name, verified=False)
            for index, state in enumerate(partial_states[:beam_size]) if state.actions
        ]
        return SubgoalSearchResult(
            package.subgoal_id,
            verified,
            partial,
            failures,
            len(graph.nodes),
            len(graph.edges),
            verification_calls,
            budget_exhausted or verification_calls >= call_budget,
            action_outcomes=outcomes,
        )

    async def _execute(self, package: SubgoalPackage, actions: Sequence[str]) -> LeanExecutionResult:
        async with self._verification_semaphore:
            return await self.executor.execute(package, actions)

    async def _oracle_suggestion(
        self, package: SubgoalPackage, state: SearchState
    ) -> Tuple[Optional[str], str]:
        """Run ``exact?`` on ``state``; return its ``Try this:`` term and a label.

        The label is ``hit``, ``miss`` (library search found nothing usable),
        ``timeout`` or ``error`` (the checker failed), for telemetry.
        """
        started = time.perf_counter()
        try:
            probe = await self._execute(package, tuple(state.actions) + ("exact?",))
        except Exception as exc:  # the oracle is optional; never fail the search
            self.logger.debug("exact? probe failed for subgoal %s: %s", package.subgoal_id, exc)
            return None, "error"
        elapsed = time.perf_counter() - started
        if getattr(probe, "timed_out", False):
            return None, "timeout"
        if any(error.category == "infrastructure_error" for error in probe.errors or ()):
            return None, "error"
        suggestion = _parse_try_this(probe.output or "")
        self.logger.debug(
            "exact? probe for subgoal %s took %.1fs: %s",
            package.subgoal_id, elapsed, (suggestion or _error_text(probe.output or ""))[:160],
        )
        if not suggestion:
            return None, "miss"
        cleaned = _clean_action(suggestion)
        if (
            not cleaned
            or FORBIDDEN_PROOF_TOKENS.search(cleaned)
            or _is_incomplete_tactic(cleaned)
            or not cleaned.startswith(("exact ", "refine ", "apply "))
        ):
            return None, "miss"
        return cleaned, "hit"

    async def _preflight(self, package: SubgoalPackage) -> LeanExecutionResult:
        async with self._verification_semaphore:
            return await self.executor.preflight(package)

    async def _ground_actions(
        self,
        package: SubgoalPackage,
        state: SearchState,
        failures: Sequence[StructuredLeanError],
        feedback_history: Sequence[str],
        use_feedback: bool,
        model_name: Optional[str],
        ask_llm: bool = True,
    ) -> List[str]:
        actions: List[str] = []
        if self.formalizer is not None and ask_llm:
            # Goal-specific proposals first: they survive the candidate cap and
            # lead the expansion ranking.
            actions.extend(await self._llm_actions(package, state, feedback_history if use_feedback else (), model_name))
        actions.extend(("assumption", "rfl", "simp"))
        if any(not str(item).startswith(("Init", "Lean", "Std")) for item in package.imports):
            actions.extend(MATHLIB_CLOSERS)
        actions.extend(package.tactics)

        # Premise actions.  Run 11881: `exact <lemma>` closed 6 of 816 and
        # `simpa using <lemma>` 0 of 448, so only the two best lemmas get a
        # direct `exact`/`apply`, equations also get a rewrite, and the
        # `exact?` oracle (`_oracle_suggestion`) covers the long tail.
        premises = 0
        for lemma in package.lemmas:
            name = str(lemma.get("id", "")).strip()
            if not name or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_'.]*", name):
                continue
            statement = str(lemma.get("statement", ""))
            if premises < 2:
                actions.extend((f"exact {name}", f"apply {name}"))
            if "=" in statement or "↔" in statement:
                actions.append(f"rw [{name}]")
            premises += 1
            if premises >= 4:
                break

        recent_categories = {error.category for error in failures[-8:]}
        if "type_mismatch" in recent_categories:
            actions.extend(("assumption", "simpa"))
        if "failed_rewrite" in recent_categories:
            actions.extend(("simp", "aesop"))
        if "missing_instance" in recent_categories:
            actions.append("infer_instance")

        output: List[str] = []
        seen = set()
        for action in actions:
            cleaned = _clean_action(action)
            if not cleaned or cleaned in seen or FORBIDDEN_PROOF_TOKENS.search(cleaned):
                continue
            if _is_incomplete_tactic(cleaned):
                continue
            if not _closer_applicable(cleaned, getattr(state, "goals", ()) or ()):
                continue
            seen.add(cleaned)
            output.append(cleaned)
        return output[:32]

    async def _llm_actions(
        self,
        package: SubgoalPackage,
        state: SearchState,
        feedback_history: Sequence[str],
        model_name: Optional[str],
    ) -> List[str]:
        lemma_text = "\n".join(
            f"- {item.get('id', '')} : {item.get('statement', '')}" for item in package.lemmas[:12]
        )
        prompt = f"""You are proposing the next Lean 4 tactic for one verified proof state.
Return at most four alternative single tactics, one per line. Do not use sorry, admit,
axiom, unsafe, or native_decide.

Natural-language subgoal: {package.natural_language_statement}
Formal subgoal: {package.formal_statement}
Current Lean goals:\n{chr(10).join(state.goals)}
Imports: {', '.join(package.imports)}
Retrieved declarations:\n{lemma_text}
Previous verifier errors:\n{chr(10).join(feedback_history[-3:])}
"""
        try:
            complete = getattr(self.formalizer, "complete", None)
            if complete is not None:
                text = await complete(prompt, system_prompt=DPPS_SYSTEM_PROMPT, model_name=model_name)
            else:
                result = await self.formalizer.formalize_problem(prompt, mode="skeleton_only", model_name=model_name)
                text = getattr(result, "lean_skeleton", "")
            return _extract_llm_actions(str(text))
        except Exception as exc:
            self.logger.debug("LLM action proposal failed for subgoal %s: %s", package.subgoal_id, exc)
            return []

    def _score_state(
        self,
        package: SubgoalPackage,
        parent: SearchState,
        action: str,
        execution: LeanExecutionResult,
        encoder_score: float,
        distance: float,
    ) -> Tuple[float, ...]:
        progress = 1.0 if execution.closed else _clip((parent.verifier_distance - distance) / max(1.0, parent.verifier_distance))
        semantic = _token_overlap(package.natural_language_statement, action)
        formal = max(_token_overlap("\n".join(parent.goals), action), 0.2 if execution.accepted else 0.0)
        lemma_ids = _used_lemmas(action, package.lemmas)
        relevance = max(
            (float(item.get("relevance_score", 0.0)) for item in package.lemmas if str(item.get("id", "")) in lemma_ids),
            default=0.35 if not lemma_ids else 0.0,
        )
        reliability = _clip(0.55 * encoder_score + 0.45 * (1.0 if execution.accepted else 0.0))
        simplicity = 1.0 / (1.0 + len(parent.actions) + max(1, len(action.split())) / 4.0)
        repairability = 1.0 if execution.accepted else _clip(sum(1 for error in execution.errors if error.recoverable) / max(1, len(execution.errors)))
        return bounded_vector(
            (progress, semantic, formal, relevance, reliability, simplicity, repairability),
            len(DPPS_OBJECTIVES),
        )

    def _initial_graph(self, package: SubgoalPackage) -> ProofHypergraph:
        graph = ProofHypergraph()
        nl_id = f"subgoal-nl:{package.subgoal_id}"
        lean_id = f"subgoal-lean:{package.subgoal_id}"
        graph.add_node(ProofGraphNode(nl_id, "subgoal_NL", package.natural_language_statement, "planner"))
        graph.add_node(ProofGraphNode(lean_id, "subgoal_Lean", package.formal_statement, "planner"))
        graph.add_edge(ProofGraphEdge(nl_id, lean_id, "aligned_with", 1.0))
        for hypothesis in package.hypotheses:
            node_id = f"hypothesis:{_stable_hash(hypothesis)}"
            graph.add_node(ProofGraphNode(node_id, "hypothesis", hypothesis, "planner"))
            graph.add_edge(ProofGraphEdge(node_id, lean_id, "applies_to", 1.0))
        for dependency in package.dependencies:
            node_id = f"subgoal-dependency:{dependency}"
            graph.add_node(ProofGraphNode(node_id, "subgoal_Lean", str(dependency), "planner"))
            graph.add_edge(ProofGraphEdge(node_id, lean_id, "depends_on", 1.0))
        for module in package.imports:
            node_id = f"import:{module}"
            graph.add_node(ProofGraphNode(node_id, "mathlib_module", module, "retrieved"))
            graph.add_edge(ProofGraphEdge(node_id, lean_id, "provides_context", 1.0))
        for lemma in package.lemmas:
            name = str(lemma.get("id", ""))
            node_id = f"lemma:{name}"
            confidence = _clip(float(lemma.get("relevance_score", 0.0)))
            type_compatibility = _clip(float(lemma.get("type_compatibility", confidence)))
            source_trust = _clip(float(lemma.get("source_trust", 0.8)))
            graph.add_node(ProofGraphNode(node_id, "lemma", name, "retrieved", confidence))
            graph.add_edge(ProofGraphEdge(
                node_id,
                lean_id,
                "retrieves",
                confidence,
                (type_compatibility, source_trust, 1.0),
            ))
        for tactic in package.tactics:
            node_id = f"tactic-template:{_stable_hash(tactic)}"
            graph.add_node(ProofGraphNode(node_id, "tactic", tactic, "pgtm", 0.7))
            graph.add_edge(ProofGraphEdge(node_id, lean_id, "applies_to", 0.7))
        return graph

    def _record_state(self, graph: ProofHypergraph, package: SubgoalPackage, state: SearchState, provenance: str) -> str:
        node_id = f"proof-state:{package.subgoal_id}:{state.state_hash}"
        graph.add_node(ProofGraphNode(node_id, "proof_state", "\n".join(state.goals) or "closed", provenance, 1.0))
        lean_id = f"subgoal-lean:{package.subgoal_id}"
        if lean_id in graph.nodes:
            graph.add_edge(ProofGraphEdge(
                lean_id,
                node_id,
                "has_state",
                1.0,
                (
                    _clip(1.0 / (1.0 + state.verifier_distance)),
                    _clip(state.total_cost / max(1.0, package.compute_budget)),
                    _clip(1.0 / (1.0 + state.depth)),
                ),
            ))
        return node_id

    def _record_action(self, graph: ProofHypergraph, parent: SearchState, action: str, confidence: float) -> str:
        state_id = next((node_id for node_id in graph.nodes if node_id.endswith(parent.state_hash)), "")
        action_id = f"action:{_stable_hash(parent.state_hash + action)}"
        graph.add_node(ProofGraphNode(action_id, "tactic", action, "predicted", confidence))
        if state_id:
            graph.add_edge(ProofGraphEdge(
                state_id,
                action_id,
                "applies_to",
                confidence,
                (0.0, _clip(len(action) / 500.0), 1.0),
            ))
        return action_id

    @staticmethod
    def _record_repair_candidates(
        graph: ProofHypergraph,
        failures: Sequence[StructuredLeanError],
        actions: Sequence[str],
    ) -> None:
        """Expose structured error-to-repair history before neural ranking."""
        if not failures:
            return
        error_nodes = {
            node.label: node_id
            for node_id, node in graph.nodes.items()
            if node.kind == "Lean_error"
        }
        for error in failures[-4:]:
            error_id = error_nodes.get(error.message)
            if not error_id:
                continue
            for action in actions[:8]:
                repair_id = f"repair:{_stable_hash(error_id + action)}"
                graph.add_node(ProofGraphNode(repair_id, "repair", action, "structured_repair", 0.5))
                graph.add_edge(ProofGraphEdge(
                    error_id,
                    repair_id,
                    "repaired_by",
                    0.5,
                    (1.0 if error.recoverable else 0.0, 0.0, 1.0),
                ))

    @staticmethod
    def _record_failure(graph: ProofHypergraph, action_id: str, errors: Sequence[StructuredLeanError]) -> None:
        for error in errors:
            error_id = f"lean-error:{_stable_hash(action_id + error.category + error.message)}"
            graph.add_node(ProofGraphNode(error_id, "Lean_error", error.message, "verified", 1.0))
            graph.add_edge(ProofGraphEdge(
                action_id,
                error_id,
                "fails_with",
                1.0,
                (1.0 if error.recoverable else 0.0, 0.0, 1.0),
            ))

    @staticmethod
    def _record_verification(graph: ProofHypergraph, state_id: str, success: bool) -> None:
        result_id = f"verifier-result:{state_id}:{int(success)}"
        graph.add_node(ProofGraphNode(result_id, "verifier_result", "success" if success else "failure", "verified", 1.0))
        graph.add_edge(ProofGraphEdge(
            state_id,
            result_id,
            "verifies",
            1.0,
            (1.0 if success else 0.0, 0.0, 1.0),
        ))

    async def _emit_feedback(
        self,
        package: SubgoalPackage,
        action: str,
        parent: SearchState,
        result: LeanExecutionResult,
        accepted: bool,
        score_vector: Sequence[float] = (),
    ) -> None:
        if self.feedback_callback is None:
            return
        payload = {
            "subgoal_id": package.subgoal_id,
            "fingerprint": package.pgtm_fingerprint,
            "arm_keys": package.pgtm_arm_keys,
            "action": action,
            "accepted": accepted,
            "closed": result.closed,
            "parent_distance": parent.verifier_distance,
            "score_vector": list(score_vector),
            "errors": [error.category for error in result.errors],
        }
        response = self.feedback_callback(payload)
        if inspect.isawaitable(response):
            await response

    async def _refresh_retrieval(self, package: SubgoalPackage, goals: Tuple[str, ...]) -> bool:
        if self.retrieval_refresh_callback is None:
            return False
        response = self.retrieval_refresh_callback(package, goals)
        if inspect.isawaitable(response):
            response = await response
        if not response:
            return False
        existing = {str(item.get("id", "")) for item in package.lemmas}
        added = False
        for item in response:
            candidate = dict(item)
            if str(candidate.get("id", "")) not in existing:
                package.lemmas.append(candidate)
                existing.add(str(candidate.get("id", "")))
                added = True
        return added

    @staticmethod
    def _candidate_from_state(
        package: SubgoalPackage,
        state: SearchState,
        proof_id: int,
        started: float,
        model_name: Optional[str],
        verified: bool,
    ) -> CandidateProof:
        used_indices = [
            index for index, lemma in enumerate(package.lemmas)
            if str(lemma.get("id", "")) in state.used_lemma_ids
        ]
        vector = bounded_vector(state.score_vector, len(DPPS_OBJECTIVES))
        confidence = _clip(state.scalar_score)
        return CandidateProof(
            subgoal_id=package.subgoal_id,
            proof_id=proof_id,
            proof_script="\n".join(state.actions),
            tactics=list(state.actions),
            rank=proof_id,
            confidence_score=confidence,
            generation_time=time.time() - started,
            used_lemma_indices=used_indices,
            llm_model=model_name or "",
            verified=verified,
            lean_state_hash=state.state_hash,
            score_vector=vector,
            verifier_trace=list(state.goals),
            formal_statement=package.formal_statement,
            natural_language_statement=package.natural_language_statement,
            dependencies=list(package.dependencies),
            hypotheses=list(package.hypotheses),
            imports=list(package.imports),
            verification_cost=state.total_cost,
            unresolved_goals=len(state.goals),
            repair_distance=max(0.0, 1.0 - vector[6]),
            semantic_faithfulness=vector[1],
            lemma_relevance=vector[3],
            tactic_reliability=vector[4],
            proof_simplicity=vector[5],
            repairability=vector[6],
        )


def _normalize_imports(imports: Any) -> List[str]:
    if isinstance(imports, str):
        imports = [imports]
    output = []
    for item in imports or []:
        cleaned = str(item).strip()
        if cleaned.startswith("import "):
            cleaned = cleaned[7:].strip()
        if cleaned and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_'.]*", cleaned):
            output.append(cleaned)
    return list(dict.fromkeys(output))


_BINDER_OPEN = {"(": ")", "{": "}", "[": "]", "⦃": "⦄"}
_BINDER_CLOSE = set(_BINDER_OPEN.values())
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_'.₀-₉!?]*$")
_DECLARATION = re.compile(r"^\s*(?:theorem|lemma|example)\b\s*(?P<name>[^\s:({\[⦃]*)", re.M)


def _split_declaration(text: str) -> Tuple[str, str]:
    """Split ``theorem name <binders> : <proposition>`` into binders and proposition."""

    match = _DECLARATION.match(text)
    if not match:
        return "", text.strip()
    depth: List[str] = []
    for index in range(match.end(), len(text)):
        character = text[index]
        if character in _BINDER_OPEN:
            depth.append(_BINDER_OPEN[character])
        elif character in _BINDER_CLOSE:
            if depth and depth[-1] == character:
                depth.pop()
        elif character == ":" and not depth:
            return text[match.end():index].strip(), text[index + 1:].strip()
    return text[match.end():].strip(), ""


def _binder_groups(binders: str) -> List[str]:
    """Top-level ``(...)``, ``{...}``, ``[...]`` and ``⦃...⦄`` groups of a binder list."""

    groups: List[str] = []
    depth: List[str] = []
    start = None
    for index, character in enumerate(binders):
        if character in _BINDER_OPEN:
            if not depth:
                start = index
            depth.append(_BINDER_OPEN[character])
        elif character in _BINDER_CLOSE and depth and depth[-1] == character:
            depth.pop()
            if not depth and start is not None:
                groups.append(binders[start:index + 1])
                start = None
    return groups


def _binder_names(binders: str) -> set:
    names: set = set()
    for group in _binder_groups(binders):
        inner = group[1:-1]
        head = inner.split(":", 1)[0] if ":" in inner else ""
        names.update(token for token in head.split() if _IDENTIFIER.match(token))
    return names


def root_binders(source: str) -> str:
    """Binders of the last theorem/lemma in ``source`` (``""`` if none are found)."""

    matches = list(_DECLARATION.finditer(source or ""))
    if not matches:
        return ""
    binders, _ = _split_declaration(source[matches[-1].start():])
    return re.sub(r"\s+", " ", binders).strip()


_BIG_OPERATOR_IN = re.compile(r"([∑∏])\s*([^,∈\n]+?)\s+in\s+")


def modernize_lean_syntax(text: str) -> str:
    """Rewrite Lean 3 / old-Mathlib surface syntax that models still produce.

    Run 11882: every subgoal of two problems died at its first Lean check on
    ``unexpected token 'in'`` because the planner wrote ``∑ k in Finset.range
    98, u k``; current Mathlib only accepts ``∑ k ∈ Finset.range 98, u k``.
    """
    return _BIG_OPERATOR_IN.sub(r"\1 \2 ∈ ", str(text or ""))


def subgoal_proposition(formal: str) -> str:
    """The proposition a planner subgoal states, without any declaration wrapper."""

    text = modernize_lean_syntax(str(formal or "")).strip().replace("```lean", "").replace("```", "").strip()
    text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("import ")).strip()
    if "⊢" in text:
        text = text.split("⊢", 1)[1].strip()
    text = re.split(r"\s*:=\s*by\b", text, maxsplit=1)[0].strip()
    if _DECLARATION.match(text):
        _, proposition = _split_declaration(text)
        text = proposition
    return re.sub(r"\s+", " ", text).strip()


def _binders(hypotheses: Sequence[str], exclude_names: Optional[set] = None) -> str:
    """Render planner hypotheses (``n : Nat``, ``h : 0 < n``) as theorem binders.

    The planner splits its HYPOTHESES field on commas, which also splits
    types such as ``∀ x, 0 < f x``; a fragment without a colon is glued back
    onto the previous hypothesis.  A bare name (``h₀``, ``SG5``) cannot be a
    binder and is dropped: it refers to something already in context.  So is
    any hypothesis whose name the root theorem already binds.
    """

    exclude = exclude_names or set()
    merged: List[Tuple[str, bool]] = []  # (text, already wrapped in brackets)
    for item in hypotheses:
        text = str(item).strip().rstrip(",")
        if not text or text.lower() in ("none", "n/a"):
            continue
        if text.startswith(("(", "{", "[", "⦃")):
            merged.append((text, True))
            continue
        if ":" not in text:
            if _IDENTIFIER.match(text) or not merged or merged[-1][1]:
                continue  # a name, not a hypothesis
            merged[-1] = (f"{merged[-1][0]}, {text}", False)
            continue
        merged.append((text, False))
    kept = []
    for text, wrapped in merged:
        group = text if wrapped else f"({text})"
        names = _binder_names(group)
        if names and names <= exclude:
            continue
        kept.append(group)
    return " ".join(kept)


def _normalize_declaration(
    formal: str,
    subgoal_id: int,
    hypotheses: Sequence[str] = (),
    context_binders: str = "",
    dependency_hypotheses: Sequence[str] = (),
) -> str:
    text = modernize_lean_syntax(formal).strip().replace("```lean", "").replace("```", "").strip()
    text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("import ")).strip()
    if "⊢" in text:
        text = text.split("⊢", 1)[1].strip()
    hypotheses = [modernize_lean_syntax(str(item)) for item in hypotheses]
    context_binders = modernize_lean_syntax(context_binders)
    dependency_hypotheses = [modernize_lean_syntax(str(item)) for item in dependency_hypotheses]
    own_binders = ""
    if _DECLARATION.match(text):
        text = re.split(r"\s*:=\s*by\b", text, maxsplit=1)[0].strip()
        text = re.split(r"\s*:=\s*", text, maxsplit=1)[0].strip()
        if not context_binders:
            return text  # no stitching context known: keep the planner's declaration
        own_binders, text = _split_declaration(text)
    if not text:
        text = "True"
    groups: List[str] = []
    if context_binders:
        groups.append(context_binders.strip())
    taken = _binder_names(context_binders)
    for hypothesis in dependency_hypotheses:
        hypothesis = str(hypothesis).strip()
        if hypothesis:
            groups.append(hypothesis if hypothesis.startswith("(") else f"({hypothesis})")
            taken |= _binder_names(groups[-1])
    extra = _binders([*_binder_groups(own_binders), *hypotheses], exclude_names=taken)
    if extra:
        groups.append(extra)
    binders = " ".join(group for group in groups if group)
    if binders:
        return f"theorem qedai_dpps_subgoal_{subgoal_id} {binders} : {text}"
    return f"theorem qedai_dpps_subgoal_{subgoal_id} : {text}"


# Lean messages that mean "the tactic ran and did not work", as opposed to a
# broken checker.  Matched only when no more specific category applies.
_FAILED_TACTIC_NEEDLES = (
    "tactic", "failed", "could not", "made no progress", "no goals", "not a positivity goal",
    "motive is not type correct", "equality or iff proof expected", "unable to", "cannot",
    "maximum recursion depth", "must not contain free variables", "no applicable",
)
_INFRASTRUCTURE_NEEDLES = (
    "exited unexpectedly", "timed out", "lean repl", "not running", "stdin closed",
    "unexpected lean repl reply", "lake", "no such file", "permission denied",
)

# Tactic keywords that need an argument: PGTM's tactic templates and model
# replies sometimes hand over the bare keyword, which can only be a parse error.
_INCOMPLETE_TACTICS = frozenset({
    "exact", "apply", "rw", "rwa", "erw", "rewrite", "induction", "cases", "rcases", "obtain",
    "refine", "refine'", "use", "exists", "have", "show", "calc", "conv", "unfold", "specialize",
    "generalize", "subst", "revert", "exacts", "nth_rewrite", "nth_rw", "simp_rw", "change", "set",
    "let", "suffices", "by_cases", "rename_i", "classical", "simp only", "simp_all only",
})
# Library-search tactics are slow, non-deterministic and would leave `exact?`
# in the final script; the search proposes concrete tactics instead.
_LIBRARY_SEARCH_TACTICS = frozenset({"exact?", "apply?", "rw?", "simp?", "simp_all?", "aesop?", "hint", "says"})
# A tactic line ending in one of these is cut off.
_DANGLING_TAILS = ("only", "[", "at", "using", ":=", "with", "←", "<;>", ";", ",")
# Lean 3 / mathlib3 tactics that models still propose; none exists in Lean 4 Mathlib.
_LEAN3_TACTICS = frozenset({
    "ring_exp", "library_search", "tidy", "finish", "obviously", "norm_fin", "omega_nat",
    "squeeze_simp", "suggest", "cases'", "rcases'", "linarith!", "nlinarith!", "norm_num1",
    "refl", "existsi",
})
# Lean 3 `cases h with x hx` / `induction n with n ih`; Lean 4 wants `| ...`
# alternatives (or `obtain`/`rcases` with an anonymous-constructor pattern).
_LEAN3_WITH = re.compile(r"^(?:cases|induction)\s+.+?\s+with\s+(?![|⟨])")

# Closing tactics worth a check on any Mathlib goal, roughly by cost.
MATHLIB_CLOSERS = (
    "norm_num", "omega", "linarith", "positivity", "aesop", "simp_all",
    "nlinarith", "field_simp", "ring_nf", "tauto",
)


def _action_head(action: str) -> str:
    text = action.strip()
    if not text:
        return "<empty>"
    return text.split(maxsplit=1)[0].rstrip("[(,;")


def _is_incomplete_tactic(action: str) -> bool:
    text = action.strip()
    if not text:
        return True
    if text in _INCOMPLETE_TACTICS or text.endswith(_DANGLING_TAILS):
        return True
    if re.search(r"(?:^|\s)by$", text):
        return True  # `have h : P := by` with nothing after it (46 syntax errors in run 11882)
    if _LEAN3_WITH.match(text):
        return True
    head = _action_head(text)
    if head[:1].isupper():
        # No Lean 4 tactic starts with a capital letter: `Nat.succ`, `Fin.succ`
        # and friends are terms the model pasted where a tactic belongs.
        return True
    return head in _LIBRARY_SEARCH_TACTICS or head in _LEAN3_TACTICS


_RELATION_TOKENS = ("<", "≤", "=", "≠", ">", "≥", "∣", "False")
_LOGIC_TOKENS = ("∧", "∨", "¬", "↔", "→", "False")
_TRY_THIS = re.compile(r"Try this:[ \t]*(.*)$")
# Lean tags the suggestion with its origin: ``[apply] exact foo``.
_SUGGESTION_TAG = re.compile(r"^\[[A-Za-z_?]+\]\s*")
_DIAGNOSTIC_PREFIX = re.compile(r"^\S+\.lean:\d+:\d+:")


def _goal_target(goals: Sequence[str]) -> str:
    """The first goal's proposition (text after ``⊢``), whitespace-collapsed."""
    for chunk in goals:
        for line in str(chunk).splitlines():
            stripped = line.strip()
            if stripped.startswith("⊢"):
                return re.sub(r"\s+", " ", stripped[1:]).strip()
    return ""


def _goal_hypothesis_types(goals: Sequence[str]) -> List[str]:
    types: List[str] = []
    for chunk in goals:
        for line in str(chunk).splitlines():
            stripped = line.strip()
            if stripped.startswith("⊢"):
                return types
            if " : " in stripped:
                types.append(re.sub(r"\s+", " ", stripped.split(" : ", 1)[1]).strip())
    return types


def _closer_applicable(action: str, goals: Sequence[str]) -> bool:
    """Cheap goal-shape gate for closers that cannot apply to the goal.

    Run 11881 spent about 3,000 of 7,263 Lean checks on tactics that closed
    under one percent: `positivity` 0/235 on goals that were not `0 < _`,
    `field_simp` 0/183 without a division in sight, `assumption` 6/407 and
    `rfl` 1/405 on goals no hypothesis matched.  The gate only ever drops an
    action; anything it does not recognise is kept.
    """
    target = _goal_target(goals)
    if not target:
        return True
    head = _action_head(action)
    text = " ".join(str(chunk) for chunk in goals)
    if action == "assumption":
        return target in _goal_hypothesis_types(goals)
    if action == "rfl":
        return any(token in target for token in ("=", "↔", "≤", "≥", "⊆"))
    if head == "positivity":
        # The goal itself must be `0 < e`, `0 ≤ e` or `e ≠ 0`; a `0` inside
        # the expression (`a + 0 ≤ b`) is not a positivity goal.
        return bool(
            re.match(r"0\s*[<≤]\s", target)
            or re.search(r"≠\s*0(?![.\w])", target)
        )
    if head in ("omega", "linarith", "nlinarith"):
        if target.startswith(("∃", "∀")):
            return False
        return any(token in target for token in _RELATION_TOKENS)
    if head == "field_simp":
        return "/" in text or "⁻¹" in text
    if head in ("ring_nf", "ring"):
        return "=" in target
    if head == "tauto":
        return any(token in target for token in _LOGIC_TOKENS)
    return True


def _parse_try_this(output: str) -> Optional[str]:
    """The term Lean's ``exact?`` suggests, or None.

    Current Lean prints the suggestion on the lines after ``Try this:``,
    tagged with its origin::

        qedai_repl.lean:4:2: info: Try this:
          [apply] exact Nat.le_add_right_of_le h

    Older versions put it on the same line.  Both forms are read; the tag is
    dropped.  (The first version of this parser accepted only the one-line
    form and so reported 561 misses and no hits on the HPC.)
    """
    lines = output.replace("\r", "").split("\n")
    for index, line in enumerate(lines):
        match = _TRY_THIS.search(line)
        if not match:
            continue
        parts: List[str] = []
        first = match.group(1).strip()
        if first:
            parts.append(first)
        for continuation in lines[index + 1:]:
            stripped = continuation.strip()
            if (
                not stripped
                or _DIAGNOSTIC_PREFIX.match(stripped)
                or stripped.startswith(("error:", "warning:", "info:"))
            ):
                break
            parts.append(stripped)
        if not parts:
            return None
        suggestion = _SUGGESTION_TAG.sub("", " ".join(parts).strip()).strip()
        return suggestion or None
    return None


def _error_text(message: str) -> str:
    """First line of a Lean message without its file position."""
    first = next((line.strip() for line in str(message or "").splitlines() if line.strip()), "")
    if "error:" in first:
        first = first.split("error:", 1)[1].strip()
    return first[:200]


def _declaration_header(package: "SubgoalPackage", limit: int = 240) -> str:
    """The theorem line DPPS sends to Lean for ``package``, for telemetry."""
    try:
        declaration = _normalize_declaration(
            package.formal_statement,
            package.subgoal_id,
            package.hypotheses,
            context_binders=package.context_binders,
            dependency_hypotheses=package.dependency_hypotheses,
        )
    except Exception:  # telemetry must never fail the search
        declaration = str(package.formal_statement)
    return re.sub(r"\s+", " ", declaration).strip()[:limit]


def _parse_lean_errors(output: str, action: str = "") -> List[StructuredLeanError]:
    lower = output.lower()
    if "error:" not in lower:
        return []
    categories: List[str] = []
    patterns = (
        ("unknown_identifier", ("unknown identifier", "unknown constant")),
        ("type_mismatch", ("type mismatch", "application type mismatch", "has type")),
        ("failed_rewrite", ("did not find instance of the pattern", "rewrite tactic failed", "tactic 'rw' failed")),
        ("missing_instance", ("failed to synthesize", "typeclass instance problem", "synth_instance")),
        ("metavariable_unsolved", ("declaration has metavariables", "unsolved metavariable", "synthetic opaque")),
        ("syntax_error", ("unexpected token", "unexpected end of input", "parser", "invalid syntax")),
        ("import_error", ("unknown package", "unknown module prefix", "could not find", "missing manifest")),
        ("timeout", ("(deterministic) timeout", "maximum number of heartbeats")),
        ("unsolved_goals", ("unsolved goals", "unsolved goal")),
    )
    for category, needles in patterns:
        if any(needle in lower for needle in needles):
            categories.append(category)
    if not categories:
        if any(needle in lower for needle in _INFRASTRUCTURE_NEEDLES):
            categories.append("infrastructure_error")
        elif any(needle in lower for needle in _FAILED_TACTIC_NEEDLES):
            categories.append("failed_tactic")
        else:
            categories.append("lean_error")
    return [
        StructuredLeanError(
            category,
            _first_error_message(output),
            action,
            output,
            recoverable=category not in ("import_error", "formalization_error", "infrastructure_error"),
        )
        for category in dict.fromkeys(categories)
    ]


def _first_error_message(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for index, line in enumerate(lines):
        if "error:" in line.lower():
            return "\n".join(lines[index:index + 6])[:1200]
    return "\n".join(lines[:6])[:1200]


def _extract_goals(output: str) -> Tuple[str, ...]:
    lines = output.replace("\r", "").split("\n")
    start = next((index for index, line in enumerate(lines) if "unsolved goal" in line.lower()), None)
    if start is None:
        return ()
    goal_lines: List[str] = []
    for line in lines[start + 1:]:
        if re.search(r"\berror:\b", line.lower()) and goal_lines:
            break
        stripped = line.strip()
        if not stripped:
            if goal_lines:
                goal_lines.append("")
            continue
        if stripped.startswith(("warning:", "info:")) and goal_lines:
            break
        goal_lines.append(stripped)
    material = "\n".join(goal_lines).strip()
    if not material:
        return ("unsolved goal",)
    chunks = re.split(r"\n(?=case\s|⊢)", material)
    return tuple(chunk.strip() for chunk in chunks if chunk.strip())


def _verifier_distance(goals: Sequence[str], errors: Sequence[StructuredLeanError]) -> float:
    weights = {
        "unsolved_goals": 1.0,
        "type_mismatch": 2.0,
        "unknown_identifier": 2.0,
        "metavariable_unsolved": 1.5,
        "syntax_error": 3.0,
        "failed_rewrite": 1.2,
        "missing_instance": 1.8,
        "timeout": 4.0,
        "unchanged_state": 1.0,
        "failed_tactic": 1.5,
        "lean_error": 2.0,
        "infrastructure_error": 3.0,
    }
    distance = float(len(goals))
    distance += sum(weights.get(error.category, 2.5) for error in errors)
    distance += 0.25 * sum(goal.count("?") for goal in goals)
    return distance


def _token_overlap(left: str, right: str) -> float:
    left_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_'.]*|[=+*/≤≥<>]", left.lower()))
    right_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_'.]*|[=+*/≤≥<>]", right.lower()))
    union = left_tokens | right_tokens
    return len(left_tokens & right_tokens) / len(union) if union else 0.0


def _used_lemmas(action: str, lemmas: Sequence[Mapping[str, Any]]) -> List[str]:
    return [str(item.get("id", "")) for item in lemmas if str(item.get("id", "")) and str(item.get("id", "")) in action]


_UNBRACKETED_RW = re.compile(r"^(rw|rwa|erw|rewrite)\s+(?!\[)(.+)$")


def _clean_action(action: str) -> str:
    cleaned = action.strip().strip("`").strip()
    cleaned = re.sub(r"^(?:\d+[.)]|[-*])\s*", "", cleaned)
    if cleaned in ("by", "begin", "end") or cleaned.startswith(("theorem ", "lemma ", "example ", "import ")):
        return ""
    cleaned = modernize_lean_syntax(cleaned)
    # Lean 3 `rw ← h` / `rw h` (83 parse errors in run 11882) -> Lean 4 `rw [← h]`.
    match = _UNBRACKETED_RW.match(cleaned)
    if match and "[" not in match.group(2):
        rest = match.group(2).strip()
        location = ""
        if " at " in rest:
            rest, _, where = rest.partition(" at ")
            location = f" at {where.strip()}"
        cleaned = f"{match.group(1)} [{rest.strip()}]{location}"
    return cleaned


def _extract_llm_actions(script: str) -> List[str]:
    actions = []
    for line in script.replace("```lean", "").replace("```", "").splitlines():
        cleaned = _clean_action(line)
        if cleaned and not FORBIDDEN_PROOF_TOKENS.search(cleaned):
            actions.append(cleaned)
    return actions[:4]


def _pareto_front(states: Sequence[SearchState]) -> List[SearchState]:
    if not states:
        return []
    vectors = [
        bounded_vector(state.score_vector, len(DPPS_OBJECTIVES))
        for state in states
    ]
    return [states[index] for index in pareto_front_indices(vectors, epsilon=1e-9)]


def _select_diverse_pareto_beam(states: Sequence[SearchState], beam_size: int) -> List[SearchState]:
    deduplicated: Dict[str, SearchState] = {}
    for state in states:
        previous = deduplicated.get(state.state_hash)
        if previous is None or (
            state.scalar_score,
            -state.total_cost,
            -len(state.actions),
            state.actions,
        ) > (
            previous.scalar_score,
            -previous.total_cost,
            -len(previous.actions),
            previous.actions,
        ):
            deduplicated[state.state_hash] = state
    unique = list(deduplicated.values())
    if not unique or beam_size <= 0:
        return []
    signatures = []
    for state in unique:
        tactic_heads = tuple(
            action.split()[0] for action in state.actions if action.split()
        )
        signatures.append((*tactic_heads, *state.used_lemma_ids))
    selected_indices = select_diverse_frontier_indices(
        [bounded_vector(state.score_vector, len(DPPS_OBJECTIVES)) for state in unique],
        beam_size,
        signatures,
        epsilon=1e-9,
    )
    return [unique[index] for index in selected_indices]
