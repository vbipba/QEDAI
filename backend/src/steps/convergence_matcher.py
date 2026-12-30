"""Verifier-guided convergence matching for QEDAI proof fragments.

The matcher performs bounded best-first assembly over the Proof Planner's
dependency DAG.  Every accepted seam is elaborated by Lean as part of the
entire assembled prefix; complete chains are compiled once here and then again
at the final QEDAI trust boundary.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
)

try:
    from .pareto_utils import bounded_vector, select_diverse_frontier_indices
except ImportError:  # pragma: no cover - standalone focused-test loading
    import importlib.util

    _utility_path = Path(__file__).with_name("pareto_utils.py")
    _utility_spec = importlib.util.spec_from_file_location("qedai_pareto_utils", _utility_path)
    if _utility_spec is None or _utility_spec.loader is None:
        raise
    _utility_module = importlib.util.module_from_spec(_utility_spec)
    _utility_spec.loader.exec_module(_utility_module)
    bounded_vector = _utility_module.bounded_vector
    select_diverse_frontier_indices = _utility_module.select_diverse_frontier_indices


try:
    from .lean_text import detach_declaration_prefix, normalize_diagnostics
except ImportError:  # pragma: no cover - standalone focused-test loading
    import importlib.util

    _lean_text_spec = importlib.util.spec_from_file_location(
        "qedai_convergence_lean_text", Path(__file__).with_name("lean_text.py")
    )
    if _lean_text_spec is None or _lean_text_spec.loader is None:
        raise
    _lean_text_module = importlib.util.module_from_spec(_lean_text_spec)
    _lean_text_spec.loader.exec_module(_lean_text_module)
    detach_declaration_prefix = _lean_text_module.detach_declaration_prefix
    normalize_diagnostics = _lean_text_module.normalize_diagnostics

FORBIDDEN_PROOF_TOKENS = re.compile(
    r"\b(sorry|sorryAx|admit|axiom|unsafe|native_decide)\b", re.IGNORECASE
)


def _executable_text(text: str) -> str:
    """``text`` with comments and string literals blanked, for the forbidden-token
    scan: a docstring that mentions an axiom is not an axiom."""

    output: List[str] = []
    index, depth, length = 0, 0, len(text)
    while index < length:
        char = text[index]
        pair = text[index:index + 2]
        if depth:
            if pair == "/-":
                depth += 1
                index += 2
            elif pair == "-/":
                depth -= 1
                index += 2
            else:
                output.append("\n" if char == "\n" else " ")
                index += 1
            continue
        if pair == "/-":
            depth = 1
            index += 2
            continue
        if pair == "--":
            end = text.find("\n", index)
            index = length if end < 0 else end
            continue
        if char == '"':
            end = index + 1
            while end < length and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            index = end + 1
            output.append(" ")
            continue
        output.append(char)
        index += 1
    return "".join(output)
GLOBAL_OBJECTIVE_COUNT = 9
LEAN_DECLARATION_PREFIX = re.compile(
    r"^(?:(?:@\[[^\n]*\]|private|protected|noncomputable)\s*)*"
    r"(?:theorem|lemma|example)\b"
)


def _clip(value: float) -> float:
    value = float(value)
    return min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0


def _stable_hash(text: str) -> str:
    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class AssemblyVerification:
    accepted: bool
    closed: bool
    state_hash: str
    unresolved_goals: int
    errors: Tuple[str, ...] = ()
    output: str = ""
    elapsed: float = 0.0
    timed_out: bool = False


class AssemblyVerifier(Protocol):
    async def verify(self, lean_code: str, require_closed: bool) -> AssemblyVerification: ...


class AssemblyBuilder(Protocol):
    """Writes the Lean source for a partial or complete selection of subgoal proofs.

    The matcher's own builder writes ``have qedai_sg_k`` lines into the root
    theorem (the Proof Planner's representation).  Sketch-and-prove supplies a
    builder that fills the gaps of a Lean-checked sketch instead; the beam
    search, the verification budget and the objective vectors stay the same.
    ``candidates`` is the matcher's prepared mapping, so the chosen proof of a
    subgoal is ``candidates[subgoal_id][selection[subgoal_id]]``.
    """

    def prefix(
        self, order: Sequence[int], selection: Mapping[int, int], candidates: Mapping[int, Sequence[Any]]
    ) -> str: ...

    def complete(
        self, order: Sequence[int], selection: Mapping[int, int], candidates: Mapping[int, Sequence[Any]]
    ) -> List[str]: ...


class SubprocessAssemblyVerifier:
    """Fresh-process Lean verifier that accepts only clean unsolved-goal prefixes."""

    def __init__(
        self,
        workspace_dir: Optional[str] = None,
        timeout_seconds: float = 30.0,
        lean_command: Optional[Sequence[str]] = None,
        temp_dir: Optional[str] = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir or os.getcwd()).resolve()
        self.timeout_seconds = max(0.1, float(timeout_seconds))
        self.lean_command = list(lean_command) if lean_command else self._detect_command()
        self.temp_dir = (
            Path(temp_dir).resolve()
            if temp_dir
            else self.workspace_dir / ".qedai_convergence_tmp"
        )

    def _detect_command(self) -> List[str]:
        has_lake_project = any(
            (self.workspace_dir / filename).is_file()
            for filename in ("lakefile.lean", "lakefile.toml")
        )
        return ["lake", "env", "lean"] if has_lake_project else ["lean"]

    async def verify(self, lean_code: str, require_closed: bool) -> AssemblyVerification:
        started = time.perf_counter()
        if FORBIDDEN_PROOF_TOKENS.search(_executable_text(lean_code)):
            return AssemblyVerification(
                False,
                False,
                "",
                0,
                ("forbidden_proof_token",),
                elapsed=time.perf_counter() - started,
            )

        try:
            returncode, output, timed_out = await self._run_lean(lean_code)
            if timed_out:
                return AssemblyVerification(
                    False,
                    False,
                    "",
                    0,
                    ("timeout",),
                    output,
                    time.perf_counter() - started,
                    True,
                )

            errors = _classify_lean_output(output)
            closed = returncode == 0 and not errors
            only_unsolved = bool(errors) and set(errors) == {"unsolved_goals"}
            accepted = closed if require_closed else closed or only_unsolved
            unresolved = _count_unsolved_goals(output) if only_unsolved else 0
            state_material = "CLOSED" if closed else _canonical_state_material(output)
            return AssemblyVerification(
                accepted=accepted,
                closed=closed,
                state_hash=_stable_hash(state_material),
                unresolved_goals=unresolved,
                errors=tuple(errors),
                output=output,
                elapsed=time.perf_counter() - started,
            )
        except OSError as exc:
            return AssemblyVerification(
                False,
                False,
                "",
                0,
                ("infrastructure_error",),
                str(exc),
                time.perf_counter() - started,
            )

    async def _run_lean(self, lean_code: str) -> Tuple[int, str, bool]:
        """Compile ``lean_code`` in a fresh Lean process: (returncode, output, timed_out)."""

        self.temp_dir.mkdir(parents=True, exist_ok=True)
        descriptor, filename = tempfile.mkstemp(
            prefix="qedai_convergence_", suffix=".lean", dir=str(self.temp_dir)
        )
        os.close(descriptor)
        path = Path(filename)
        try:
            path.write_text(lean_code, encoding="utf-8")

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
            output = (stdout + b"\n" + stderr).decode("utf-8", errors="replace")
            return returncode, output, timed_out
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


class ReplAssemblyVerifier(SubprocessAssemblyVerifier):
    """Assembly verifier backed by a persistent Lean REPL pool.

    Acceptance rules are those of :class:`SubprocessAssemblyVerifier`; only
    the transport differs, so clean-prefix semantics are unchanged.
    """

    def __init__(self, pool: Any, timeout_seconds: float = 30.0, workspace_dir: Optional[str] = None) -> None:
        super().__init__(
            workspace_dir=workspace_dir,
            timeout_seconds=timeout_seconds,
            lean_command=["lean-repl"],
        )
        self.pool = pool

    async def _run_lean(self, lean_code: str) -> Tuple[int, str, bool]:
        check = await self.pool.check(lean_code, timeout=self.timeout_seconds)
        return check.returncode, check.output, check.timed_out


@dataclass(frozen=True)
class SubgoalSpec:
    subgoal_id: int
    formal_statement: str
    natural_language_statement: str = ""
    dependencies: Tuple[int, ...] = ()
    hypotheses: Tuple[str, ...] = ()


@dataclass(frozen=True)
class LeanRootProgram:
    declaration: str
    prelude: str = ""
    postlude: str = ""


@dataclass(frozen=True)
class PartialScaffold:
    """The root proof with verified ``have`` islands and ``sorry`` holes.

    ``code`` is complete Lean source (imports, prelude, declaration, body).
    ``proved_ids`` are the subgoals whose best verified candidate was written
    in; ``hole_ids`` are the subgoals left as ``sorry``.  The final goal is
    always a hole: closing it is the completer's job.
    """

    code: str
    proved_ids: Tuple[int, ...]
    hole_ids: Tuple[int, ...]
    order: Tuple[int, ...]


@dataclass
class ProofChain:
    chain_id: int
    subgoal_proof_indices: Dict[int, int]
    complete_proof: str
    proof_length: int
    estimated_success_likelihood: float
    composition_time: float
    subgoal_count: int = 0
    avg_candidate_confidence: float = 0.0
    objective_vector: Tuple[float, ...] = ()
    prefix_verified: bool = False
    full_verified: bool = False
    lean_state_hash: str = ""
    verification_calls: int = 0
    unresolved_goals: int = 0
    repair_distance: float = 0.0
    import_cost: float = 0.0
    repeated_error_penalty: float = 0.0
    tactic_signature: Tuple[str, ...] = ()
    structured_failures: List[str] = field(default_factory=list)


@dataclass
class ConvergenceResult:
    proof_chains: List[ProofChain]
    total_chains_generated: int
    total_combinations_explored: int
    avg_chain_length: float = 0.0
    matching_time: float = 0.0
    prefix_verification_calls: int = 0
    full_verification_calls: int = 0
    pruned_prefixes: int = 0
    budget_exhausted: bool = False
    structured_failures: List[str] = field(default_factory=list)
    success: bool = True
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    # The candidates after filtering and ordering: what a chain's
    # ``subgoal_proof_indices`` refer to.
    prepared_candidates: Dict[int, List[Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class _AssemblyState:
    selections: Tuple[Tuple[int, int], ...]
    order: Tuple[int, ...]
    state_hash: str
    objective_vector: Tuple[float, ...]
    verification_cost: float
    unresolved_goals: int

    @property
    def selection_map(self) -> Dict[int, int]:
        return dict(self.selections)


class ConvergenceMatcher:
    """Dependency-aware, Pareto best-first proof-fragment assembler."""

    def __init__(
        self,
        max_chains_to_generate: int = 10,
        beam_size: int = 12,
        max_verification_calls: int = 128,
        max_candidates_per_subgoal: int = 4,
        max_parallel_verifications: int = 4,
        verifier: Optional[AssemblyVerifier] = None,
        pareto_epsilon: float = 1e-9,
    ) -> None:
        self.max_chains_to_generate = max(1, int(max_chains_to_generate))
        self.beam_size = max(1, int(beam_size))
        self.max_verification_calls = max(1, int(max_verification_calls))
        self.max_candidates_per_subgoal = max(1, int(max_candidates_per_subgoal))
        self.max_parallel_verifications = max(1, int(max_parallel_verifications))
        self.verifier = verifier or SubprocessAssemblyVerifier()
        self.pareto_epsilon = float(pareto_epsilon)
        if not math.isfinite(self.pareto_epsilon) or self.pareto_epsilon < 0.0:
            raise ValueError("Pareto epsilon must be finite and non-negative")
        self.logger = logging.getLogger(__name__)

    async def match_and_stitch(
        self,
        root_theorem_formal_statement: str,
        subgoal_candidates: Dict[int, List[Any]],
        required_imports: List[str],
        subgoal_specs: Optional[
            Union[Mapping[int, Mapping[str, Any]], Sequence[Mapping[str, Any]]]
        ] = None,
        builder: Optional[AssemblyBuilder] = None,
        beam_size: Optional[int] = None,
        max_verification_calls: Optional[int] = None,
        max_chains_to_generate: Optional[int] = None,
    ) -> ConvergenceResult:
        """Assemble complete proofs from verified subgoal proofs, best first.

        ``builder`` replaces the matcher's own Lean writer (sketch-and-prove
        fills a Lean-checked sketch); the three limits override the instance's
        for this call, so a caller with a small time budget can run a narrow
        search.
        """

        started = time.time()
        beam_width = self.beam_size if beam_size is None else max(1, int(beam_size))
        call_budget = (
            self.max_verification_calls if max_verification_calls is None else max(1, int(max_verification_calls))
        )
        chain_limit = (
            self.max_chains_to_generate if max_chains_to_generate is None else max(1, int(max_chains_to_generate))
        )
        if not subgoal_candidates:
            return ConvergenceResult(
                [], 0, 0, success=False, error_message="No subgoal candidates provided"
            )

        failures: List[str] = []
        try:
            candidates = self._prepare_candidates(subgoal_candidates)
            specs = self._build_specs(candidates, subgoal_specs)
            self._validate_dependency_graph(specs)
            root_program = None if builder is not None else _normalize_root_program(root_theorem_formal_statement)
            imports = _normalize_imports(required_imports)
        except (TypeError, ValueError) as exc:
            return ConvergenceResult(
                [],
                0,
                0,
                matching_time=time.time() - started,
                success=False,
                error_message=str(exc),
            )

        initial = _AssemblyState((), (), "initial", (0.0,) * GLOBAL_OBJECTIVE_COUNT, 0.0, len(specs))
        beam = [initial]
        chains: List[ProofChain] = []
        seen_complete_proofs: Set[str] = set()
        visited: Set[Tuple[FrozenSet[Tuple[int, int]], str]] = set()
        prefix_calls = 0
        full_calls = 0
        explored = 0
        pruned = 0
        budget_exhausted = False

        for _depth in range(len(specs)):
            requests: List[Tuple[_AssemblyState, int, int, str]] = []
            for state in beam:
                selected_ids = set(state.selection_map)
                ready = [
                    subgoal_id
                    for subgoal_id, spec in sorted(specs.items())
                    if subgoal_id not in selected_ids
                    and set(spec.dependencies).issubset(selected_ids)
                ]
                # A canonical topological choice prevents factorial duplication
                # of equivalent independent-subgoal orderings. If independent
                # subgoals require one another, the Planner must expose that seam
                # as a dependency instead of relying on incidental search order.
                if ready:
                    subgoal_id = ready[0]
                    for candidate_index in range(len(candidates[subgoal_id])):
                        selection = dict(state.selection_map)
                        selection[subgoal_id] = candidate_index
                        order = state.order + (subgoal_id,)
                        code = (
                            builder.prefix(order, selection, candidates)
                            if builder is not None
                            else self._build_prefix_code(root_program, imports, order, selection, specs, candidates)
                        )
                        requests.append((state, subgoal_id, candidate_index, code))

            remaining = call_budget - prefix_calls - full_calls
            # Keep one call for the mandatory clean full reconstruction. A
            # prefix is useful evidence, but it must never consume the final
            # opportunity to establish a closed theorem.
            prefix_allowance = remaining - 1
            if prefix_allowance <= 0:
                budget_exhausted = True
                break
            requests.sort(
                key=lambda item: (
                    -self._candidate_quality(candidates[item[1]][item[2]]),
                    item[1],
                    item[2],
                )
            )
            requests = requests[:prefix_allowance]
            if not requests:
                break

            verifications = await self._verify_many(
                [request[3] for request in requests], require_closed=False
            )
            prefix_calls += len(verifications)
            explored += len(verifications)
            next_states: List[_AssemblyState] = []

            for request, verification in zip(requests, verifications):
                parent, subgoal_id, candidate_index, _code = request
                selection = dict(parent.selection_map)
                selection[subgoal_id] = candidate_index
                order = parent.order + (subgoal_id,)
                if not verification.accepted:
                    pruned += 1
                    failures.extend(
                        f"subgoal {subgoal_id}: {category}"
                        for category in (verification.errors or ("prefix_rejected",))
                    )
                    continue

                vector = self._assembly_objectives(
                    selection,
                    candidates,
                    completed=len(selection),
                    total=len(specs),
                    unresolved=verification.unresolved_goals,
                    imports=imports,
                )
                state = _AssemblyState(
                    tuple(sorted(selection.items())),
                    order,
                    verification.state_hash,
                    vector,
                    parent.verification_cost + verification.elapsed,
                    verification.unresolved_goals,
                )
                visit_key = (frozenset(state.selections), state.state_hash)
                if visit_key in visited:
                    continue
                visited.add(visit_key)

                if len(selection) == len(specs):
                    full_codes = (
                        builder.complete(order, selection, candidates)
                        if builder is not None
                        else self._build_complete_code_variants(root_program, imports, order, selection, specs, candidates)
                    )
                    full_attempts_for_state = 0
                    for complete_code in full_codes:
                        if prefix_calls + full_calls >= call_budget:
                            budget_exhausted = True
                            break
                        full_verification = await self._safe_verify(
                            complete_code, require_closed=True
                        )
                        full_attempts_for_state += 1
                        full_calls += 1
                        if not (full_verification.accepted and full_verification.closed):
                            failures.extend(full_verification.errors or ("full_proof_rejected",))
                            continue
                        proof_hash = _stable_hash(complete_code)
                        if proof_hash in seen_complete_proofs:
                            break
                        seen_complete_proofs.add(proof_hash)
                        chain = self._make_chain(
                            len(chains),
                            selection,
                            complete_code,
                            state,
                            candidates,
                            imports,
                            full_verification,
                            started,
                            len(order) + full_attempts_for_state,
                        )
                        chains.append(chain)
                        break
                    if len(chains) >= chain_limit:
                        break
                else:
                    next_states.append(state)

            if len(chains) >= chain_limit or budget_exhausted:
                break
            beam = self._select_assembly_beam(next_states, candidates, beam_width)
            if not beam:
                break

        chains.sort(
            key=lambda chain: (
                -sum(chain.objective_vector) / max(1, len(chain.objective_vector)),
                chain.verification_calls,
                chain.proof_length,
                chain.chain_id,
            )
        )
        for chain_id, chain in enumerate(chains):
            chain.chain_id = chain_id
        average_length = (
            sum(chain.proof_length for chain in chains) / len(chains) if chains else 0.0
        )
        warnings = []
        if budget_exhausted:
            warnings.append("Convergence verification budget exhausted")
        if not chains:
            warnings.append("No Lean-verified complete proof chains generated")
        return ConvergenceResult(
            proof_chains=chains,
            total_chains_generated=len(chains),
            total_combinations_explored=explored,
            avg_chain_length=average_length,
            matching_time=time.time() - started,
            prefix_verification_calls=prefix_calls,
            full_verification_calls=full_calls,
            pruned_prefixes=pruned,
            budget_exhausted=budget_exhausted,
            structured_failures=failures[-64:],
            success=bool(chains),
            error_message=None if chains else "No complete chain passed Lean convergence checks",
            warnings=warnings,
            prepared_candidates=candidates,
        )

    async def _verify_many(
        self,
        codes: Sequence[str],
        require_closed: bool,
    ) -> List[AssemblyVerification]:
        semaphore = asyncio.Semaphore(self.max_parallel_verifications)

        async def verify_one(code: str) -> AssemblyVerification:
            async with semaphore:
                return await self._safe_verify(code, require_closed)

        return list(await asyncio.gather(*(verify_one(code) for code in codes)))

    async def _safe_verify(
        self,
        code: str,
        require_closed: bool,
    ) -> AssemblyVerification:
        started = time.perf_counter()
        try:
            return await self.verifier.verify(code, require_closed)
        except Exception as exc:  # verifier infrastructure is outside the search trust boundary
            self.logger.exception("Convergence verifier failed")
            return AssemblyVerification(
                accepted=False,
                closed=False,
                state_hash="",
                unresolved_goals=0,
                errors=("infrastructure_error",),
                output=str(exc),
                elapsed=time.perf_counter() - started,
            )

    def _prepare_candidates(
        self, subgoal_candidates: Mapping[int, Sequence[Any]]
    ) -> Dict[int, List[Any]]:
        prepared: Dict[int, List[Any]] = {}
        for raw_id, raw_candidates in subgoal_candidates.items():
            subgoal_id = int(raw_id)
            valid = [
                candidate
                for candidate in raw_candidates
                if getattr(candidate, "verified", True)
                and _candidate_tactics(candidate)
                and not any(
                    FORBIDDEN_PROOF_TOKENS.search(tactic)
                    for tactic in _candidate_tactics(candidate)
                )
            ]
            valid.sort(key=self._candidate_quality, reverse=True)
            prepared[subgoal_id] = valid[: self.max_candidates_per_subgoal]
            if not prepared[subgoal_id]:
                raise ValueError(f"Subgoal {subgoal_id} has no safe verified candidates")
        return prepared

    def _build_specs(
        self,
        candidates: Mapping[int, Sequence[Any]],
        supplied: Optional[
            Union[Mapping[int, Mapping[str, Any]], Sequence[Mapping[str, Any]]]
        ],
    ) -> Dict[int, SubgoalSpec]:
        if supplied is None:
            supplied_map: Dict[int, Mapping[str, Any]] = {}
        elif isinstance(supplied, Mapping):
            supplied_map = {int(key): value for key, value in supplied.items()}
        else:
            supplied_map = {
                int(item.get("subgoal_id", item.get("id", index))): item
                for index, item in enumerate(supplied)
            }

        specs: Dict[int, SubgoalSpec] = {}
        for subgoal_id, choices in candidates.items():
            raw = supplied_map.get(subgoal_id, {})
            first = choices[0]
            formal = str(
                raw.get("formal_statement")
                or raw.get("statement")
                or getattr(first, "formal_statement", "")
            ).strip()
            if not formal:
                raise ValueError(f"Missing formal statement for subgoal {subgoal_id}")
            dependencies = raw.get("dependencies", getattr(first, "dependencies", ()))
            specs[subgoal_id] = SubgoalSpec(
                subgoal_id=subgoal_id,
                formal_statement=formal,
                natural_language_statement=str(
                    raw.get("natural_language_statement")
                    or raw.get("natural_language")
                    or getattr(first, "natural_language_statement", "")
                ),
                dependencies=tuple(dict.fromkeys(int(item) for item in dependencies or ())),
                hypotheses=tuple(str(item) for item in raw.get("hypotheses", getattr(first, "hypotheses", ())) or ()),
            )
        return specs

    @staticmethod
    def _validate_dependency_graph(specs: Mapping[int, SubgoalSpec]) -> None:
        ids = set(specs)
        for subgoal_id, spec in specs.items():
            unknown = set(spec.dependencies) - ids
            if unknown:
                raise ValueError(
                    f"Subgoal {subgoal_id} has unknown dependencies: {sorted(unknown)}"
                )
            if subgoal_id in spec.dependencies:
                raise ValueError(f"Subgoal {subgoal_id} depends on itself")

        indegree = {subgoal_id: len(spec.dependencies) for subgoal_id, spec in specs.items()}
        dependents: Dict[int, List[int]] = {subgoal_id: [] for subgoal_id in specs}
        for subgoal_id, spec in specs.items():
            for dependency in spec.dependencies:
                dependents[dependency].append(subgoal_id)
        ready = [subgoal_id for subgoal_id, degree in indegree.items() if degree == 0]
        visited = 0
        while ready:
            current = ready.pop()
            visited += 1
            for dependent in dependents[current]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    ready.append(dependent)
        if visited != len(specs):
            raise ValueError("Proof Planner dependency graph contains a cycle")

    @staticmethod
    def _candidate_quality(candidate: Any) -> float:
        vector = tuple(getattr(candidate, "score_vector", ()) or ())
        if vector and all(math.isfinite(float(value)) for value in vector):
            return sum(_clip(value) for value in vector) / len(vector)
        return _clip(getattr(candidate, "confidence_score", 0.0))

    def _build_prefix_code(
        self,
        root_program: LeanRootProgram,
        imports: Sequence[str],
        order: Sequence[int],
        selection: Mapping[int, int],
        specs: Mapping[int, SubgoalSpec],
        candidates: Mapping[int, Sequence[Any]],
    ) -> str:
        body = self._have_lines(order, selection, specs, candidates)
        body.append("  skip")
        return _assemble_code(root_program, imports, body)

    def _build_complete_code_variants(
        self,
        root_program: LeanRootProgram,
        imports: Sequence[str],
        order: Sequence[int],
        selection: Mapping[int, int],
        specs: Mapping[int, SubgoalSpec],
        candidates: Mapping[int, Sequence[Any]],
    ) -> List[str]:
        base = self._have_lines(order, selection, specs, candidates)
        root_goal = _extract_goal_type(root_program.declaration)
        dependents = {dependency for spec in specs.values() for dependency in spec.dependencies}
        sinks = [subgoal_id for subgoal_id in order if subgoal_id not in dependents]
        matching = [
            subgoal_id
            for subgoal_id in reversed(order)
            if _normalize_type(_extract_goal_type(specs[subgoal_id].formal_statement))
            == _normalize_type(root_goal)
        ]
        finalizers: List[List[str]] = [
            [f"exact qedai_sg_{subgoal_id}"] for subgoal_id in matching
        ]
        finalizers.extend([f"exact qedai_sg_{subgoal_id}"] for subgoal_id in reversed(sinks))
        finalizers.append(["assumption"])
        for subgoal_id in reversed(matching or sinks):
            finalizers.append(_candidate_tactics(candidates[subgoal_id][selection[subgoal_id]]))

        output: List[str] = []
        seen = set()
        for finalizer in finalizers:
            lines = [*base, *(f"  {line}" for line in finalizer)]
            code = _assemble_code(root_program, imports, lines)
            fingerprint = _stable_hash(code)
            if fingerprint not in seen:
                seen.add(fingerprint)
                output.append(code)
        return output

    @staticmethod
    def _have_lines(
        order: Sequence[int],
        selection: Mapping[int, int],
        specs: Mapping[int, SubgoalSpec],
        candidates: Mapping[int, Sequence[Any]],
    ) -> List[str]:
        lines: List[str] = []
        for subgoal_id in order:
            goal_type = _extract_goal_type(specs[subgoal_id].formal_statement)
            candidate = candidates[subgoal_id][selection[subgoal_id]]
            lines.append(f"  have qedai_sg_{subgoal_id} : {goal_type} := by")
            lines.extend(f"    {tactic}" for tactic in _candidate_tactics(candidate))
        return lines

    def _assembly_objectives(
        self,
        selection: Mapping[int, int],
        candidates: Mapping[int, Sequence[Any]],
        completed: int,
        total: int,
        unresolved: int,
        imports: Sequence[str],
    ) -> Tuple[float, ...]:
        selected = [candidates[subgoal_id][index] for subgoal_id, index in selection.items()]
        semantic = _candidate_component(selected, 1, "semantic_faithfulness", 0.5)
        lemma = _candidate_component(selected, 3, "lemma_relevance", 0.5)
        reliability = _candidate_component(selected, 4, "tactic_reliability", 0.5)
        repairability = _candidate_component(selected, 6, "repairability", 0.5)
        tactic_count = sum(len(_candidate_tactics(candidate)) for candidate in selected)
        simplicity = 1.0 / (1.0 + tactic_count / max(1.0, 4.0 * completed))
        progress = completed / max(1, total)
        unresolved_score = 1.0 / (1.0 + max(unresolved, total - completed))
        import_score = 1.0 / (1.0 + len(imports))
        signatures = [_candidate_signature(candidate) for candidate in selected]
        diversity = len(set(signatures)) / max(1, len(signatures))
        return bounded_vector(
            (
                progress,
                semantic,
                lemma,
                simplicity,
                reliability,
                unresolved_score,
                repairability,
                import_score,
                diversity,
            ),
            GLOBAL_OBJECTIVE_COUNT,
        )

    def _select_assembly_beam(
        self,
        states: Sequence[_AssemblyState],
        candidates: Mapping[int, Sequence[Any]],
        beam_width: Optional[int] = None,
    ) -> List[_AssemblyState]:
        width = self.beam_size if beam_width is None else max(1, int(beam_width))
        deduplicated: Dict[
            Tuple[FrozenSet[Tuple[int, int]], str], _AssemblyState
        ] = {}
        for state in states:
            key = (frozenset(state.selections), state.state_hash)
            previous = deduplicated.get(key)
            if previous is None or (
                sum(state.objective_vector), -state.verification_cost, state.order
            ) > (
                sum(previous.objective_vector), -previous.verification_cost, previous.order
            ):
                deduplicated[key] = state
        unique = list(deduplicated.values())
        signatures = [
            tuple(
                _candidate_signature(candidates[subgoal_id][candidate_index])
                for subgoal_id, candidate_index in state.selections
            )
            for state in unique
        ]
        selected = select_diverse_frontier_indices(
            [state.objective_vector for state in unique],
            width,
            signatures,
            self.pareto_epsilon,
        )
        return [unique[index] for index in selected]

    def _make_chain(
        self,
        chain_id: int,
        selection: Mapping[int, int],
        complete_code: str,
        state: _AssemblyState,
        candidates: Mapping[int, Sequence[Any]],
        imports: Sequence[str],
        verification: AssemblyVerification,
        started: float,
        verification_calls: int,
    ) -> ProofChain:
        selected = [candidates[subgoal_id][index] for subgoal_id, index in selection.items()]
        confidences = [_clip(getattr(candidate, "confidence_score", 0.0)) for candidate in selected]
        positive = [max(1e-9, confidence) for confidence in confidences]
        likelihood = math.prod(positive) ** (1.0 / len(positive)) if positive else 0.0
        repair_distance = sum(
            max(0.0, float(getattr(candidate, "repair_distance", 1.0 - _candidate_value(candidate, 6, 0.5))))
            for candidate in selected
        )
        repeated_penalty = sum(
            max(0.0, float(getattr(candidate, "repeated_error_penalty", 0.0)))
            for candidate in selected
        )
        signature = tuple(sorted({_candidate_signature(candidate) for candidate in selected}))
        vector = self._assembly_objectives(
            selection,
            candidates,
            completed=len(selection),
            total=len(selection),
            unresolved=0,
            imports=imports,
        )
        return ProofChain(
            chain_id=chain_id,
            subgoal_proof_indices=dict(selection),
            complete_proof=complete_code,
            proof_length=len([line for line in complete_code.splitlines() if line.strip()]),
            estimated_success_likelihood=_clip(likelihood),
            composition_time=time.time() - started,
            subgoal_count=len(selection),
            avg_candidate_confidence=sum(confidences) / len(confidences) if confidences else 0.0,
            objective_vector=vector,
            prefix_verified=True,
            full_verified=True,
            lean_state_hash=verification.state_hash,
            verification_calls=verification_calls,
            unresolved_goals=0,
            repair_distance=repair_distance,
            import_cost=float(len(imports)),
            repeated_error_penalty=repeated_penalty,
            tactic_signature=signature,
        )


def _candidate_tactics(candidate: Any) -> List[str]:
    tactics = getattr(candidate, "tactics", None)
    if tactics is None:
        tactics = str(getattr(candidate, "proof_script", "")).splitlines()
    output = []
    for tactic in tactics or ():
        for line in str(tactic).splitlines():
            cleaned = line.strip().strip("`")
            if cleaned and cleaned not in ("by", "begin", "end"):
                output.append(cleaned)
    return output


def _candidate_value(candidate: Any, vector_index: int, default: float) -> float:
    vector = tuple(getattr(candidate, "score_vector", ()) or ())
    if vector_index < len(vector):
        return _clip(vector[vector_index])
    return _clip(default)


def _candidate_component(
    candidates: Sequence[Any],
    vector_index: int,
    attribute: str,
    default: float,
) -> float:
    if not candidates:
        return 0.0
    values = [
        _candidate_value(
            candidate,
            vector_index,
            getattr(candidate, attribute, default),
        )
        for candidate in candidates
    ]
    return sum(values) / len(values)


def _candidate_signature(candidate: Any) -> str:
    heads = [tactic.split()[0] for tactic in _candidate_tactics(candidate) if tactic.split()]
    used = [str(item) for item in getattr(candidate, "used_lemma_indices", ())]
    return "|".join((*heads, *used)) or "empty"


def _normalize_imports(imports: Iterable[str]) -> List[str]:
    output = []
    for item in imports or ():
        cleaned = str(item).strip()
        if cleaned.startswith("import "):
            cleaned = cleaned[7:].strip()
        if not cleaned:
            continue
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_'.]*", cleaned):
            raise ValueError(f"Invalid Lean import module: {item!r}")
        output.append(cleaned)
    return list(dict.fromkeys(output))


def _normalize_declaration(formal: str) -> str:
    text = str(formal).replace("```lean4", "").replace("```lean", "").replace("```", "").strip()
    text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("import ")).strip()
    text = re.split(r"\s*:=\s*by\b", text, maxsplit=1)[0].strip()
    if LEAN_DECLARATION_PREFIX.match(text):
        return text
    if not text:
        raise ValueError("Root theorem formal statement is empty")
    return f"theorem qedai_converged_root : {text}"


def _normalize_root_program(formal: str) -> LeanRootProgram:
    text = (
        str(formal)
        .replace("```lean4", "")
        .replace("```lean", "")
        .replace("```", "")
        .strip()
    )
    text = "\n".join(
        line for line in text.splitlines() if not line.strip().startswith("import ")
    ).strip()
    if not text:
        raise ValueError("Root theorem formal statement is empty")

    declaration_pattern = re.compile(
        r"(?m)^[ \t]*(?:(?:@\[[^\n]*\]|private|protected|noncomputable)[ \t]*)*"
        r"(?:theorem|lemma|example)\b"
    )
    matches = list(declaration_pattern.finditer(text))
    if not matches:
        if re.match(
            r"^(?:namespace|section|structure|class|def|abbrev|inductive|variable|open)\b",
            text,
        ):
            raise ValueError("Root Lean program contains no theorem, lemma, or example")
        return LeanRootProgram(_normalize_declaration(text))

    root_start = matches[-1].start()
    prelude = text[:root_start].strip()
    root_tail = text[root_start:].strip()
    by_markers = list(re.finditer(r"\s*:=\s*by\b", root_tail))
    assignment_markers = list(re.finditer(r"\s*:=", root_tail))
    proof_marker = (
        by_markers[0]
        if by_markers
        else assignment_markers[-1]
        if assignment_markers
        else None
    )
    if proof_marker is None:
        declaration = root_tail
        postlude = ""
    else:
        declaration = root_tail[: proof_marker.start()].strip()
        proof_suffix = root_tail[proof_marker.end() :]
        postlude = "\n".join(
            line.strip()
            for line in proof_suffix.splitlines()
            if re.fullmatch(r"end(?:\s+[A-Za-z_][A-Za-z0-9_'.]*)?", line.strip())
        )

    declaration = _normalize_declaration(declaration)
    return LeanRootProgram(declaration, prelude, postlude)


def root_prelude(formal: str) -> str:
    """The commands between the imports and the root theorem, or "" if none.

    DPPS puts this in front of every subgoal check so that definitions the
    statement relies on (ProofBench problems define most of theirs) resolve.
    The root theorem's own docstring and attributes are dropped and its
    ``open … in`` combinators kept (see ``lean_text``): 115 of 116 ProofBench
    problems end their prelude with a docstring, and a docstring followed by
    DPPS's ``set_option autoImplicit false in`` does not parse.
    """

    try:
        prelude = _normalize_root_program(formal).prelude
    except ValueError:
        return ""
    return detach_declaration_prefix(prelude)


def _extract_goal_type(formal: str) -> str:
    text = _normalize_declaration(formal)
    if not LEAN_DECLARATION_PREFIX.match(text):
        return text
    opening = {"(": ")", "[": "]", "{": "}"}
    closing = set(opening.values())
    stack: List[str] = []
    for index, character in enumerate(text):
        if character in opening:
            stack.append(opening[character])
        elif character in closing:
            if stack and stack[-1] == character:
                stack.pop()
        elif character == ":" and not stack:
            goal = text[index + 1 :].strip()
            if goal:
                return goal
    raise ValueError(f"Could not extract proposition from declaration: {formal!r}")


def _normalize_type(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _assemble_code(
    root_program: LeanRootProgram,
    imports: Sequence[str],
    body_lines: Sequence[str],
) -> str:
    import_block = "\n".join(f"import {item}" for item in imports)
    prefix = f"{import_block}\n\n" if import_block else ""
    prelude = f"{root_program.prelude}\n\n" if root_program.prelude else ""
    postlude = f"\n{root_program.postlude}" if root_program.postlude else ""
    return (
        f"{prefix}{prelude}{root_program.declaration} := by\n"
        + "\n".join(body_lines)
        + postlude
        + "\n"
    )


def _topological_order(specs: Mapping[int, SubgoalSpec]) -> List[int]:
    """Dependencies first; ties broken by subgoal id for a stable layout."""

    indegree = {subgoal_id: len(spec.dependencies) for subgoal_id, spec in specs.items()}
    dependents: Dict[int, List[int]] = {subgoal_id: [] for subgoal_id in specs}
    for subgoal_id, spec in specs.items():
        for dependency in spec.dependencies:
            dependents[dependency].append(subgoal_id)
    ready = sorted(subgoal_id for subgoal_id, degree in indegree.items() if degree == 0)
    order: List[int] = []
    while ready:
        current = ready.pop(0)
        order.append(current)
        for dependent in sorted(dependents[current]):
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
        ready.sort()
    return order


def _specs_from_plan(
    subgoal_specs: Union[Mapping[int, Mapping[str, Any]], Sequence[Mapping[str, Any]]],
) -> Dict[int, SubgoalSpec]:
    if isinstance(subgoal_specs, Mapping):
        items = {int(key): value for key, value in subgoal_specs.items()}
    else:
        items = {
            int(item.get("subgoal_id", item.get("id", index))): item
            for index, item in enumerate(subgoal_specs)
        }
    specs: Dict[int, SubgoalSpec] = {}
    for subgoal_id, raw in items.items():
        formal = str(raw.get("formal_statement") or raw.get("statement") or "").strip()
        if not formal:
            continue
        specs[subgoal_id] = SubgoalSpec(
            subgoal_id=subgoal_id,
            formal_statement=formal,
            natural_language_statement=str(
                raw.get("natural_language_statement") or raw.get("natural_language") or ""
            ),
            dependencies=(),
            hypotheses=tuple(str(item) for item in raw.get("hypotheses", ()) or ()),
        )
    # Dependencies on subgoals that have no statement cannot be expressed as
    # ``have`` hypotheses, so they are dropped rather than failing the scaffold.
    for subgoal_id, raw in items.items():
        if subgoal_id not in specs:
            continue
        dependencies = tuple(
            dict.fromkeys(
                int(item)
                for item in (raw.get("dependencies") or ())
                if int(item) in specs and int(item) != subgoal_id
            )
        )
        specs[subgoal_id] = SubgoalSpec(
            subgoal_id=subgoal_id,
            formal_statement=specs[subgoal_id].formal_statement,
            natural_language_statement=specs[subgoal_id].natural_language_statement,
            dependencies=dependencies,
            hypotheses=specs[subgoal_id].hypotheses,
        )
    return specs


def build_partial_scaffold(
    root_theorem_formal_statement: str,
    subgoal_candidates: Mapping[int, Sequence[Any]],
    required_imports: Iterable[str],
    subgoal_specs: Union[Mapping[int, Mapping[str, Any]], Sequence[Mapping[str, Any]]],
) -> PartialScaffold:
    """Write the verified subgoal proofs into the root theorem, holes as ``sorry``.

    Raises ``ValueError`` when the root statement, a subgoal proposition or the
    dependency graph cannot be used; the caller treats that as "no scaffold".
    """

    root_program = _normalize_root_program(root_theorem_formal_statement)
    imports = _normalize_imports(required_imports)
    specs = _specs_from_plan(subgoal_specs)
    if not specs:
        raise ValueError("No planner subgoal carries a formal statement")
    ConvergenceMatcher._validate_dependency_graph(specs)
    order = _topological_order(specs)

    proved: Dict[int, Any] = {}
    for raw_id, raw_candidates in subgoal_candidates.items():
        subgoal_id = int(raw_id)
        if subgoal_id not in specs:
            continue
        valid = [
            candidate
            for candidate in raw_candidates
            if getattr(candidate, "verified", True)
            and _candidate_tactics(candidate)
            and not any(FORBIDDEN_PROOF_TOKENS.search(t) for t in _candidate_tactics(candidate))
        ]
        if valid:
            proved[subgoal_id] = max(valid, key=ConvergenceMatcher._candidate_quality)

    lines: List[str] = []
    for subgoal_id in order:
        goal_type = _extract_goal_type(specs[subgoal_id].formal_statement)
        lines.append(f"  have qedai_sg_{subgoal_id} : {goal_type} := by")
        if subgoal_id in proved:
            lines.extend(f"    {tactic}" for tactic in _candidate_tactics(proved[subgoal_id]))
        else:
            lines.append("    sorry")
    lines.append("  sorry")
    return PartialScaffold(
        code=_assemble_code(root_program, imports, lines),
        proved_ids=tuple(s for s in order if s in proved),
        hole_ids=tuple(s for s in order if s not in proved),
        order=tuple(order),
    )


def _classify_lean_output(output: str) -> List[str]:
    lower = normalize_diagnostics(output).lower()
    if "error:" not in lower:
        return []
    patterns = (
        ("unknown_identifier", ("unknown identifier", "unknown constant")),
        ("type_mismatch", ("type mismatch", "application type mismatch", "has type")),
        ("failed_tactic", ("tactic", "did not find instance of the pattern")),
        ("missing_instance", ("failed to synthesize", "typeclass instance problem")),
        ("metavariable_unsolved", ("declaration has metavariables", "unsolved metavariable")),
        ("syntax_error", ("unexpected token", "parser", "invalid syntax")),
        ("import_error", ("unknown module prefix", "unknown package", "could not find")),
        ("unsolved_goals", ("unsolved goals", "unsolved goal")),
    )
    categories = [category for category, needles in patterns if any(item in lower for item in needles)]
    return list(dict.fromkeys(categories or ["lean_error"]))


def _count_unsolved_goals(output: str) -> int:
    count = sum(1 for line in output.splitlines() if "\u22a2" in line)
    return max(1, count) if "unsolved goal" in output.lower() else 0


def _canonical_state_material(output: str) -> str:
    lines = []
    for line in output.splitlines():
        cleaned = re.sub(r"^.*?\.lean:\d+:\d+:\s*", "", line.strip())
        if cleaned and not cleaned.lower().startswith("error: unsolved goals"):
            lines.append(re.sub(r"\s+", " ", cleaned))
    return "\n".join(lines) or "OPEN"
