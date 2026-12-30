"""Paper-aligned Parallel Global Tactics Manager (PGTM).

PGTM treats premise/tactic scheduling as a contextual, non-stationary,
budgeted, multi-objective bandit.  It keeps the public contract used by the
QEDAI orchestrator while implementing the algorithm described in PGTM.pdf:

* paired natural-language/formal queries with reciprocal-rank fusion;
* tactic-skeleton/premise-family arms plus an escalation arm;
* seven verifier-aligned objectives and discounted Beta feedback memory;
* optimistic Pareto-UCB filtering without early scalarisation;
* random preference sweeps and diversity-aware density-greedy allocation;
* a premise-gap flag derived from escalation-arm Pareto optimality.

The retriever remains pluggable.  A production retriever may implement BM25,
dense HNSW search, type-head filtering, and cross-encoder re-ranking; PGTM
fuses and schedules whatever ranked candidates that retriever supplies.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:  # Avoid loading Chroma/transformers merely to import PGTM.
    from ..vector_db.lemma_retrieval import LemmaRetriever


OBJECTIVES: Tuple[str, ...] = (
    "verifier_progress",
    "semantic_match",
    "formal_match",
    "lemma_relevance",
    "tactic_reliability",
    "simplicity",
    "repairability",
)
OBJECTIVE_COUNT = len(OBJECTIVES)
ESCALATION_ARM = "ESCALATE"
DEFAULT_TACTICS: Tuple[str, ...] = ("exact", "apply", "rw", "simp")


def _clip(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


@dataclass
class RelevantCandidate:
    """A ranked lemma or tactic candidate compatible with the DPPS input."""

    id: str
    statement: str
    type: str
    relevance_score: float
    rank: int
    retrieval_method: str = "rrf"
    source: Optional[str] = None
    confidence: float = 1.0
    family: str = "_"


@dataclass
class SubgoalCandidates:
    """PGTM's schedule for one paired subgoal (S_i, S'_i)."""

    subgoal_id: int
    natural_language_statement: str
    formal_statement: str
    lemmas: List[RelevantCandidate]
    tactics: List[RelevantCandidate]
    compute_budget: float
    total_candidates: int
    retrieval_time: float = 0.0
    difficulty_estimate: float = 0.5
    priority_score: float = 0.0
    gap_flag: bool = False
    fingerprint: str = ""
    pareto_arm_keys: List[str] = field(default_factory=list)
    selected_arm_keys: List[str] = field(default_factory=list)
    allocated_cost: float = 0.0
    imports: List[str] = field(default_factory=list)
    hypotheses: List[str] = field(default_factory=list)
    dependencies: List[int] = field(default_factory=list)


@dataclass
class PGTMResult:
    """Global schedule returned to the QEDAI orchestrator."""

    subgoal_candidates: List[SubgoalCandidates]
    budget_distribution: Dict[int, float]
    total_budget: float
    retrieval_time: float = 0.0
    total_lemmas_retrieved: int = 0
    total_tactics_retrieved: int = 0
    avg_relevance_score: float = 0.0
    total_cost_used: float = 0.0
    rounds: int = 0
    success: bool = True
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class BetaPosterior:
    """Discounted Beta sufficient statistics for one bounded objective."""

    alpha: float
    beta: float

    @property
    def mean(self) -> float:
        return self.alpha / max(1e-12, self.alpha + self.beta)

    @property
    def effective_count(self) -> float:
        return self.alpha + self.beta

    def update(self, reward: float, discount: float) -> None:
        reward = _clip(reward)
        self.alpha = max(1e-6, self.alpha * discount + reward)
        self.beta = max(1e-6, self.beta * discount + (1.0 - reward))


@dataclass
class Arm:
    key: str
    tactic: str
    family: str
    lemmas: List[RelevantCandidate]
    prior_means: Tuple[float, ...]
    prior_strength: float
    cost: float
    kind: str = "prove"


def pareto_front(keys: Sequence[str], vectors: Mapping[str, Sequence[float]]) -> List[str]:
    """Return the non-dominated keys under component-wise maximisation."""

    frontier: List[str] = []
    for key in keys:
        vector = vectors[key]
        dominated = False
        for other in keys:
            if other == key:
                continue
            other_vector = vectors[other]
            weakly_better = all(b >= a - 1e-12 for a, b in zip(vector, other_vector))
            strictly_better = any(b > a + 1e-12 for a, b in zip(vector, other_vector))
            if weakly_better and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(key)
    return frontier


class ParallelGlobalTacticsManager:
    """Contextual multi-objective PGTM with a backward-compatible interface."""

    def __init__(
        self,
        lemma_retriever: Optional["LemmaRetriever"] = None,
        pareto_alpha: float = 0.1,
        ucb_exploration_weight: float = math.sqrt(2.0),
        feedback_discount: float = 0.97,
        prior_strength: float = 5.0,
        prove_cost: float = 10.0,
        escalation_cost: float = 60.0,
        rrf_constant: int = 60,
        memory_path: Optional[str] = None,
        random_seed: Optional[int] = 0,
    ):
        self.lemma_retriever = lemma_retriever
        self.pareto_alpha = max(0.0, pareto_alpha)
        self.ucb_exploration_weight = max(0.0, ucb_exploration_weight)
        self.feedback_discount = min(1.0, max(0.0, feedback_discount))
        self.prior_strength = max(0.1, prior_strength)
        self.prove_cost = max(1e-6, prove_cost)
        self.escalation_cost = max(self.prove_cost, escalation_cost)
        self.rrf_constant = max(1, rrf_constant)
        self.memory_path = Path(memory_path) if memory_path else None
        self.rng = random.Random(random_seed)
        self.round = 0
        self.memory: Dict[str, List[BetaPosterior]] = {}
        self.logger = logging.getLogger(__name__)
        self._load_memory()

    async def schedule_and_retrieve(
        self,
        subgoals: List[Dict[str, Any]],
        total_compute_budget: float = 600.0,
        top_k: int = 5,
    ) -> PGTMResult:
        """Run one global PGTM scheduling round.

        The method performs one batched dual query, builds contextual arms,
        computes the optimistic Pareto front independently for each subgoal,
        and then allocates the shared budget globally.
        """

        started = time.time()
        total_compute_budget = max(0.0, float(total_compute_budget))
        top_k = max(1, int(top_k))
        if not subgoals:
            return PGTMResult([], {}, total_compute_budget, success=False, error_message="No subgoals provided")

        self.round += 1
        warnings: List[str] = []
        try:
            fused_results = self._retrieve_dual_queries(subgoals, top_k, warnings)
            contexts: List[Dict[str, Any]] = []

            for position, subgoal in enumerate(subgoals):
                subgoal_id = int(subgoal.get("id", subgoal.get("subgoal_id", position)))
                natural, formal = self._paired_text(subgoal)
                fingerprint = self._fingerprint(subgoal)
                candidates = fused_results[position]
                tactics = self._tactic_templates(natural, formal)
                arms = self._build_arms(candidates, tactics, formal)
                index_vectors = self._index_vectors(fingerprint, arms)
                arm_keys = [arm.key for arm in arms]
                frontier = pareto_front(arm_keys, index_vectors)
                gap = ESCALATION_ARM in frontier
                weights = self._dirichlet_weights()
                priority = max(self._dot(weights, index_vectors[key]) for key in frontier)
                contexts.append(
                    {
                        "position": position,
                        "id": subgoal_id,
                        "natural": natural,
                        "formal": formal,
                        "fingerprint": fingerprint,
                        "candidates": candidates,
                        "tactics": tactics,
                        "arms": arms,
                        "vectors": index_vectors,
                        "frontier": frontier,
                        "gap": gap,
                        "weights": weights,
                        "priority": priority,
                        "imports": self._import_evidence(subgoal, candidates),
                        "hypotheses": list(subgoal.get("hypotheses", [])),
                        "dependencies": [
                            int(item) for item in subgoal.get("dependencies", [])
                        ],
                    }
                )

            selected = self._allocate_global(contexts, total_compute_budget)
            schedules = self._assemble_schedules(contexts, selected, top_k, total_compute_budget)
            budget_distribution = {item.subgoal_id: item.compute_budget for item in schedules}
            all_lemmas = [lemma for item in schedules for lemma in item.lemmas]
            all_tactics = [tactic for item in schedules for tactic in item.tactics]
            avg_relevance = (
                sum(item.relevance_score for item in all_lemmas) / len(all_lemmas)
                if all_lemmas else 0.0
            )
            used_cost = sum(item.allocated_cost for item in schedules)
            self._save_memory()
            return PGTMResult(
                subgoal_candidates=schedules,
                budget_distribution=budget_distribution,
                total_budget=total_compute_budget,
                retrieval_time=time.time() - started,
                total_lemmas_retrieved=len(all_lemmas),
                total_tactics_retrieved=len(all_tactics),
                avg_relevance_score=avg_relevance,
                total_cost_used=used_cost,
                rounds=self.round,
                warnings=warnings,
            )
        except Exception as exc:
            self.logger.exception("PGTM scheduling failed")
            return PGTMResult(
                [], {}, total_compute_budget,
                retrieval_time=time.time() - started,
                rounds=self.round,
                success=False,
                error_message=str(exc),
                warnings=warnings,
            )

    def record_verifier_feedback(
        self,
        result: PGTMResult,
        success: bool,
        verifier_progress: Optional[float] = None,
        repairability: Optional[float] = None,
    ) -> None:
        """Credit selected arms with bounded Lean/Pareto outcome signals.

        This is deliberately result-oriented: the orchestrator can feed Lean
        outcomes back without knowing PGTM's internal Arm representation.
        """

        progress = _clip(1.0 if success else (verifier_progress or 0.0))
        reliability = 1.0 if success else 0.0
        repair = _clip(repairability if repairability is not None else (0.2 if success else 0.7))
        for schedule in result.subgoal_candidates:
            reward = (
                progress,
                self._mean_relevance(schedule.lemmas),
                self._formal_candidate_score(schedule.formal_statement, schedule.lemmas),
                self._mean_relevance(schedule.lemmas),
                reliability,
                self._simplicity_score(schedule.selected_arm_keys),
                repair,
            )
            for arm_key in schedule.selected_arm_keys:
                self.update(schedule.fingerprint, arm_key, reward)
        self._save_memory()

    def update(self, fingerprint: str, arm_key: str, reward_vector: Sequence[float]) -> None:
        """Update discounted objective posteriors for one contextual arm."""

        if len(reward_vector) != OBJECTIVE_COUNT:
            raise ValueError(f"Expected {OBJECTIVE_COUNT} rewards, got {len(reward_vector)}")
        posteriors = self._posteriors(fingerprint, arm_key, (0.5,) * OBJECTIVE_COUNT, 2.0)
        for posterior, reward in zip(posteriors, reward_vector):
            posterior.update(reward, self.feedback_discount)

    def _retrieve_dual_queries(
        self,
        subgoals: Sequence[Mapping[str, Any]],
        top_k: int,
        warnings: List[str],
    ) -> List[List[RelevantCandidate]]:
        if self.lemma_retriever is None:
            warnings.append("No lemma retriever configured; all subgoals use escalation scheduling")
            return [[] for _ in subgoals]

        queries: List[str] = []
        for subgoal in subgoals:
            natural, formal = self._paired_text(subgoal)
            queries.extend((natural, formal))

        raw_results = self.lemma_retriever.batch_retrieve(queries, top_k=max(top_k * 4, top_k))
        if len(raw_results) != len(queries):
            raise ValueError("Retriever returned a result count different from the dual-query count")

        fused: List[List[RelevantCandidate]] = []
        for index in range(len(subgoals)):
            fused.append(self._rrf_fuse(raw_results[index * 2:index * 2 + 2], top_k * 4))
        return fused

    def _rrf_fuse(self, results: Sequence[Any], limit: int) -> List[RelevantCandidate]:
        scores: Dict[str, float] = {}
        objects: Dict[str, Any] = {}
        best_source_score: Dict[str, float] = {}
        for result in results:
            lemmas = list(getattr(result, "lemmas", []) or [])
            source_scores = list(getattr(result, "scores", []) or [])
            for rank, lemma in enumerate(lemmas, start=1):
                lemma_id = str(getattr(lemma, "id", getattr(lemma, "name", f"lemma-{rank}")))
                scores[lemma_id] = scores.get(lemma_id, 0.0) + 1.0 / (self.rrf_constant + rank)
                objects[lemma_id] = lemma
                score = _clip(source_scores[rank - 1] if rank - 1 < len(source_scores) else 0.0)
                best_source_score[lemma_id] = max(best_source_score.get(lemma_id, 0.0), score)

        ordered = sorted(scores, key=lambda key: (scores[key], best_source_score[key]), reverse=True)[:limit]
        if not ordered:
            return []
        max_rrf = max(scores[key] for key in ordered)
        output: List[RelevantCandidate] = []
        for rank, lemma_id in enumerate(ordered):
            lemma = objects[lemma_id]
            statement = str(getattr(lemma, "statement", lemma))
            source = getattr(lemma, "source", None)
            family = self._namespace(lemma_id) or self._namespace(statement)
            normalized_rrf = scores[lemma_id] / max_rrf
            relevance = _clip(0.65 * best_source_score[lemma_id] + 0.35 * normalized_rrf)
            output.append(
                RelevantCandidate(
                    id=lemma_id,
                    statement=statement,
                    type="lemma",
                    relevance_score=relevance,
                    rank=rank,
                    source=source,
                    confidence=best_source_score[lemma_id],
                    family=family,
                )
            )
        return output

    def _build_arms(
        self,
        candidates: Sequence[RelevantCandidate],
        tactics: Sequence[str],
        formal_statement: str,
    ) -> List[Arm]:
        families: Dict[str, List[RelevantCandidate]] = {}
        for candidate in candidates:
            families.setdefault(candidate.family or "_", []).append(candidate)

        arms: List[Arm] = []
        for family, lemmas in families.items():
            relevance = self._mean_relevance(lemmas)
            formal = self._formal_candidate_score(formal_statement, lemmas)
            complexity = sum(self._lemma_complexity(item) for item in lemmas) / max(1, len(lemmas))
            simplicity = _clip(1.0 - complexity / 10.0)
            for tactic in tactics:
                tactic_reliability = self._tactic_prior(tactic)
                means = (
                    0.45,
                    relevance,
                    formal,
                    relevance,
                    tactic_reliability,
                    simplicity * self._tactic_simplicity(tactic),
                    0.45,
                )
                arms.append(
                    Arm(
                        key=f"{tactic}|{family}",
                        tactic=tactic,
                        family=family,
                        lemmas=list(lemmas),
                        prior_means=means,
                        prior_strength=self.prior_strength,
                        cost=self.prove_cost * self._tactic_cost(tactic),
                    )
                )

        escalation_means = (0.18, 0.18, 0.18, 0.18, 0.25, 0.18, 0.30)
        arms.append(
            Arm(
                key=ESCALATION_ARM,
                tactic="escalate",
                family="synthesis",
                lemmas=[],
                prior_means=escalation_means,
                prior_strength=self.prior_strength,
                cost=self.escalation_cost,
                kind="escalate",
            )
        )
        return arms

    def _index_vectors(self, fingerprint: str, arms: Sequence[Arm]) -> Dict[str, Tuple[float, ...]]:
        log_argument = max(1.0, self.round * OBJECTIVE_COUNT * (max(1, len(arms)) ** 0.25))
        log_term = math.log(log_argument)
        vectors: Dict[str, Tuple[float, ...]] = {}
        for arm in arms:
            posteriors = self._posteriors(fingerprint, arm.key, arm.prior_means, arm.prior_strength)
            indices = []
            for posterior in posteriors:
                radius = self.ucb_exploration_weight * math.sqrt(log_term / posterior.effective_count)
                # The reward mean is bounded, but the optimistic UCB index is
                # intentionally allowed above one. Clipping would saturate all
                # cold-start arms and destroy Pareto discrimination.
                indices.append(posterior.mean + radius)
            vectors[arm.key] = tuple(indices)
        return vectors

    def _allocate_global(
        self,
        contexts: Sequence[Mapping[str, Any]],
        budget: float,
    ) -> Dict[int, List[Arm]]:
        """Diversity-aware density greedy selection with a hard global budget."""

        candidates: List[Tuple[int, Arm, float, Sequence[float]]] = []
        best_per_subgoal: List[Tuple[int, Arm, float, Sequence[float]]] = []
        for context in contexts:
            arms_by_key = {arm.key: arm for arm in context["arms"]}
            contextual: List[Tuple[int, Arm, float, Sequence[float]]] = []
            for key in context["frontier"]:
                arm = arms_by_key[key]
                value = self._dot(context["weights"], context["vectors"][key])
                item = (context["position"], arm, value, context["vectors"][key])
                candidates.append(item)
                contextual.append(item)
            if contextual:
                best_per_subgoal.append(max(contextual, key=lambda item: item[2]))

        selected: Dict[int, List[Arm]] = {}
        selected_families: Dict[int, set] = {}
        remaining = budget
        pending = list(candidates)

        # Give every subgoal one frontier arm when all such floors fit. If
        # they do not fit, skip floors and let the global density rule choose;
        # this preserves the hard budget even for many costly gap arms.
        floor_cost = sum(item[1].cost for item in best_per_subgoal)
        if floor_cost <= remaining + 1e-9:
            for item in best_per_subgoal:
                position, arm, _, _ = item
                selected.setdefault(position, []).append(arm)
                selected_families.setdefault(position, set()).add(arm.family)
                remaining -= arm.cost
                if item in pending:
                    pending.remove(item)

        while pending:
            feasible = [item for item in pending if item[1].cost <= remaining + 1e-9]
            if not feasible:
                break

            def density(item: Tuple[int, Arm, float, Sequence[float]]) -> float:
                position, arm, value, _ = item
                diversity_gain = 1.0 if arm.family not in selected_families.get(position, set()) else 0.0
                return (value + self.pareto_alpha * diversity_gain) / arm.cost

            chosen = max(feasible, key=density)
            pending.remove(chosen)
            position, arm, _, _ = chosen
            selected.setdefault(position, []).append(arm)
            selected_families.setdefault(position, set()).add(arm.family)
            remaining -= arm.cost
        return selected

    def _assemble_schedules(
        self,
        contexts: Sequence[Mapping[str, Any]],
        selected: Mapping[int, Sequence[Arm]],
        top_k: int,
        total_budget: float,
    ) -> List[SubgoalCandidates]:
        schedules: List[SubgoalCandidates] = []
        raw_costs: Dict[int, float] = {}
        for context in contexts:
            raw_costs[context["position"]] = sum(arm.cost for arm in selected.get(context["position"], []))
        total_raw = sum(raw_costs.values())

        for context in contexts:
            arms = list(selected.get(context["position"], []))
            deduplicated: Dict[str, RelevantCandidate] = {}
            for arm in arms:
                for lemma in arm.lemmas:
                    current = deduplicated.get(lemma.id)
                    if current is None or lemma.relevance_score > current.relevance_score:
                        deduplicated[lemma.id] = lemma
            lemmas = sorted(deduplicated.values(), key=lambda item: item.relevance_score, reverse=True)[:top_k]
            tactic_names = [arm.tactic for arm in arms if arm.kind == "prove"]
            tactics = [
                RelevantCandidate(
                    id=f"tactic:{name}", statement=name, type="tactic",
                    relevance_score=self._tactic_prior(name), rank=rank,
                    retrieval_method="template", family="tactic",
                )
                for rank, name in enumerate(dict.fromkeys(tactic_names))
            ]
            raw_cost = raw_costs[context["position"]]
            compute_budget = total_budget * raw_cost / total_raw if total_raw > 0 else 0.0
            schedules.append(
                SubgoalCandidates(
                    subgoal_id=context["id"],
                    natural_language_statement=context["natural"],
                    formal_statement=context["formal"],
                    lemmas=lemmas,
                    tactics=tactics,
                    compute_budget=compute_budget,
                    total_candidates=len(lemmas) + len(tactics),
                    difficulty_estimate=_clip(1.0 - self._mean_relevance(lemmas)),
                    priority_score=context["priority"],
                    gap_flag=context["gap"],
                    fingerprint=context["fingerprint"],
                    pareto_arm_keys=list(context["frontier"]),
                    selected_arm_keys=[arm.key for arm in arms],
                    allocated_cost=raw_cost,
                    imports=list(context["imports"]),
                    hypotheses=list(context["hypotheses"]),
                    dependencies=list(context["dependencies"]),
                )
            )
        return schedules

    def _posteriors(
        self,
        fingerprint: str,
        arm_key: str,
        prior_means: Sequence[float],
        strength: float,
    ) -> List[BetaPosterior]:
        memory_key = f"{fingerprint}::{arm_key}"
        if memory_key not in self.memory:
            self.memory[memory_key] = [
                BetaPosterior(max(1e-6, _clip(mean) * strength), max(1e-6, (1.0 - _clip(mean)) * strength))
                for mean in prior_means
            ]
        return self.memory[memory_key]

    def _load_memory(self) -> None:
        if not self.memory_path or not self.memory_path.exists():
            return
        try:
            payload = json.loads(self.memory_path.read_text(encoding="utf-8"))
            self.round = int(payload.get("round", 0))
            self.memory = {
                key: [BetaPosterior(**posterior) for posterior in posteriors]
                for key, posteriors in payload.get("memory", {}).items()
            }
        except (OSError, ValueError, TypeError) as exc:
            self.logger.warning("Ignoring invalid PGTM memory %s: %s", self.memory_path, exc)

    def _save_memory(self) -> None:
        if not self.memory_path:
            return
        try:
            self.memory_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "round": self.round,
                "objectives": OBJECTIVES,
                "memory": {
                    key: [asdict(posterior) for posterior in posteriors]
                    for key, posteriors in self.memory.items()
                },
            }
            temporary = self.memory_path.with_suffix(self.memory_path.suffix + ".tmp")
            temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            temporary.replace(self.memory_path)
        except OSError as exc:
            # Search must remain available if persistence is temporarily
            # read-only; in-memory learning continues for this process.
            self.logger.warning("Could not persist PGTM memory to %s: %s", self.memory_path, exc)

    @staticmethod
    def _paired_text(subgoal: Mapping[str, Any]) -> Tuple[str, str]:
        natural = str(
            subgoal.get("natural_language_statement")
            or subgoal.get("natural_language")
            or subgoal.get("statement")
            or ""
        )
        formal = str(subgoal.get("formal_statement") or subgoal.get("lean_state") or subgoal.get("statement") or "")
        return natural, formal

    @classmethod
    def _import_evidence(
        cls,
        subgoal: Mapping[str, Any],
        candidates: Sequence[RelevantCandidate],
    ) -> List[str]:
        """Carry planner imports and add trusted Mathlib module evidence.

        The theorem-search corpus commonly stores a source file/module on each
        lemma. Only source values that can be unambiguously normalized to a
        Mathlib module are promoted to imports; human labels such as
        ``Abstract Algebra`` remain retrieval metadata.
        """

        raw_imports = subgoal.get("imports", subgoal.get("required_imports", []))
        if isinstance(raw_imports, str):
            raw_imports = [raw_imports]
        imports: List[str] = []

        def add(value: Any) -> None:
            module = cls._mathlib_module(value)
            if module and module not in imports:
                imports.append(module)

        for value in raw_imports or []:
            cleaned = str(value).strip()
            if cleaned.startswith("import "):
                cleaned = cleaned[7:].strip()
            if cleaned and cleaned not in imports:
                imports.append(cleaned)
        for candidate in candidates:
            add(candidate.source)
        return imports

    @staticmethod
    def _mathlib_module(source: Any) -> Optional[str]:
        value = str(source or "").strip().replace("\\", "/")
        if value.startswith("import "):
            value = value[7:].strip()
        if value.endswith(".lean"):
            value = value[:-5]
        if value.startswith("Mathlib/"):
            value = value.replace("/", ".")
        if value == "Mathlib" or value.startswith("Mathlib."):
            return value
        return None

    def _fingerprint(self, subgoal: Mapping[str, Any]) -> str:
        natural, formal = self._paired_text(subgoal)
        namespaces = sorted(set(re.findall(r"\b([A-Z][A-Za-z0-9_]*)\.", formal)))
        head_tokens = re.findall(r"(?:⊢|:)\s*([^\s,;]+)", formal)
        head = head_tokens[0] if head_tokens else self._first_symbol(formal)
        category = str(subgoal.get("category") or self._infer_category(natural, formal))
        normalized = "|".join((head, ",".join(namespaces), category))
        digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]
        return f"{normalized}|{digest}"

    @staticmethod
    def _first_symbol(text: str) -> str:
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_.]*|[=+*/≤≥<>]", text)
        return tokens[0] if tokens else "?"

    @staticmethod
    def _namespace(text: str) -> str:
        match = re.search(r"\b([A-Z][A-Za-z0-9_]*)\.", text or "")
        return match.group(1) if match else "_"

    @staticmethod
    def _infer_category(natural: str, formal: str) -> str:
        combined = f"{natural} {formal}".lower()
        if "∀" in formal or "for all" in combined:
            return "universal"
        if "∃" in formal or "exists" in combined:
            return "existential"
        if "sum" in combined or "induct" in combined:
            return "inductive"
        if any(token in combined for token in ("ring", "polynomial", "linarith", "linear")):
            return "arithmetic"
        return "generic"

    @staticmethod
    def _tactic_templates(natural: str, formal: str) -> List[str]:
        combined = f"{natural} {formal}".lower()
        tactics = list(DEFAULT_TACTICS)
        if "∀" in formal or "induct" in combined or "natural" in combined:
            tactics.append("induction")
        if any(token in combined for token in ("ring", "polynomial", "semiring")):
            tactics.append("ring")
        if any(token in combined for token in ("linear", "inequality", "≤", ">=")):
            tactics.extend(("linarith", "omega"))
        return list(dict.fromkeys(tactics))

    @staticmethod
    def _formal_candidate_score(formal: str, candidates: Sequence[RelevantCandidate]) -> float:
        if not candidates:
            return 0.0
        formal_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]*|[=+*/≤≥<>]", formal.lower()))
        scores: List[float] = []
        for candidate in candidates:
            lemma_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]*|[=+*/≤≥<>]", candidate.statement.lower()))
            union = formal_tokens | lemma_tokens
            lexical = len(formal_tokens & lemma_tokens) / len(union) if union else 0.0
            scores.append(_clip(0.55 * candidate.relevance_score + 0.45 * lexical))
        return max(scores)

    @staticmethod
    def _mean_relevance(candidates: Sequence[RelevantCandidate]) -> float:
        return sum(item.relevance_score for item in candidates) / len(candidates) if candidates else 0.0

    @staticmethod
    def _lemma_complexity(candidate: RelevantCandidate) -> float:
        word_count = len(candidate.statement.split())
        return min(10.0, 1.0 + word_count / 12.0)

    @staticmethod
    def _tactic_prior(tactic: str) -> float:
        return {
            "exact": 0.72, "simp": 0.70, "apply": 0.64, "rw": 0.62,
            "omega": 0.62, "ring": 0.60, "linarith": 0.58, "induction": 0.50,
        }.get(tactic, 0.45)

    @staticmethod
    def _tactic_simplicity(tactic: str) -> float:
        return {
            "exact": 1.0, "simp": 0.95, "apply": 0.88, "rw": 0.86,
            "omega": 0.76, "ring": 0.74, "linarith": 0.70, "induction": 0.55,
        }.get(tactic, 0.60)

    @staticmethod
    def _tactic_cost(tactic: str) -> float:
        return {
            "exact": 0.7, "simp": 0.8, "apply": 0.9, "rw": 0.9,
            "omega": 1.2, "ring": 1.2, "linarith": 1.3, "induction": 1.6,
        }.get(tactic, 1.0)

    def _dirichlet_weights(self) -> Tuple[float, ...]:
        draws = [self.rng.gammavariate(1.0, 1.0) for _ in range(OBJECTIVE_COUNT)]
        total = sum(draws)
        return tuple(value / total for value in draws)

    @staticmethod
    def _dot(left: Sequence[float], right: Sequence[float]) -> float:
        return sum(a * b for a, b in zip(left, right))

    @staticmethod
    def _simplicity_score(arm_keys: Sequence[str]) -> float:
        if not arm_keys:
            return 0.0
        simple = sum(1 for key in arm_keys if key.startswith(("exact|", "simp|", "rw|")))
        return simple / len(arm_keys)
