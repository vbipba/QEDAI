"""Nine-objective global Pareto filtering from the QEDAI white paper."""

from __future__ import annotations

import hashlib
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    from .pareto_utils import (
        bounded_vector,
        crowding_distances,
        epsilon_dominates,
        pareto_front_indices,
        select_diverse_frontier_indices,
    )
except ImportError:  # pragma: no cover - standalone focused-test loading
    import importlib.util

    _utility_path = Path(__file__).with_name("pareto_utils.py")
    _utility_spec = importlib.util.spec_from_file_location("qedai_pareto_utils", _utility_path)
    if _utility_spec is None or _utility_spec.loader is None:
        raise
    _utility_module = importlib.util.module_from_spec(_utility_spec)
    _utility_spec.loader.exec_module(_utility_module)
    bounded_vector = _utility_module.bounded_vector
    crowding_distances = _utility_module.crowding_distances
    epsilon_dominates = _utility_module.epsilon_dominates
    pareto_front_indices = _utility_module.pareto_front_indices
    select_diverse_frontier_indices = _utility_module.select_diverse_frontier_indices


GLOBAL_OBJECTIVES = (
    "lean_progress",
    "semantic_faithfulness",
    "lemma_relevance",
    "simplicity",
    "tactic_reliability",
    "unresolved_goal_score",
    "repair_distance_score",
    "import_cost_score",
    "diversity",
)

DEFAULT_WEIGHTS = {
    "lean_progress": 0.24,
    "semantic_faithfulness": 0.15,
    "lemma_relevance": 0.10,
    "simplicity": 0.08,
    "tactic_reliability": 0.12,
    "unresolved_goal_score": 0.12,
    "repair_distance_score": 0.08,
    "import_cost_score": 0.04,
    "diversity": 0.07,
}

WEIGHT_ALIASES = {
    "correctness": "lean_progress",
    "correctness_likelihood": "lean_progress",
    "conciseness": "simplicity",
    "proof_length": "simplicity",
    "avg_lemma_relevance": "lemma_relevance",
    "tactic_efficiency": "tactic_reliability",
    "verification_efficiency": "import_cost_score",
    "verification_cost": "import_cost_score",
}


def _clip(value: float) -> float:
    converted = float(value)
    return min(1.0, max(0.0, converted)) if math.isfinite(converted) else 0.0


@dataclass
class ProofQualityMetrics:
    """The paper's global nine-dimensional maximization vector."""

    lean_progress: float
    semantic_faithfulness: float
    lemma_relevance: float
    simplicity: float
    tactic_reliability: float
    unresolved_goal_score: float
    repair_distance_score: float
    import_cost_score: float
    diversity: float
    overall_score: float = 0.0
    budget_priority: float = 0.0
    pareto_rank: int = 0
    crowding_distance: float = 0.0
    dominance_count: int = 0

    @property
    def objective_vector(self) -> Tuple[float, ...]:
        return bounded_vector(
            tuple(getattr(self, name) for name in GLOBAL_OBJECTIVES),
            len(GLOBAL_OBJECTIVES),
        )

    # Backward-compatible read aliases for existing callers.
    @property
    def correctness_likelihood(self) -> float:
        return self.lean_progress

    @property
    def proof_conciseness(self) -> float:
        return self.simplicity

    @property
    def avg_lemma_relevance(self) -> float:
        return self.lemma_relevance

    @property
    def tactic_efficiency(self) -> float:
        return self.tactic_reliability

    @property
    def verification_efficiency(self) -> float:
        return self.import_cost_score


@dataclass
class ParetoResult:
    pareto_optimal_proofs: List[Tuple[int, ProofQualityMetrics]]
    total_candidates_evaluated: int
    filtered_count: int
    dominance_ratio: float = 0.0
    dominated_count: int = 0
    capacity_truncated_count: int = 0
    hard_rejected_count: int = 0
    deduplicated_count: int = 0
    budget_allocations: Dict[int, float] = field(default_factory=dict)
    filtering_time: float = 0.0
    success: bool = True
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


class ParetoFrontierFilter:
    """Verified-chain filtering with epsilon dominance and crowding diversity."""

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        max_pareto_candidates: int = 20,
        pareto_epsilon: float = 1e-9,
        require_verified_chains: bool = True,
        budget_coefficients: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.weights = self._normalize_weights(weights)
        self.max_pareto_candidates = max(1, int(max_pareto_candidates))
        self.pareto_epsilon = float(pareto_epsilon)
        if not math.isfinite(self.pareto_epsilon) or self.pareto_epsilon < 0.0:
            raise ValueError("Pareto epsilon must be finite and non-negative")
        self.require_verified_chains = bool(require_verified_chains)
        coefficients = {
            "lean_progress": 0.35,
            "semantic_faithfulness": 0.20,
            "repairability": 0.20,
            "diversity": 0.15,
            "repeated_error_penalty": 0.10,
            **dict(budget_coefficients or {}),
        }
        expected_coefficients = {
            "lean_progress",
            "semantic_faithfulness",
            "repairability",
            "diversity",
            "repeated_error_penalty",
        }
        unknown_coefficients = set(coefficients) - expected_coefficients
        if unknown_coefficients:
            raise ValueError(
                "Unknown adaptive-budget coefficients: "
                f"{sorted(unknown_coefficients)}"
            )
        if any(
            not math.isfinite(float(value)) or float(value) < 0.0
            for value in coefficients.values()
        ):
            raise ValueError(
                "Adaptive-budget coefficients must be finite and non-negative"
            )
        self.budget_coefficients = {
            name: float(value) for name, value in coefficients.items()
        }
        self.logger = logging.getLogger(__name__)

    @staticmethod
    def _normalize_weights(weights: Optional[Mapping[str, float]]) -> Dict[str, float]:
        merged = dict(DEFAULT_WEIGHTS)
        if weights is not None:
            for raw_name, raw_value in weights.items():
                name = WEIGHT_ALIASES.get(raw_name, raw_name)
                if name not in GLOBAL_OBJECTIVES:
                    raise ValueError(f"Unknown global Pareto objective weight: {raw_name}")
                value = float(raw_value)
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError(f"Weight {raw_name!r} must be finite and non-negative")
                merged[name] = value
        total = sum(merged.values())
        if total <= 0.0:
            raise ValueError("At least one global Pareto objective weight must be positive")
        return {name: value / total for name, value in merged.items()}

    def filter_proofs(
        self,
        proof_chains: List[Any],
        subgoal_candidates: Dict[int, List[Any]],
    ) -> ParetoResult:
        started = time.time()
        if not proof_chains:
            return ParetoResult(
                [], 0, 0, filtering_time=0.0, success=False,
                error_message="No proof chains provided",
            )

        try:
            eligible, hard_rejected, deduplicated = self._eligible_unique_chains(
                proof_chains
            )
            if not eligible:
                return ParetoResult(
                    [],
                    len(proof_chains),
                    len(proof_chains),
                    hard_rejected_count=hard_rejected,
                    deduplicated_count=deduplicated,
                    filtering_time=time.time() - started,
                    success=False,
                    error_message="No clean verifier-accepted proof chains",
                )

            metrics = [
                self._compute_proof_metrics(chain, subgoal_candidates)
                for chain in eligible
            ]
            signatures = [self._proof_signature(chain, subgoal_candidates) for chain in eligible]
            diversities = self._population_diversity(signatures)
            for chain, metric, diversity in zip(eligible, metrics, diversities):
                metric.diversity = diversity
                metric.overall_score = self._weighted_score(metric)
                metric.budget_priority = self._budget_priority(
                    metric,
                    max(
                        0.0,
                        float(getattr(chain, "repeated_error_penalty", 0.0)),
                    ),
                )

            vectors = [metric.objective_vector for metric in metrics]
            frontier_indices = pareto_front_indices(vectors, self.pareto_epsilon)
            selected_indices = select_diverse_frontier_indices(
                vectors,
                self.max_pareto_candidates,
                signatures,
                self.pareto_epsilon,
            )
            frontier_vectors = [vectors[index] for index in frontier_indices]
            frontier_crowding = crowding_distances(frontier_vectors)
            for position, index in enumerate(frontier_indices):
                metrics[index].crowding_distance = frontier_crowding[position]
                metrics[index].dominance_count = sum(
                    1
                    for other_index, other in enumerate(vectors)
                    if other_index != index
                    and epsilon_dominates(vectors[index], other, self.pareto_epsilon)
                )

            selected = [
                (int(eligible[index].chain_id), metrics[index])
                for index in selected_indices
            ]
            selected.sort(
                key=lambda item: (
                    -item[1].budget_priority,
                    -item[1].overall_score,
                    -(
                        1e9
                        if math.isinf(item[1].crowding_distance)
                        else item[1].crowding_distance
                    ),
                    item[0],
                )
            )
            allocations = self._allocate_budget(selected)
            dominated_count = len(eligible) - len(frontier_indices)
            truncated_count = max(0, len(frontier_indices) - len(selected_indices))
            filtered_count = (
                hard_rejected + deduplicated + dominated_count + truncated_count
            )
            warnings = []
            if truncated_count:
                warnings.append(
                    f"{truncated_count} Pareto-optimal chains were capacity-truncated"
                )
            return ParetoResult(
                pareto_optimal_proofs=selected,
                total_candidates_evaluated=len(proof_chains),
                filtered_count=filtered_count,
                dominance_ratio=dominated_count / len(eligible),
                dominated_count=dominated_count,
                capacity_truncated_count=truncated_count,
                hard_rejected_count=hard_rejected,
                deduplicated_count=deduplicated,
                budget_allocations=allocations,
                filtering_time=time.time() - started,
                success=bool(selected),
                warnings=warnings,
            )
        except Exception as exc:
            self.logger.exception("Global Pareto filtering failed")
            return ParetoResult(
                [],
                len(proof_chains),
                0,
                filtering_time=time.time() - started,
                success=False,
                error_message=str(exc),
            )

    def _eligible_unique_chains(
        self, proof_chains: Sequence[Any]
    ) -> Tuple[List[Any], int, int]:
        unique: Dict[str, Any] = {}
        hard_rejected = 0
        deduplicated = 0
        for chain in proof_chains:
            if self.require_verified_chains and not (
                bool(getattr(chain, "prefix_verified", False))
                and bool(getattr(chain, "full_verified", False))
                and int(getattr(chain, "unresolved_goals", 0)) == 0
            ):
                hard_rejected += 1
                continue
            proof = "\n".join(
                line.strip()
                for line in str(getattr(chain, "complete_proof", "")).splitlines()
                if line.strip()
            )
            if not proof:
                hard_rejected += 1
                continue
            fingerprint = hashlib.sha256(proof.encode("utf-8")).hexdigest()
            previous = unique.get(fingerprint)
            if previous is not None:
                deduplicated += 1
            if previous is None or (
                float(getattr(chain, "estimated_success_likelihood", 0.0)),
                -float(getattr(chain, "composition_time", 0.0)),
            ) > (
                float(getattr(previous, "estimated_success_likelihood", 0.0)),
                -float(getattr(previous, "composition_time", 0.0)),
            ):
                unique[fingerprint] = chain
        return list(unique.values()), hard_rejected, deduplicated

    def _compute_proof_metrics(
        self,
        proof_chain: Any,
        subgoal_candidates: Mapping[int, Sequence[Any]],
    ) -> ProofQualityMetrics:
        selected = self._selected_candidates(proof_chain, subgoal_candidates)
        chain_vector = tuple(getattr(proof_chain, "objective_vector", ()) or ())
        lean_progress = 1.0 if getattr(proof_chain, "full_verified", False) else _vector_value(chain_vector, 0, 0.0)
        semantic = _candidate_average(selected, 1, "semantic_faithfulness", _vector_value(chain_vector, 1, 0.0))
        lemma = _candidate_average(selected, 3, "lemma_relevance", _vector_value(chain_vector, 2, 0.0))
        reliability = _candidate_average(selected, 4, "tactic_reliability", _vector_value(chain_vector, 4, 0.0))
        candidate_simplicity = _candidate_average(selected, 5, "proof_simplicity", 0.0)
        line_count = max(0, int(getattr(proof_chain, "proof_length", 0)))
        structural_simplicity = 1.0 / (1.0 + line_count / 16.0)
        simplicity = max(candidate_simplicity, structural_simplicity)
        unresolved = max(0, int(getattr(proof_chain, "unresolved_goals", 0)))
        unresolved_score = 1.0 / (1.0 + unresolved)
        repair_distance = max(0.0, float(getattr(proof_chain, "repair_distance", 0.0)))
        repair_score = 1.0 / (1.0 + repair_distance)
        import_cost = max(0.0, float(getattr(proof_chain, "import_cost", 0.0)))
        import_score = 1.0 / (1.0 + import_cost)
        metric = ProofQualityMetrics(
            lean_progress=_clip(lean_progress),
            semantic_faithfulness=_clip(semantic),
            lemma_relevance=_clip(lemma),
            simplicity=_clip(simplicity),
            tactic_reliability=_clip(reliability),
            unresolved_goal_score=_clip(unresolved_score),
            repair_distance_score=_clip(repair_score),
            import_cost_score=_clip(import_score),
            diversity=0.0,
        )
        metric.overall_score = self._weighted_score(metric)
        metric.budget_priority = self._budget_priority(
            metric,
            max(0.0, float(getattr(proof_chain, "repeated_error_penalty", 0.0))),
        )
        return metric

    @staticmethod
    def _selected_candidates(
        chain: Any,
        subgoal_candidates: Mapping[int, Sequence[Any]],
    ) -> List[Any]:
        selected = []
        for subgoal_id, candidate_index in getattr(chain, "subgoal_proof_indices", {}).items():
            choices = subgoal_candidates.get(int(subgoal_id), ())
            if 0 <= int(candidate_index) < len(choices):
                selected.append(choices[int(candidate_index)])
        return selected

    @staticmethod
    def _proof_signature(
        chain: Any,
        subgoal_candidates: Mapping[int, Sequence[Any]],
    ) -> Tuple[str, ...]:
        explicit = tuple(getattr(chain, "tactic_signature", ()) or ())
        if explicit:
            return explicit
        tokens = []
        for candidate in ParetoFrontierFilter._selected_candidates(chain, subgoal_candidates):
            for tactic in getattr(candidate, "tactics", ()) or ():
                parts = str(tactic).split()
                if parts:
                    tokens.append(parts[0])
            tokens.extend(str(item) for item in getattr(candidate, "used_lemma_indices", ()) or ())
        return tuple(sorted(set(tokens))) or ("empty",)

    @staticmethod
    def _population_diversity(signatures: Sequence[Iterable[str]]) -> List[float]:
        sets = [set(signature) for signature in signatures]
        if len(sets) <= 1:
            return [1.0] * len(sets)
        output = []
        for index, current in enumerate(sets):
            similarities = []
            for other_index, other in enumerate(sets):
                if index == other_index:
                    continue
                union = current | other
                similarities.append(len(current & other) / len(union) if union else 1.0)
            output.append(1.0 - max(similarities, default=0.0))
        return output

    def _weighted_score(self, metrics: ProofQualityMetrics) -> float:
        return _clip(sum(
            self.weights[name] * getattr(metrics, name)
            for name in GLOBAL_OBJECTIVES
        ))

    def _budget_priority(
        self,
        metrics: ProofQualityMetrics,
        repeated_error_penalty: float,
    ) -> float:
        coefficients = self.budget_coefficients
        raw = (
            coefficients["lean_progress"] * metrics.lean_progress
            + coefficients["semantic_faithfulness"] * metrics.semantic_faithfulness
            + coefficients["repairability"] * metrics.repair_distance_score
            + coefficients["diversity"] * metrics.diversity
            - coefficients["repeated_error_penalty"] * repeated_error_penalty
        )
        return max(0.0, raw)

    @staticmethod
    def _allocate_budget(
        selected: Sequence[Tuple[int, ProofQualityMetrics]],
    ) -> Dict[int, float]:
        total = sum(metrics.budget_priority for _, metrics in selected)
        if total <= 0.0:
            share = 1.0 / len(selected) if selected else 0.0
            return {chain_id: share for chain_id, _ in selected}
        return {
            chain_id: metrics.budget_priority / total
            for chain_id, metrics in selected
        }

    def _find_pareto_frontier(
        self,
        metrics_list: List[Tuple[int, ProofQualityMetrics]],
    ) -> List[Tuple[int, ProofQualityMetrics]]:
        """Compatibility entry point backed by epsilon Pareto dominance."""
        vectors = [metrics.objective_vector for _, metrics in metrics_list]
        return [metrics_list[index] for index in pareto_front_indices(vectors, self.pareto_epsilon)]

    def _dominates(
        self,
        metrics_a: ProofQualityMetrics,
        metrics_b: ProofQualityMetrics,
    ) -> bool:
        return epsilon_dominates(
            metrics_a.objective_vector,
            metrics_b.objective_vector,
            self.pareto_epsilon,
        )


def _vector_value(vector: Sequence[float], index: int, default: float) -> float:
    if index < len(vector):
        return _clip(vector[index])
    return _clip(default)


def _candidate_average(
    candidates: Sequence[Any],
    vector_index: int,
    attribute: str,
    default: float,
) -> float:
    if not candidates:
        return _clip(default)
    values = []
    for candidate in candidates:
        vector = tuple(getattr(candidate, "score_vector", ()) or ())
        value = (
            vector[vector_index]
            if vector_index < len(vector)
            else getattr(candidate, attribute, default)
        )
        values.append(_clip(value))
    return sum(values) / len(values)
