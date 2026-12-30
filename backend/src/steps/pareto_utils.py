"""Shared, deterministic Pareto utilities for QEDAI search layers."""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Set, Tuple


ObjectiveVector = Tuple[float, ...]


def bounded_vector(
    values: Sequence[float],
    expected_dimensions: Optional[int] = None,
) -> ObjectiveVector:
    """Validate a maximization vector and clamp small numerical excursions."""
    vector = tuple(float(value) for value in values)
    if expected_dimensions is not None and len(vector) != expected_dimensions:
        raise ValueError(
            f"Expected {expected_dimensions} objectives, received {len(vector)}"
        )
    if not vector:
        raise ValueError("Pareto objective vectors cannot be empty")
    if any(not math.isfinite(value) for value in vector):
        raise ValueError("Pareto objective vectors must contain finite values")
    if any(value < -1e-9 or value > 1.0 + 1e-9 for value in vector):
        raise ValueError("Pareto objective values must lie in the interval [0, 1]")
    return tuple(min(1.0, max(0.0, value)) for value in vector)


def epsilon_dominates(
    candidate: Sequence[float],
    incumbent: Sequence[float],
    epsilon: float = 1e-9,
) -> bool:
    """Return whether candidate epsilon-dominates incumbent."""
    left = bounded_vector(candidate)
    right = bounded_vector(incumbent, len(left))
    tolerance = float(epsilon)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("Pareto epsilon must be finite and non-negative")
    weakly_better = all(a >= b - tolerance for a, b in zip(left, right))
    strictly_better = any(a > b + tolerance for a, b in zip(left, right))
    return weakly_better and strictly_better


def pareto_front_indices(
    vectors: Sequence[Sequence[float]],
    epsilon: float = 1e-9,
) -> List[int]:
    """Compute the deterministic non-dominated index set."""
    if not vectors:
        return []
    normalized = [bounded_vector(vector) for vector in vectors]
    dimensions = len(normalized[0])
    normalized = [bounded_vector(vector, dimensions) for vector in normalized]
    frontier: List[int] = []
    for index, vector in enumerate(normalized):
        if not any(
            other_index != index and epsilon_dominates(other, vector, epsilon)
            for other_index, other in enumerate(normalized)
        ):
            frontier.append(index)
    return frontier


def crowding_distances(vectors: Sequence[Sequence[float]]) -> List[float]:
    """NSGA-II crowding distances over already non-dominated vectors."""
    if not vectors:
        return []
    normalized = [bounded_vector(vector) for vector in vectors]
    dimensions = len(normalized[0])
    normalized = [bounded_vector(vector, dimensions) for vector in normalized]
    count = len(normalized)
    if count <= 2:
        return [math.inf] * count

    distances = [0.0] * count
    for objective in range(dimensions):
        ordering = sorted(range(count), key=lambda index: (normalized[index][objective], index))
        minimum = normalized[ordering[0]][objective]
        maximum = normalized[ordering[-1]][objective]
        span = maximum - minimum
        if span <= 1e-12:
            continue
        distances[ordering[0]] = math.inf
        distances[ordering[-1]] = math.inf
        for position in range(1, count - 1):
            index = ordering[position]
            if math.isinf(distances[index]):
                continue
            previous_value = normalized[ordering[position - 1]][objective]
            next_value = normalized[ordering[position + 1]][objective]
            distances[index] += (next_value - previous_value) / span
    return distances


def _signature_novelty(
    signature: Iterable[str],
    selected_signatures: Sequence[Set[str]],
) -> float:
    current = set(signature)
    if not selected_signatures:
        return 1.0
    similarities = []
    for existing in selected_signatures:
        union = current | existing
        similarities.append(len(current & existing) / len(union) if union else 1.0)
    return 1.0 - max(similarities)


def select_diverse_frontier_indices(
    vectors: Sequence[Sequence[float]],
    limit: int,
    signatures: Optional[Sequence[Iterable[str]]] = None,
    epsilon: float = 1e-9,
) -> List[int]:
    """Return at most ``limit`` true-frontier points with crowding diversity.

    Dominated points are never reintroduced merely to fill capacity.
    """
    if limit <= 0 or not vectors:
        return []
    normalized = [bounded_vector(vector) for vector in vectors]
    frontier = pareto_front_indices(normalized, epsilon)
    if len(frontier) <= limit:
        return sorted(
            frontier,
            key=lambda index: (-sum(normalized[index]) / len(normalized[index]), index),
        )

    frontier_vectors = [normalized[index] for index in frontier]
    distances = crowding_distances(frontier_vectors)
    finite_distances = [value for value in distances if math.isfinite(value)]
    maximum_finite = max(finite_distances, default=1.0) or 1.0
    provided_signatures = list(signatures) if signatures is not None else [()] * len(normalized)
    if len(provided_signatures) != len(normalized):
        raise ValueError("A diversity signature is required for every objective vector")

    selected_positions: List[int] = []
    selected_signatures: List[Set[str]] = []
    pending = list(range(len(frontier)))
    while pending and len(selected_positions) < limit:
        def selection_key(position: int):
            original_index = frontier[position]
            crowding = 1.0 if math.isinf(distances[position]) else min(
                1.0, distances[position] / maximum_finite
            )
            novelty = _signature_novelty(
                provided_signatures[original_index], selected_signatures
            )
            quality = sum(normalized[original_index]) / len(normalized[original_index])
            return (0.45 * crowding + 0.35 * novelty + 0.20 * quality, quality, -original_index)

        chosen = max(pending, key=selection_key)
        pending.remove(chosen)
        selected_positions.append(chosen)
        selected_signatures.append(set(provided_signatures[frontier[chosen]]))

    return [frontier[position] for position in selected_positions]
