from __future__ import annotations

import asyncio
import importlib.util
import math
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "backend" / "src" / "steps" / "pgtm.py"
SPEC = importlib.util.spec_from_file_location("qedai_pgtm_under_test", MODULE_PATH)
PGTM = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PGTM
SPEC.loader.exec_module(PGTM)


@dataclass
class Lemma:
    id: str
    statement: str
    source: str = "Mathlib4"


@dataclass
class RetrievalResult:
    lemmas: list
    scores: list


class MappingRetriever:
    def __init__(self, mapping=None, default=None):
        self.mapping = mapping or {}
        self.default = default or RetrievalResult([], [])
        self.queries = []

    def batch_retrieve(self, queries, top_k=10):
        self.queries.extend(queries)
        results = []
        for query in queries:
            result = self.mapping.get(query, self.default)
            results.append(RetrievalResult(result.lemmas[:top_k], result.scores[:top_k]))
        return results


def strong_retriever():
    natural = RetrievalResult(
        [Lemma("Nat.add_comm", "a + b = b + a"), Lemma("Nat.add_zero", "a + 0 = a")],
        [0.96, 0.80],
    )
    formal = RetrievalResult(
        [Lemma("Nat.add_comm", "a + b = b + a"), Lemma("Nat.add_left_comm", "a + (b + c) = b + (a + c)")],
        [0.98, 0.72],
    )
    return MappingRetriever({"addition commutes": natural, "⊢ ∀ a b : Nat, a + b = b + a": formal})


class TestPaperAlignedPGTM(unittest.TestCase):
    def test_pareto_front_keeps_only_non_dominated_arms(self):
        vectors = {
            "relevance": (0.9, 0.2),
            "simplicity": (0.2, 0.9),
            "balanced": (0.6, 0.6),
            "dominated": (0.4, 0.4),
        }
        self.assertEqual(
            set(PGTM.pareto_front(list(vectors), vectors)),
            {"relevance", "simplicity", "balanced"},
        )

    def test_dual_query_rrf_and_strong_retrieval_avoid_gap(self):
        retriever = strong_retriever()
        manager = PGTM.ParallelGlobalTacticsManager(retriever, random_seed=7)
        result = asyncio.run(
            manager.schedule_and_retrieve(
                [{
                    "id": 4,
                    "natural_language": "addition commutes",
                    "formal_statement": "⊢ ∀ a b : Nat, a + b = b + a",
                }],
                total_compute_budget=80.0,
                top_k=3,
            )
        )

        self.assertTrue(result.success, result.error_message)
        self.assertEqual(retriever.queries, ["addition commutes", "⊢ ∀ a b : Nat, a + b = b + a"])
        schedule = result.subgoal_candidates[0]
        self.assertEqual(schedule.lemmas[0].id, "Nat.add_comm")
        self.assertFalse(schedule.gap_flag)
        self.assertNotIn(PGTM.ESCALATION_ARM, schedule.pareto_arm_keys)
        self.assertLessEqual(result.total_cost_used, 80.0)

    def test_missing_premises_produce_escalation_gap(self):
        manager = PGTM.ParallelGlobalTacticsManager(MappingRetriever(), random_seed=2)
        result = asyncio.run(
            manager.schedule_and_retrieve(
                [{"id": 9, "statement": "⊢ ∀ x, MyObj.foo x = MyObj.bar x"}],
                total_compute_budget=60.0,
            )
        )
        schedule = result.subgoal_candidates[0]
        self.assertTrue(schedule.gap_flag)
        self.assertEqual(schedule.pareto_arm_keys, [PGTM.ESCALATION_ARM])
        self.assertEqual(schedule.selected_arm_keys, [PGTM.ESCALATION_ARM])

    def test_global_budget_is_hard_even_when_escalation_floors_do_not_fit(self):
        manager = PGTM.ParallelGlobalTacticsManager(
            MappingRetriever(), escalation_cost=60.0, random_seed=3
        )
        subgoals = [{"id": index, "statement": f"uncovered goal {index}"} for index in range(4)]
        result = asyncio.run(manager.schedule_and_retrieve(subgoals, total_compute_budget=85.0))

        self.assertTrue(result.success)
        self.assertLessEqual(result.total_cost_used, 85.0 + 1e-9)
        self.assertEqual(sum(len(item.selected_arm_keys) for item in result.subgoal_candidates), 1)
        self.assertAlmostEqual(sum(result.budget_distribution.values()), 85.0)
        self.assertTrue(all(item.gap_flag for item in result.subgoal_candidates))

    def test_each_subgoal_gets_a_frontier_arm_when_floors_fit(self):
        manager = PGTM.ParallelGlobalTacticsManager(strong_retriever(), random_seed=4)
        subgoals = [
            {
                "id": index,
                "natural_language": "addition commutes",
                "formal_statement": "⊢ ∀ a b : Nat, a + b = b + a",
            }
            for index in range(3)
        ]
        result = asyncio.run(manager.schedule_and_retrieve(subgoals, total_compute_budget=90.0))
        self.assertTrue(all(item.selected_arm_keys for item in result.subgoal_candidates))
        self.assertLessEqual(result.total_cost_used, 90.0)

    def test_cold_start_indices_are_finite_and_not_saturated(self):
        manager = PGTM.ParallelGlobalTacticsManager(strong_retriever())
        manager.round = 1
        candidate = PGTM.RelevantCandidate(
            "Nat.add_comm", "a + b = b + a", "lemma", 0.95, 0, family="Nat"
        )
        arms = manager._build_arms([candidate], ["exact"], "⊢ a + b = b + a")
        vectors = manager._index_vectors("ctx", arms)
        values = [value for vector in vectors.values() for value in vector]
        self.assertTrue(all(math.isfinite(value) for value in values))
        self.assertGreater(max(values), 1.0)
        self.assertNotEqual(vectors[arms[0].key], vectors[PGTM.ESCALATION_ARM])

    def test_feedback_updates_discounted_memory(self):
        manager = PGTM.ParallelGlobalTacticsManager(strong_retriever(), random_seed=5)
        result = asyncio.run(
            manager.schedule_and_retrieve(
                [{
                    "natural_language": "addition commutes",
                    "formal_statement": "⊢ ∀ a b : Nat, a + b = b + a",
                }],
                total_compute_budget=50.0,
            )
        )
        schedule = result.subgoal_candidates[0]
        chosen = schedule.selected_arm_keys[0]
        key = f"{schedule.fingerprint}::{chosen}"
        before = manager.memory[key][0].mean
        manager.record_verifier_feedback(result, success=True)
        after = manager.memory[key][0].mean

        self.assertGreater(after, before)


if __name__ == "__main__":
    unittest.main()
