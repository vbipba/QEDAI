"""Contract tests for the leakage-safe miniF2F evaluator."""

import asyncio
from types import SimpleNamespace
import unittest

from benchmarks.minif2f.dataset import (
    DatasetValidationError,
    declaration_matches_reference,
    problem_from_row,
)
from benchmarks.minif2f.metrics import build_summary
from benchmarks.minif2f.runner import _run_attempt
from backend.src.utils.llm_usage import LLMUsageTracker


def fixture_row(**updates):
    row = {
        "id": "mathd_algebra_1",
        "split": "test",
        "header": "import Mathlib",
        "nl_statement": "Show that one equals one.",
        "nl_proof": "This solution must never reach QEDAI.",
        "formal_statement": "theorem mathd_algebra_1 : (1 : Nat) = 1 := sorry",
    }
    row.update(updates)
    return row


class TestMiniF2FDataset(unittest.TestCase):
    def test_problem_drops_solution_and_opens_only_the_proof_entry(self) -> None:
        problem = problem_from_row(fixture_row())
        self.assertNotIn("nl_proof", problem.__dataclass_fields__)
        self.assertNotIn("This solution", repr(problem))
        self.assertIn("theorem mathd_algebra_1", problem.formal_source)
        self.assertTrue(problem.formal_source.rstrip().endswith(":= by"))
        self.assertNotIn("sorry", problem.formal_source)
        self.assertEqual(
            problem.raw_declaration,
            "theorem mathd_algebra_1 : (1 : Nat) = 1",
        )

    def test_nonstandard_dataset_proof_is_rejected(self) -> None:
        row = fixture_row(
            formal_statement="theorem mathd_algebra_1 : (1 : Nat) = 1 := by rfl"
        )
        with self.assertRaises(DatasetValidationError):
            problem_from_row(row)

    def test_aimo_open_proof_entry_schema_is_supported(self) -> None:
        row = {
            "name": "mathd_algebra_2",
            "informal_prefix": "/-- Show that two equals two. -/\n",
            "formal_statement": (
                "import Mathlib\n\n"
                "theorem mathd_algebra_2 : (2 : Nat) = 2 := by\n"
            ),
        }
        problem = problem_from_row(row, "test")
        self.assertEqual(problem.dataset_id, "mathd_algebra_2")
        self.assertEqual(problem.natural_language, "Show that two equals two.")
        self.assertTrue(problem.formal_source.rstrip().endswith(":= by"))

    def test_raw_declaration_preserves_layout_for_lean_notation(self) -> None:
        row = fixture_row(
            id="mathd_numbertheory_3",
            nl_statement="Compute a finite sum.",
            formal_statement=(
                "theorem mathd_numbertheory_3 :\n"
                "    (∑ x in Finset.range 10, (x + 1) ^ 2) % 10 = 5 := sorry"
            ),
        )
        problem = problem_from_row(row)
        self.assertIn("\n    (∑ x ∈", problem.raw_declaration)
        self.assertNotIn("\n", problem.reference_declaration)
        self.assertEqual(
            problem.compatibility_transforms,
            ("legacy_big_operator_in_to_membership",),
        )

    def test_legacy_complex_abs_is_ported_to_current_norm(self) -> None:
        problem = problem_from_row(
            fixture_row(
                formal_statement=(
                    "theorem mathd_algebra_1 (a b : ℂ) : "
                    "Complex.abs (a - b) ≤ 2 := sorry"
                )
            )
        )
        self.assertIn("norm (a - b)", problem.raw_declaration)
        self.assertEqual(
            problem.compatibility_transforms,
            ("complex_abs_to_norm",),
        )

    def test_statement_guard_accepts_layout_but_rejects_target_drift(self) -> None:
        problem = problem_from_row(fixture_row())
        candidate = """import Mathlib

theorem mathd_algebra_1
    : (1 : Nat) = 1 := by
  rfl
"""
        drift = candidate.replace("= 1", "= 2")
        self.assertTrue(declaration_matches_reference(candidate, problem))
        self.assertFalse(declaration_matches_reference(drift, problem))


class TestBenchmarkMetrics(unittest.TestCase):
    def test_pass_at_k_and_statement_guard_metrics(self) -> None:
        catalogue = [
            {"key": "test/p1", "category": "algebra"},
            {"key": "test/p2", "category": "number_theory"},
        ]
        records = [
            {
                "problem_key": "test/p1",
                "attempt": 1,
                "benchmark_success": True,
                "pipeline_success": True,
                "statement_match": True,
                "final_verification_success": True,
                "wall_time_seconds": 2.0,
                "iterations": 1,
            },
            {
                "problem_key": "test/p1",
                "attempt": 2,
                "benchmark_success": False,
                "pipeline_success": True,
                "statement_match": False,
                "final_verification_success": False,
                "failure_category": "statement_mismatch",
                "wall_time_seconds": 4.0,
                "iterations": 2,
            },
            {
                "problem_key": "test/p2",
                "attempt": 1,
                "benchmark_success": False,
                "pipeline_success": False,
                "statement_match": False,
                "final_verification_success": False,
                "failure_category": "unsolved_goals",
                "wall_time_seconds": 6.0,
                "iterations": 2,
            },
            {
                "problem_key": "test/p2",
                "attempt": 2,
                "benchmark_success": False,
                "pipeline_success": False,
                "statement_match": False,
                "final_verification_success": False,
                "failure_category": "unsolved_goals",
                "wall_time_seconds": 8.0,
                "iterations": 2,
            },
        ]
        summary = build_summary(
            records,
            catalogue,
            attempts_requested=2,
            expected_split_size=2,
            mode="formal",
            split="test",
            pinned_dataset=True,
        )
        self.assertTrue(summary["official_eligible"])
        self.assertAlmostEqual(summary["overall"]["pass_at_k"]["pass@1"], 0.25)
        self.assertAlmostEqual(summary["overall"]["pass_at_k"]["pass@2"], 0.5)
        self.assertAlmostEqual(summary["overall"]["solve_rate"], 0.5)
        self.assertAlmostEqual(summary["overall"]["statement_match_rate"], 0.25)
        self.assertAlmostEqual(
            summary["overall"]["independent_lean_pass_rate"], 0.25
        )
        self.assertIsNone(summary["overall"]["estimated_cost_usd"])


class TestBenchmarkInstrumentation(unittest.TestCase):
    def test_usage_tracker_accepts_langchain_message_metadata(self) -> None:
        tracker = LLMUsageTracker()
        response = SimpleNamespace(
            generations=[
                [
                    SimpleNamespace(
                        message=SimpleNamespace(
                            usage_metadata={
                                "input_tokens": 10,
                                "output_tokens": 4,
                                "total_tokens": 14,
                            },
                            response_metadata={},
                        ),
                        generation_info=None,
                    )
                ]
            ],
            llm_output=None,
        )
        tracker.on_llm_end(response)
        usage = tracker.snapshot()
        self.assertTrue(usage.available)
        self.assertEqual(usage.calls, 1)
        self.assertEqual(usage.total_tokens, 14)


class TestStrictBenchmarkAcceptance(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _args() -> SimpleNamespace:
        return SimpleNamespace(
            mode="formal",
            max_iterations=1,
            model_name="test-model",
            multi_agent=False,
            problem_timeout=5.0,
            final_verification_timeout=5.0,
            input_price_per_million=None,
            output_price_per_million=None,
        )

    async def test_pipeline_success_is_rechecked_by_independent_lean_gate(self) -> None:
        problem = problem_from_row(fixture_row())
        proof = problem.formal_source.rstrip() + "\n  rfl\n"

        class Verifier:
            async def verify_proof(self, source, timeout=None):
                self.source = source
                self.timeout = timeout
                return SimpleNamespace(
                    success=False,
                    verification_time=0.25,
                    lean_output="error: independent verifier rejected proof",
                    error_message="independent verifier rejected proof",
                )

        class System:
            def __init__(self):
                self.lean_verifier = Verifier()

            def reset_adaptive_state(self):
                return None

            async def solve_problem(self, *args, **kwargs):
                return SimpleNamespace(
                    lean_proof=proof,
                    formalized_code=problem.formal_source,
                    success=True,
                    strategy={},
                    iterations=1,
                )

        system = System()
        record, returned_proof = await _run_attempt(system, problem, 1, self._args())
        self.assertEqual(returned_proof, proof)
        self.assertTrue(record["pipeline_success"])
        self.assertTrue(record["statement_match"])
        self.assertTrue(record["final_verification_attempted"])
        self.assertFalse(record["final_verification_success"])
        self.assertFalse(record["benchmark_success"])
        self.assertEqual(record["failure_category"], "strict_reverification_failed")
        self.assertEqual(system.lean_verifier.source, proof)

    async def test_a_timed_out_problem_keeps_the_telemetry_so_far(self) -> None:
        problem = problem_from_row(fixture_row())

        class System:
            def reset_adaptive_state(self):
                return None

            async def solve_problem(self, *args, **kwargs):
                await asyncio.sleep(5)

            def progress_snapshot(self):
                return {
                    "components_used": ["WholeProofStep", "SketchProveStep"],
                    "component_metrics": {"sketch": {"calls": 1, "sketches_valid": 1}},
                    "llm_calls": 3, "llm_usage_reported_calls": 3,
                    "input_tokens": 40, "output_tokens": 2, "total_tokens": 42,
                }

        args = self._args()
        args.problem_timeout = 0.05
        record, returned_proof = await _run_attempt(System(), problem, 1, args)
        self.assertEqual(returned_proof, "")
        self.assertTrue(record["timed_out"])
        self.assertFalse(record["benchmark_success"])
        self.assertEqual(record["failure_category"], "benchmark_timeout")
        self.assertEqual(record["components_used"], ["WholeProofStep", "SketchProveStep"])
        self.assertEqual(record["component_metrics"]["sketch"]["calls"], 1)
        self.assertEqual(record["total_tokens"], 42)
        self.assertTrue(record["token_usage_available"])


if __name__ == "__main__":
    unittest.main()
