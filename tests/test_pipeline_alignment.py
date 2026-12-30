"""Contract tests for the canonical QEDAI runtime and Lean trust boundary."""

import re
import asyncio
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.src.planner.proof_planner import ProofPlanner
from backend.src.steps.pgtm import ParallelGlobalTacticsManager, RelevantCandidate
from backend.src.verifier.lean_verifier import LeanVerifier, forbidden_trust_tokens


ROOT = Path(__file__).resolve().parents[1]


class TestPlannerPGTMContract(unittest.TestCase):
    def setUp(self) -> None:
        self.planner = ProofPlanner.__new__(ProofPlanner)

    def test_planner_preserves_paired_nl_lean_context_and_dependencies(self) -> None:
        response = """
SG1:
NL: Establish the base equality.
LEAN: n + 0 = n
HYPOTHESES: n : Nat
DEPENDS: none
DIFFICULTY: 1

SG2:
NL: Use the base equality in the target.
LEAN: n + 0 + 0 = n
HYPOTHESES: n : Nat
DEPENDS: SG1
DIFFICULTY: 2
"""
        subgoals = self.planner._parse_subgoals(response, "theorem root : True")

        self.assertEqual(len(subgoals), 2)
        self.assertEqual(subgoals[0]["natural_language"], "Establish the base equality.")
        self.assertEqual(subgoals[0]["formal_statement"], "n + 0 = n")
        self.assertEqual(subgoals[0]["hypotheses"], ["n : Nat"])
        self.assertEqual(subgoals[1]["dependencies"], [0])
        self.assertEqual(subgoals[1]["difficulty"], 0.4)

    def test_atomic_fallback_uses_root_lean_statement(self) -> None:
        root = "theorem qedai_root : True := by trivial"
        subgoals = self.planner._parse_subgoals("unstructured response", root)
        self.assertEqual(subgoals[0]["formal_statement"], root)
        self.assertNotEqual(subgoals[0]["statement"], "Prove the main goal.")

    def test_planner_does_not_hide_model_api_failure_as_atomic_subgoal(self) -> None:
        class FailedFormalizer:
            async def complete(self, *args, **kwargs):
                raise RuntimeError("401 Missing Authentication header")

            async def formalize_problem(self, *args, **kwargs):
                return SimpleNamespace(
                    lean_skeleton="",
                    confidence_score=0.0,
                    error_message="401 Missing Authentication header",
                )

        self.planner.config = SimpleNamespace(model_name="test-model")
        self.planner.llm_formalizer = FailedFormalizer()
        self.planner.logger = SimpleNamespace(info=lambda *args, **kwargs: None)
        formalization = SimpleNamespace(
            lean_skeleton="theorem root : True := by",
        )

        with self.assertRaisesRegex(RuntimeError, "Proof Planner LLM failed"):
            asyncio.run(self.planner._neuro_symbolic_planning(formalization))

    def test_pgtm_adds_only_unambiguous_mathlib_import_evidence(self) -> None:
        candidates = [
            RelevantCandidate("a", "A", "lemma", 0.9, 0, source="Mathlib/Algebra/Group/Basic.lean"),
            RelevantCandidate("b", "B", "lemma", 0.8, 1, source="Abstract Algebra"),
        ]
        imports = ParallelGlobalTacticsManager._import_evidence(
            {"required_imports": ["Mathlib.Data.Nat.Basic"]},
            candidates,
        )
        self.assertEqual(
            imports,
            ["Mathlib.Data.Nat.Basic", "Mathlib.Algebra.Group.Basic"],
        )


class TestStrictLeanBoundary(unittest.TestCase):
    def test_forbidden_scanner_ignores_comments_and_strings(self) -> None:
        source = '''
-- the word sorry in a comment is harmless
def message := "admit is text"
theorem safe : True := by trivial
'''
        self.assertEqual(forbidden_trust_tokens(source), [])
        self.assertEqual(forbidden_trust_tokens("theorem bad : True := by sorry"), ["sorry"])

    def test_forbidden_construct_is_rejected_before_process_execution(self) -> None:
        verifier = LeanVerifier(SimpleNamespace(lean_executable="must-not-run"))
        with patch("backend.src.verifier.lean_verifier.subprocess.run") as run:
            result = asyncio.run(verifier.verify_proof("theorem bad : True := by admit"))
        self.assertFalse(result.success)
        self.assertEqual(result.errors[0]["type"], "forbidden_construct")
        run.assert_not_called()

    def test_missing_mathlib_fails_without_source_rewrite_or_fallback(self) -> None:
        verifier = LeanVerifier(SimpleNamespace(lean_executable="lean"))
        failure = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout=b"",
            stderr=b"error: unknown package 'Mathlib'",
        )
        with patch(
            "backend.src.verifier.lean_verifier.subprocess.run",
            return_value=failure,
        ) as run:
            result = asyncio.run(
                verifier.verify_proof("import Mathlib\nexample : True := by trivial")
            )
        self.assertFalse(result.success)
        self.assertEqual(run.call_count, 1)
        command = run.call_args.args[0]
        self.assertEqual(command[:3], ["lake", "env", "lean"])


class TestRuntimeEntrypoints(unittest.TestCase):
    def test_orchestrator_handoffs_are_in_canonical_order(self) -> None:
        source = (ROOT / "backend/src/core/qedai_orchestrator.py").read_text(
            encoding="utf-8"
        )
        markers = [
            "self.planning_step.plan_proof(",
            "self.pgtm.schedule_and_retrieve(",
            "self.dpps.search_proofs(",
            "self.convergence_matcher.match_and_stitch(",
            "self.pareto_filter.filter_proofs(",
            "self.error_repair.verify_repair_portfolio(",
        ]
        positions = [source.index(marker) for marker in markers]
        self.assertEqual(positions, sorted(positions))

    def test_dpps_merges_direct_planner_and_pgtm_inputs(self) -> None:
        source = (ROOT / "backend/src/core/qedai_orchestrator.py").read_text(
            encoding="utf-8"
        )
        # Every DPPS search (the sketch-gap search of V2 stage 5 and the classic
        # loop) is preceded by its own planner/PGTM merge.
        merges = [m.start() for m in re.finditer(r"SubgoalPackage\.from_planner_and_pgtm\(", source)]
        searches = [m.start() for m in re.finditer(r"self\.dpps\.search_proofs\(", source)]
        self.assertEqual(len(merges), len(searches))
        self.assertEqual(len(searches), 2)
        blocks = []
        for merge_position, search_position in zip(merges, searches):
            self.assertLess(merge_position, search_position)
            blocks.append(source[merge_position:search_position])
        # The classic loop merges the planner's subgoal with the cached PGTM package.
        merge_block = blocks[0]
        self.assertIn("planner_subgoals[subgoal_id]", merge_block)
        self.assertIn("pgtm_candidate_cache[subgoal_id]", merge_block)
        # The sketch-gap search (V2 stage 5) merges its one subgoal with a fresh PGTM round.
        self.assertIn("pgtm_result.subgoal_candidates[0]", blocks[1])

    def test_supported_entrypoints_do_not_import_legacy_pipeline(self) -> None:
        entrypoints = [
            "app.py",
            "main.py",
            "backend/main.py",
            "backend/src/web/server.py",
            "examples/simple_example.py",
        ]
        for relative in entrypoints:
            source = (ROOT / relative).read_text(encoding="utf-8")
            self.assertNotRegex(
                source,
                r"(?:from|import)\s+[^\n]*qedai_system",
                relative,
            )

    def test_docker_frontend_does_not_start_a_second_backend(self) -> None:
        source = (ROOT / "frontend/qed_engine_app.py").read_text(encoding="utf-8")
        self.assertNotIn("multiprocessing", source)
        self.assertNotIn("uvicorn", source)
        supervisor = (ROOT / "docker/supervisord.conf").read_text(encoding="utf-8")
        self.assertIn("uvicorn backend.main:app", supervisor)

    def test_solver_returns_the_clean_verified_source_on_success(self) -> None:
        source = (ROOT / "backend/api/solver.py").read_text(encoding="utf-8")
        self.assertIn("result.lean_proof\n                if result.success", source)
        self.assertIn('"formalized_statement": result.formalized_code', source)


if __name__ == "__main__":
    unittest.main()
