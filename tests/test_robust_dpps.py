from __future__ import annotations

import asyncio
import importlib.util
import shutil
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


MODULE_PATH = Path(__file__).resolve().parents[1] / "backend" / "src" / "steps" / "dpps.py"
SPEC = importlib.util.spec_from_file_location("qedai_dpps_under_test", MODULE_PATH)
DPPS = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = DPPS
SPEC.loader.exec_module(DPPS)


class ScriptedExecutor:
    def __init__(self, formalization_error=False, close_on="rfl"):
        self.formalization_error = formalization_error
        self.close_on = close_on
        self.calls = []

    async def preflight(self, package):
        return await self.execute(package, ())

    async def execute(self, package, actions):
        actions = tuple(actions)
        self.calls.append(actions)
        if not actions:
            if self.formalization_error:
                error = DPPS.StructuredLeanError("syntax_error", "invalid theorem statement")
                return DPPS.LeanExecutionResult(False, False, (), "bad", [error], "error: invalid", 0.01)
            return DPPS.LeanExecutionResult(True, False, ("⊢ 1 = 1",), "root", [], "unsolved goals", 0.01)
        if actions[-1] == self.close_on:
            return DPPS.LeanExecutionResult(True, True, (), "closed", [], "", 0.01)
        if actions[-1] == "simp":
            return DPPS.LeanExecutionResult(True, False, ("⊢ True",), "simplified", [], "unsolved goals", 0.01)
        error = DPPS.StructuredLeanError("type_mismatch", "action rejected", actions[-1])
        return DPPS.LeanExecutionResult(False, False, (), "rejected", [error], "error: type mismatch", 0.01)


class NeverProgressExecutor:
    def __init__(self):
        self.calls = 0

    async def preflight(self, package):
        return await self.execute(package, ())

    async def execute(self, package, actions):
        self.calls += 1
        if not actions:
            return DPPS.LeanExecutionResult(True, False, ("⊢ P",), "root", [], "unsolved goals", 0.01)
        error = DPPS.StructuredLeanError("failed_rewrite", "no progress", actions[-1])
        return DPPS.LeanExecutionResult(False, False, (), "failure", [error], "error: tactic failed", 0.01)


def package_dict(**overrides):
    package = {
        "subgoal_id": 3,
        "natural_language_statement": "one equals one",
        "formal_statement": "1 = 1",
        "hypotheses": [],
        "dependencies": [],
        "imports": [],
        "lemmas": [{"id": "Eq.refl", "statement": "a = a", "relevance_score": 0.9}],
        "tactics": ["rfl"],
        "compute_budget": 20.0,
        "priority_score": 0.9,
        "gap_flag": False,
        "pgtm_fingerprint": "equality|ctx",
        "pgtm_arm_keys": ["exact|Eq"],
    }
    package.update(overrides)
    return package


class TestRobustDPPS(unittest.TestCase):
    def test_architecture_profiles_match_the_four_deployment_options(self):
        expected = {
            "premium_heat": ("premium_api_llm", "none", "heat"),
            "qwen_schwarz_heat": ("qwen", "proof_schwarz", "heat"),
            "premium_schwarz": ("premium_api_llm", "proof_schwarz", "proof_schwarz"),
            "qwen_schwarz": ("qwen", "proof_schwarz", "proof_schwarz"),
        }
        actual = {
            name: (profile.proposal_family, profile.proposal_adapter, profile.graph_backend)
            for name, profile in DPPS.DPPS_ARCHITECTURE_PROFILES.items()
        }
        self.assertEqual(actual, expected)

    def test_heat_profile_requires_checkpoint_or_explicit_fallback(self):
        with self.assertRaises((ValueError, FileNotFoundError, RuntimeError, ImportError)):
            DPPS.DistributedParallelProofSearch(
                None,
                architecture_profile="premium_heat",
                allow_encoder_fallback=False,
            )

        search = DPPS.DistributedParallelProofSearch(
            None,
            architecture_profile="premium_heat",
            allow_encoder_fallback=True,
        )
        self.assertIsInstance(search.graph_encoder, DPPS.HeuristicLFHGTEncoder)
        self.assertTrue(search.encoder_warnings)

    def test_proof_schwarz_profile_accepts_protocol_implementation(self):
        class SchwarzEncoder:
            def score_actions(self, graph, state, actions, package):
                return {action: 0.75 for action in actions}

        encoder = SchwarzEncoder()
        search = DPPS.DistributedParallelProofSearch(
            None,
            architecture_profile="qwen_schwarz",
            proof_schwarz_encoder=encoder,
            allow_encoder_fallback=False,
        )
        self.assertIs(search.graph_encoder, encoder)

    def test_subgoal_package_preserves_planner_and_pgtm_context(self):
        package = DPPS.SubgoalPackage.from_mapping(
            package_dict(imports=["import Mathlib.Algebra.Group", "Mathlib.Tactic"]), 0
        )
        self.assertEqual(package.subgoal_id, 3)
        self.assertEqual(package.imports, ["Mathlib.Algebra.Group", "Mathlib.Tactic"])
        self.assertEqual(package.pgtm_fingerprint, "equality|ctx")
        self.assertEqual(package.pgtm_arm_keys, ["exact|Eq"])

    def test_explicit_handoff_keeps_planner_structure_and_pgtm_enrichment(self):
        planner_subgoal = {
            "id": 7,
            "natural_language": "Planner NL statement",
            "formal_statement": "n + 0 = n",
            "hypotheses": ["n : Nat"],
            "dependencies": [2],
        }
        pgtm_candidates = SimpleNamespace(
            subgoal_id=7,
            # These copies are deliberately stale; Planner must remain authoritative.
            natural_language_statement="stale PGTM NL",
            formal_statement="False",
            hypotheses=["stale : False"],
            dependencies=[99],
            imports=["Mathlib.Data.Nat.Basic"],
            lemmas=[
                SimpleNamespace(
                    id="Nat.add_zero",
                    statement="n + 0 = n",
                    type="lemma",
                    relevance_score=0.98,
                    rank=0,
                    retrieval_method="hybrid",
                    source="Mathlib/Data/Nat/Basic.lean",
                    confidence=0.95,
                    family="Nat",
                )
            ],
            tactics=[SimpleNamespace(statement="simpa using Nat.add_zero n")],
            compute_budget=45.0,
            priority_score=0.87,
            gap_flag=True,
            fingerprint="nat-add-zero|ctx",
            selected_arm_keys=["exact|Nat"],
        )

        package = DPPS.SubgoalPackage.from_planner_and_pgtm(
            planner_subgoal,
            pgtm_candidates,
            fallback_imports=["Mathlib"],
        )

        self.assertEqual(package.natural_language_statement, "Planner NL statement")
        self.assertEqual(package.formal_statement, "n + 0 = n")
        self.assertEqual(package.hypotheses, ["n : Nat"])
        self.assertEqual(package.dependencies, [2])
        self.assertEqual(package.imports, ["Mathlib.Data.Nat.Basic"])
        self.assertEqual(package.lemmas[0]["id"], "Nat.add_zero")
        self.assertEqual(package.tactics, ["simpa using Nat.add_zero n"])
        self.assertEqual(package.compute_budget, 45.0)
        self.assertTrue(package.gap_flag)
        self.assertEqual(package.pgtm_fingerprint, "nat-add-zero|ctx")
        self.assertEqual(package.pgtm_arm_keys, ["exact|Nat"])
        self.assertEqual(package.source_lineage, ("proof_planner", "pgtm"))

    def test_explicit_handoff_rejects_crossed_subgoal_packages(self):
        planner_subgoal = {"id": 3, "formal_statement": "True"}
        pgtm_candidates = SimpleNamespace(subgoal_id=4)
        with self.assertRaisesRegex(ValueError, "subgoal mismatch"):
            DPPS.SubgoalPackage.from_planner_and_pgtm(
                planner_subgoal,
                pgtm_candidates,
            )

    def test_forbidden_placeholder_is_rejected_before_lean(self):
        executor = DPPS.SubprocessLeanExecutor(lean_command=["command-that-must-not-run"])
        package = DPPS.SubgoalPackage.from_mapping(package_dict(), 0)
        result = asyncio.run(executor.execute(package, ["exact sorry"]))
        self.assertFalse(result.accepted)
        self.assertEqual(result.errors[0].category, "syntax_error")

    def test_incremental_search_returns_only_clean_verified_proof(self):
        executor = ScriptedExecutor()
        feedback = []

        def record(event):
            feedback.append(event)

        search = DPPS.DistributedParallelProofSearch(
            llm_formalizer=None,
            num_candidates=1,
            beam_size=4,
            iteration_limit=3,
            lean_executor=executor,
            feedback_callback=record,
        )
        result = asyncio.run(search.search_proofs([package_dict()]))

        self.assertTrue(result.success, result.error_message)
        proof = result.subgoal_proofs[3][0]
        self.assertTrue(proof.verified)
        self.assertEqual(proof.tactics, ["rfl"])
        self.assertEqual(len(proof.score_vector), len(DPPS.DPPS_OBJECTIVES))
        self.assertEqual(len(proof.score_vector), 7)
        self.assertGreaterEqual(executor.calls.count(("rfl",)), 2)  # transition + clean reconstruction
        self.assertGreater(result.graph_statistics[3]["nodes"], 3)
        self.assertTrue(any(event["closed"] for event in feedback))

    def test_formalization_error_is_returned_to_planner_boundary(self):
        search = DPPS.DistributedParallelProofSearch(None, lean_executor=ScriptedExecutor(formalization_error=True))
        result = asyncio.run(search.search_proofs([package_dict()]))
        self.assertFalse(result.success)
        self.assertEqual(result.formalization_errors[3].category, "formalization_error")
        self.assertNotIn(3, result.subgoal_proofs)

    def test_verification_call_budget_is_hard(self):
        executor = NeverProgressExecutor()
        search = DPPS.DistributedParallelProofSearch(
            None,
            lean_executor=executor,
            max_verification_calls_per_subgoal=50,
            verification_cost=1.0,
            iteration_limit=10,
        )
        result = asyncio.run(search.search_proofs([package_dict(compute_budget=3.0)]))
        self.assertLessEqual(result.total_verification_calls, 3)

    def test_stagnation_refreshes_retrieval_and_preserves_structured_errors(self):
        refreshes = []

        def refresh(package, goals):
            refreshes.append((package.subgoal_id, goals))
            return [{"id": "New.lemma", "statement": "P", "relevance_score": 0.8}]

        search = DPPS.DistributedParallelProofSearch(
            None,
            lean_executor=NeverProgressExecutor(),
            retrieval_refresh_callback=refresh,
            iteration_limit=2,
        )
        result = asyncio.run(search.search_proofs([package_dict(gap_flag=True)]))
        categories = {error.category for error in result.structured_failures[3]}
        self.assertIn("failed_rewrite", categories)
        self.assertIn("premise_gap", categories)
        self.assertTrue(refreshes)

    def test_pareto_beam_deduplicates_states_and_keeps_tradeoffs(self):
        base = dict(goals=("g",), actions=("a",), verifier_distance=1.0, total_cost=1.0, depth=1)
        states = [
            DPPS.SearchState("same", score_vector=(0.9, 0.2, 0.8, 0.8, 0.8, 0.8, 0.8), scalar_score=0.55, **base),
            DPPS.SearchState("same", score_vector=(0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2), scalar_score=0.20, **base),
            DPPS.SearchState("other", score_vector=(0.2, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8), scalar_score=0.55, **base),
            DPPS.SearchState("dominated", score_vector=(0.1, 0.1, 0.7, 0.7, 0.7, 0.7, 0.7), scalar_score=0.10, **base),
        ]
        beam = DPPS._select_diverse_pareto_beam(states, 10)
        self.assertEqual({state.state_hash for state in beam}, {"same", "other"})

    def test_pareto_beam_rejects_malformed_objective_vectors(self):
        malformed = DPPS.SearchState(
            "bad",
            goals=("g",),
            actions=("a",),
            score_vector=(0.5, 0.5),
            scalar_score=0.5,
            verifier_distance=1.0,
            total_cost=1.0,
            depth=1,
        )
        with self.assertRaises(ValueError):
            DPPS._select_diverse_pareto_beam([malformed], 1)

        malformed.score_vector = (1.1,) * len(DPPS.DPPS_OBJECTIVES)
        with self.assertRaises(ValueError):
            DPPS._select_diverse_pareto_beam([malformed], 1)

    def test_error_parser_uses_white_paper_taxonomy(self):
        errors = DPPS._parse_lean_errors("error: unknown identifier 'foo'\nerror: unsolved goals\n⊢ P", "exact foo")
        self.assertEqual({error.category for error in errors}, {"unknown_identifier", "unsolved_goals"})

    def test_error_and_repair_history_are_typed_graph_evidence(self):
        search = DPPS.DistributedParallelProofSearch(None, lean_executor=ScriptedExecutor())
        package = DPPS.SubgoalPackage.from_mapping(package_dict(), 0)
        graph = search._initial_graph(package)
        parent = DPPS.SearchState("root", ("goal",), (), (), 0.0, 1.0, 0.0, 0)
        action_id = search._record_action(graph, parent, "rw [Eq.refl]", 0.5)
        error = DPPS.StructuredLeanError("failed_rewrite", "pattern missing", "rw [Eq.refl]")
        search._record_failure(graph, action_id, [error])
        search._record_repair_candidates(graph, [error], ["simp"])
        self.assertIn("fails_with", {edge.kind for edge in graph.edges})
        self.assertIn("repaired_by", {edge.kind for edge in graph.edges})
        self.assertTrue(any(node.kind == "repair" for node in graph.nodes.values()))

    @unittest.skipUnless(shutil.which("lean"), "Lean executable is unavailable")
    def test_real_lean_transition_and_clean_close(self):
        root = Path(__file__).resolve().parents[1]
        temp_dir = root / ".dpps_test_tmp"
        executor = DPPS.SubprocessLeanExecutor(
            workspace_dir=str(root),
            lean_command=["lean"],
            timeout_seconds=20,
            temp_dir=str(temp_dir),
        )
        package = DPPS.SubgoalPackage.from_mapping(package_dict(), 0)
        initial = asyncio.run(executor.preflight(package))
        closed = asyncio.run(executor.execute(package, ["rfl"]))
        self.assertTrue(initial.accepted, initial.output)
        self.assertFalse(initial.closed)
        self.assertTrue(closed.closed, closed.output)
        try:
            temp_dir.rmdir()
        except OSError:
            pass

    @unittest.skipUnless(shutil.which("lean"), "Lean executable is unavailable")
    def test_real_lean_end_to_end_dpps_search(self):
        root = Path(__file__).resolve().parents[1]
        temp_dir = root / ".dpps_test_tmp"
        executor = DPPS.SubprocessLeanExecutor(
            workspace_dir=str(root),
            lean_command=["lean"],
            timeout_seconds=20,
            temp_dir=str(temp_dir),
        )
        search = DPPS.DistributedParallelProofSearch(
            None,
            num_candidates=1,
            beam_size=2,
            iteration_limit=2,
            max_verification_calls_per_subgoal=4,
            lean_executor=executor,
        )
        result = asyncio.run(search.search_proofs([package_dict(compute_budget=4.0)]))
        self.assertTrue(result.success, result.structured_failures)
        self.assertTrue(result.subgoal_proofs[3][0].verified)
        self.assertTrue(result.subgoal_proofs[3][0].tactics)
        self.assertLessEqual(result.total_verification_calls, 4)
        try:
            temp_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    unittest.main()
