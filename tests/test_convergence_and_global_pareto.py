from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import re
import shutil
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


CONVERGENCE = _load_module(
    "qedai_convergence_under_test",
    ROOT / "backend" / "src" / "steps" / "convergence_matcher.py",
)
PARETO = _load_module(
    "qedai_global_pareto_under_test",
    ROOT / "backend" / "src" / "steps" / "pareto_filter.py",
)


def candidate(
    tactic: str,
    *,
    confidence: float = 0.8,
    vector=(0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8),
    formal_statement: str = "True",
    dependencies=(),
):
    return SimpleNamespace(
        verified=True,
        tactics=[tactic],
        confidence_score=confidence,
        score_vector=tuple(vector),
        formal_statement=formal_statement,
        natural_language_statement="prove the formal subgoal",
        dependencies=list(dependencies),
        hypotheses=[],
        used_lemma_indices=[],
        repair_distance=max(0.0, 1.0 - float(vector[6])),
        repeated_error_penalty=0.0,
        semantic_faithfulness=float(vector[1]),
        lemma_relevance=float(vector[3]),
        tactic_reliability=float(vector[4]),
        proof_simplicity=float(vector[5]),
        repairability=float(vector[6]),
    )


class ScriptedAssemblyVerifier:
    """Models the Lean boundary while exposing code/order to unit tests."""

    def __init__(self):
        self.calls = []

    async def verify(self, lean_code: str, require_closed: bool):
        self.calls.append((lean_code, require_closed))
        if "bad_tactic" in lean_code:
            return CONVERGENCE.AssemblyVerification(
                False, False, "", 0, ("type_mismatch",), "error: type mismatch", 0.01
            )

        have_ids = re.findall(r"have qedai_sg_(\d+)", lean_code)
        material = "|".join(have_ids)
        state_hash = hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
        if require_closed:
            closed = "exact qedai_sg_2" in lean_code or (
                "qedai_sg_2" not in lean_code and "exact qedai_sg_1" in lean_code
            )
            return CONVERGENCE.AssemblyVerification(
                closed,
                closed,
                state_hash if closed else "",
                0 if closed else 1,
                () if closed else ("unsolved_goals",),
                "" if closed else "error: unsolved goals",
                0.01,
            )
        return CONVERGENCE.AssemblyVerification(
            True, False, state_hash, 1, ("unsolved_goals",), "error: unsolved goals", 0.01
        )


class CrashingAssemblyVerifier:
    async def verify(self, lean_code: str, require_closed: bool):
        raise RuntimeError("Lean worker disappeared")


class TestConvergenceMatcher(unittest.TestCase):
    def test_root_normalization_preserves_attributes_and_replaces_old_proof(self):
        program = CONVERGENCE._normalize_root_program(
            "@[simp] theorem attributed_root : True := by\n  trivial"
        )
        self.assertTrue(program.declaration.startswith("@[simp] theorem"))
        self.assertEqual(CONVERGENCE._extract_goal_type(program.declaration), "True")
        self.assertNotIn("trivial", program.declaration)

    def test_dependency_order_and_every_seam_are_verifier_gated(self):
        verifier = ScriptedAssemblyVerifier()
        matcher = CONVERGENCE.ConvergenceMatcher(
            verifier=verifier,
            beam_size=4,
            max_verification_calls=20,
            max_candidates_per_subgoal=3,
        )
        candidates = {
            1: [candidate("bad_tactic", confidence=0.99), candidate("exact True.intro")],
            2: [candidate("exact True.intro", dependencies=(1,))],
        }
        specs = {
            1: {"formal_statement": "True", "dependencies": []},
            2: {"formal_statement": "True", "dependencies": [1]},
        }

        result = asyncio.run(
            matcher.match_and_stitch("True", candidates, [], subgoal_specs=specs)
        )

        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.proof_chains[0].subgoal_proof_indices, {1: 1, 2: 0})
        self.assertTrue(result.proof_chains[0].prefix_verified)
        self.assertTrue(result.proof_chains[0].full_verified)
        self.assertGreaterEqual(result.pruned_prefixes, 1)
        self.assertGreaterEqual(result.prefix_verification_calls, 3)
        self.assertGreaterEqual(result.full_verification_calls, 1)
        complete = result.proof_chains[0].complete_proof
        self.assertLess(complete.index("have qedai_sg_1"), complete.index("have qedai_sg_2"))
        self.assertIn("exact qedai_sg_2", complete)

    def test_cyclic_planner_dependencies_fail_before_verification(self):
        verifier = ScriptedAssemblyVerifier()
        matcher = CONVERGENCE.ConvergenceMatcher(verifier=verifier)
        result = asyncio.run(
            matcher.match_and_stitch(
                "True",
                {1: [candidate("exact True.intro")], 2: [candidate("exact True.intro")]},
                [],
                subgoal_specs={
                    1: {"formal_statement": "True", "dependencies": [2]},
                    2: {"formal_statement": "True", "dependencies": [1]},
                },
            )
        )
        self.assertFalse(result.success)
        self.assertIn("cycle", result.error_message.lower())
        self.assertEqual(verifier.calls, [])

    def test_invalid_import_is_rejected_before_search(self):
        verifier = ScriptedAssemblyVerifier()
        matcher = CONVERGENCE.ConvergenceMatcher(verifier=verifier)
        result = asyncio.run(
            matcher.match_and_stitch(
                "True",
                {1: [candidate("exact True.intro")]},
                ["Mathlib; #eval 1"],
                subgoal_specs={1: {"formal_statement": "True", "dependencies": []}},
            )
        )
        self.assertFalse(result.success)
        self.assertIn("Invalid Lean import", result.error_message)
        self.assertEqual(verifier.calls, [])

    def test_verifier_crash_is_structured_and_never_admitted(self):
        matcher = CONVERGENCE.ConvergenceMatcher(verifier=CrashingAssemblyVerifier())
        result = asyncio.run(
            matcher.match_and_stitch(
                "True",
                {1: [candidate("exact True.intro")]},
                [],
                subgoal_specs={1: {"formal_statement": "True", "dependencies": []}},
            )
        )
        self.assertFalse(result.success)
        self.assertIn("subgoal 1: infrastructure_error", result.structured_failures)

    def test_lazy_search_obeys_verification_budget_without_cartesian_product(self):
        verifier = ScriptedAssemblyVerifier()
        matcher = CONVERGENCE.ConvergenceMatcher(
            verifier=verifier,
            beam_size=2,
            max_candidates_per_subgoal=4,
            max_verification_calls=10,
        )
        candidates = {
            subgoal_id: [
                candidate(f"exact True.intro -- sg{subgoal_id}-candidate{index}")
                for index in range(4)
            ]
            for subgoal_id in range(1, 5)
        }
        specs = {
            subgoal_id: {"formal_statement": "True", "dependencies": []}
            for subgoal_id in candidates
        }

        result = asyncio.run(
            matcher.match_and_stitch("True", candidates, [], subgoal_specs=specs)
        )

        self.assertLessEqual(result.total_combinations_explored, 10)
        self.assertLessEqual(
            result.prefix_verification_calls + result.full_verification_calls,
            10,
        )
        self.assertLess(result.total_combinations_explored, 4**4)
        self.assertTrue(result.budget_exhausted)
        first_layer_codes = [code for code, _ in verifier.calls[:4]]
        self.assertTrue(all("have qedai_sg_1" in code for code in first_layer_codes))
        self.assertTrue(all("have qedai_sg_2" not in code for code in first_layer_codes))

    @unittest.skipUnless(shutil.which("lean"), "Lean executable is unavailable")
    def test_real_lean_prefix_and_clean_full_assembly(self):
        temp_dir = ROOT / ".convergence_test_tmp"
        verifier = CONVERGENCE.SubprocessAssemblyVerifier(
            workspace_dir=str(ROOT),
            lean_command=["lean"],
            timeout_seconds=20,
            temp_dir=str(temp_dir),
        )
        matcher = CONVERGENCE.ConvergenceMatcher(
            verifier=verifier,
            beam_size=2,
            max_verification_calls=8,
        )
        result = asyncio.run(
            matcher.match_and_stitch(
                """def QedaiConvergenceTestP : Prop := True

theorem source_theorem : QedaiConvergenceTestP := by
  exact True.intro
""",
                {
                    1: [
                        candidate(
                            "exact True.intro",
                            formal_statement="QedaiConvergenceTestP",
                        )
                    ]
                },
                [],
                subgoal_specs={
                    1: {
                        "formal_statement": "QedaiConvergenceTestP",
                        "dependencies": [],
                    }
                },
            )
        )
        self.assertTrue(result.success, result.structured_failures)
        self.assertTrue(result.proof_chains[0].full_verified)
        self.assertIn("def QedaiConvergenceTestP", result.proof_chains[0].complete_proof)
        try:
            temp_dir.rmdir()
        except OSError:
            pass


def proof_chain(
    chain_id: int,
    proof: str,
    candidate_index: int,
    *,
    verified: bool = True,
    proof_length: int = 3,
    repair_distance: float = 0.1,
    import_cost: float = 0.0,
    signature=("rfl",),
):
    return CONVERGENCE.ProofChain(
        chain_id=chain_id,
        subgoal_proof_indices={1: candidate_index},
        complete_proof=proof,
        proof_length=proof_length,
        estimated_success_likelihood=0.8,
        composition_time=0.1,
        objective_vector=(1.0,) * 9,
        prefix_verified=verified,
        full_verified=verified,
        unresolved_goals=0 if verified else 1,
        repair_distance=repair_distance,
        import_cost=import_cost,
        tactic_signature=tuple(signature),
    )


class TestGlobalParetoFilter(unittest.TestCase):
    def test_nine_objective_frontier_rejects_unverified_deduplicates_and_dominated(self):
        strong = candidate("rfl", vector=(1.0, 0.95, 0.9, 0.95, 0.95, 0.95, 0.95))
        weak = candidate("aesop", vector=(1.0, 0.30, 0.3, 0.30, 0.30, 0.30, 0.30))
        chains = [
            proof_chain(10, "theorem a : True := by\n  trivial", 0),
            proof_chain(
                11,
                "theorem b : True := by\n  first | trivial | trivial",
                1,
                proof_length=30,
                repair_distance=3.0,
                import_cost=4.0,
                signature=("aesop",),
            ),
            proof_chain(12, "theorem a : True := by\n  trivial", 0),
            proof_chain(13, "theorem rejected : True := by\n  trivial", 0, verified=False),
        ]
        filter_ = PARETO.ParetoFrontierFilter(max_pareto_candidates=10)

        result = filter_.filter_proofs(chains, {1: [strong, weak]})

        self.assertTrue(result.success, result.error_message)
        self.assertEqual([chain_id for chain_id, _ in result.pareto_optimal_proofs], [10])
        self.assertEqual(result.dominated_count, 1)
        self.assertEqual(result.deduplicated_count, 1)
        self.assertEqual(result.hard_rejected_count, 1)
        self.assertEqual(result.filtered_count, 3)
        metrics = result.pareto_optimal_proofs[0][1]
        self.assertEqual(len(metrics.objective_vector), 9)
        self.assertAlmostEqual(sum(result.budget_allocations.values()), 1.0)

    def test_capacity_uses_diverse_true_frontier_without_dominated_backfill(self):
        tradeoffs = [
            candidate("alpha", vector=(1.0, 0.9, 0.8, 0.2, 0.7, 0.7, 0.7)),
            candidate("beta", vector=(1.0, 0.2, 0.8, 0.9, 0.7, 0.7, 0.7)),
            candidate("gamma", vector=(1.0, 0.6, 0.8, 0.6, 0.7, 0.7, 0.7)),
            candidate("dominated", vector=(1.0, 0.1, 0.8, 0.1, 0.7, 0.7, 0.7)),
        ]
        chains = [
            proof_chain(
                index,
                f"theorem p{index} : True := by\n  trivial -- {index}",
                index,
                signature=(tactic.tactics[0],),
            )
            for index, tactic in enumerate(tradeoffs)
        ]
        filter_ = PARETO.ParetoFrontierFilter(max_pareto_candidates=2)

        result = filter_.filter_proofs(chains, {1: tradeoffs})

        selected_ids = {chain_id for chain_id, _ in result.pareto_optimal_proofs}
        self.assertEqual(len(selected_ids), 2)
        self.assertNotIn(3, selected_ids)
        self.assertEqual(result.dominated_count, 1)
        self.assertEqual(result.capacity_truncated_count, 1)

    def test_weight_schema_is_exact_and_validated(self):
        weights = {name: 0.0 for name in PARETO.GLOBAL_OBJECTIVES}
        with self.assertRaises(ValueError):
            PARETO.ParetoFrontierFilter(weights=weights)
        with self.assertRaises(ValueError):
            PARETO.ParetoFrontierFilter(weights={"not_in_the_paper": 1.0})
        with self.assertRaises(ValueError):
            PARETO.ParetoFrontierFilter(
                budget_coefficients={"not_in_the_paper": 1.0}
            )


if __name__ == "__main__":
    unittest.main()
