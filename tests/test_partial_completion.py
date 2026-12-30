"""Partial-closure completion: verified subgoal islands, sorry holes, model finishes, Lean decides."""

import asyncio
import unittest
from types import SimpleNamespace

from backend.src.steps.convergence_matcher import build_partial_scaffold
from backend.src.steps.proof_completion import PartialProofCompleter

ROOT = "theorem foo (n : ℕ) (h : 0 < n) : n + 0 = n := by\n  sorry"


def candidate(*tactics, verified=True, score=0.8):
    return SimpleNamespace(
        verified=verified,
        tactics=list(tactics),
        confidence_score=score,
        score_vector=(score,) * 7,
    )


PLAN = {
    0: {"formal_statement": "0 < n + 0", "dependencies": []},
    1: {"formal_statement": "theorem qedai_dpps_subgoal_1 (n : ℕ) : n + 0 = n", "dependencies": [0]},
    2: {"formal_statement": "n ≤ n + 0", "dependencies": []},
}


class TestScaffold(unittest.TestCase):
    def test_islands_and_holes_follow_the_dependency_order(self):
        scaffold = build_partial_scaffold(
            ROOT,
            {1: [candidate("simp"), candidate("omega", score=0.9)], 2: [candidate("sorry")]},
            ["Mathlib"],
            PLAN,
        )
        self.assertEqual(scaffold.order, (0, 1, 2))
        self.assertEqual(scaffold.proved_ids, (1,))
        self.assertEqual(scaffold.hole_ids, (0, 2))
        self.assertEqual(
            scaffold.code,
            "import Mathlib\n\n"
            "theorem foo (n : ℕ) (h : 0 < n) : n + 0 = n := by\n"
            "  have qedai_sg_0 : 0 < n + 0 := by\n"
            "    sorry\n"
            "  have qedai_sg_1 : n + 0 = n := by\n"
            "    omega\n"
            "  have qedai_sg_2 : n ≤ n + 0 := by\n"
            "    sorry\n"
            "  sorry\n",
        )

    def test_dependencies_on_statement_less_subgoals_are_dropped(self):
        plan = {
            0: {"formal_statement": "", "dependencies": []},
            1: {"formal_statement": "n + 0 = n", "dependencies": [0]},
        }
        scaffold = build_partial_scaffold(ROOT, {}, [], plan)
        self.assertEqual(scaffold.order, (1,))
        self.assertEqual(scaffold.hole_ids, (1,))
        self.assertTrue(scaffold.code.startswith("theorem foo"))  # imports come from the formalization

    def test_cycles_and_empty_plans_are_errors(self):
        with self.assertRaises(ValueError):
            build_partial_scaffold(
                ROOT, {}, ["Mathlib"],
                {0: {"formal_statement": "True", "dependencies": [1]}, 1: {"formal_statement": "True", "dependencies": [0]}},
            )
        with self.assertRaises(ValueError):
            build_partial_scaffold(ROOT, {}, ["Mathlib"], {0: {"formal_statement": ""}})


class ScriptedGenerator:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    async def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else ""


async def verifier(proof_id, source):
    # Only a proof whose final tactic is `omega` closes the root goal here.
    if source.rstrip().endswith("omega") and "sorry" not in source:
        return SimpleNamespace(is_valid=True, lean_output="", error_details=None, verification_time=0.01)
    return SimpleNamespace(
        is_valid=False,
        lean_output="x.lean:6:2: error: unsolved goals\nn : ℕ\n⊢ n + 0 = n",
        error_details=None,
        verification_time=0.01,
    )


def reply(body):
    return (
        "Plan: use the verified block.\n\n```lean4\nimport Mathlib\n\n"
        f"theorem foo (n : ℕ) (h : 0 < n) : n + 0 = n := by\n{body}\n```\n"
    )


class TestCompleter(unittest.TestCase):
    def scaffold(self):
        return build_partial_scaffold(ROOT, {1: [candidate("omega")]}, ["Mathlib"], PLAN)

    def test_revision_carries_the_lean_error_and_the_second_attempt_verifies(self):
        generator = ScriptedGenerator([
            reply("  have qedai_sg_1 : n + 0 = n := by\n    omega\n  simp"),  # rejected by the fake verifier
            reply("  have qedai_sg_1 : n + 0 = n := by\n    omega\n  omega"),
        ])
        completer = PartialProofCompleter(generator, verifier, samples=1, revisions=1)
        result = asyncio.run(completer.complete(self.scaffold(), ROOT, ["Mathlib"]))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.islands, result.holes), (1, 2))
        self.assertEqual(result.samples_generated, 2)
        self.assertEqual(result.verification_calls, 2)
        self.assertEqual(result.revision_rounds, 1)
        self.assertIn("have qedai_sg_1 : n + 0 = n := by\n    omega", result.proof_source)
        self.assertIn("have qedai_sg_1 : n + 0 = n := by", generator.prompts[0])
        self.assertIn("Lean reported", generator.prompts[1])
        self.assertIn("unsolved goals", generator.prompts[1])
        self.assertIn("Your previous attempt", generator.prompts[1])

    def test_cut_off_replies_and_sorry_are_refused_before_lean_and_counted(self):
        generator = ScriptedGenerator([
            "I would prove it with omega but here is no code block",  # cut off by the token limit
            reply("  have qedai_sg_1 : n + 0 = n := by\n    omega\n  sorry"),
        ])
        completer = PartialProofCompleter(generator, verifier, samples=2, revisions=0)
        result = asyncio.run(completer.complete(self.scaffold(), ROOT, ["Mathlib"]))
        self.assertFalse(result.success)
        self.assertEqual(result.rejected_candidates, 2)
        self.assertEqual(result.verification_calls, 0)
        self.assertEqual(result.rejection_reasons, {"no_code_block": 1, "forbidden_construct": 1})
        self.assertTrue(any("no_code_block" in item for item in result.failure_evidence))
        self.assertTrue(any("forbidden_construct" in item for item in result.failure_evidence))

    def test_reformatted_statement_is_grafted_onto_the_trusted_one(self):
        # The model renamed a hypothesis; the body is still checked under the root declaration.
        generator = ScriptedGenerator([
            "```lean4\ntheorem foo (n : ℕ) (hpos : 0 < n) : n + 0 = n := by\n"
            "  have qedai_sg_1 : n + 0 = n := by\n    omega\n  omega\n```",
        ])
        completer = PartialProofCompleter(generator, verifier, samples=1, revisions=0)
        result = asyncio.run(completer.complete(self.scaffold(), ROOT, ["Mathlib"]))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.rejected_candidates, 0)
        self.assertEqual(result.rejection_reasons, {"statement_changed_grafted": 1})
        self.assertIn("theorem foo (n : ℕ) (h : 0 < n) : n + 0 = n :=", result.proof_source)
        self.assertNotIn("hpos", result.proof_source)

    def test_the_block_declaring_the_theorem_wins_over_trailing_snippets(self):
        # Run 11883: 12 of 16 replies ended in a `have` fragment after the real proof.
        generator = ScriptedGenerator([
            reply("  have qedai_sg_1 : n + 0 = n := by\n    omega\n  omega")
            + "\nFor the last step one could also write:\n```lean4\nhave : n = n := rfl\n```\n",
        ])
        completer = PartialProofCompleter(generator, verifier, samples=1, revisions=0, code_only=True)
        result = asyncio.run(completer.complete(self.scaffold(), ROOT, ["Mathlib"]))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.rejected_candidates, 0)
        self.assertIn("Return only the complete Lean 4 code", generator.prompts[0])
        self.assertNotIn("outline briefly", generator.prompts[0])

    def test_plan_then_code_prompt_is_kept_for_the_prover(self):
        generator = ScriptedGenerator([reply("  have qedai_sg_1 : n + 0 = n := by\n    omega\n  omega")])
        completer = PartialProofCompleter(generator, verifier, samples=1, revisions=0)
        asyncio.run(completer.complete(self.scaffold(), ROOT, ["Mathlib"]))
        self.assertIn("outline briefly", generator.prompts[0])

    def test_model_errors_do_not_escape(self):
        async def broken(prompt):
            raise RuntimeError("endpoint down")

        completer = PartialProofCompleter(broken, verifier, samples=1, revisions=1)
        result = asyncio.run(completer.complete(self.scaffold(), ROOT, ["Mathlib"]))
        self.assertFalse(result.success)
        self.assertEqual(result.samples_generated, 0)
        self.assertTrue(any("model_error" in item for item in result.failure_evidence))


class TestOrchestratorWiring(unittest.TestCase):
    """The orchestrator's STEP 4b builds the scaffold, calls the model, verifies, and counts."""

    def test_complete_partial_proof_updates_component_metrics(self):
        import logging
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        prompts = []

        async def complete(prompt, system_prompt=None, model_name=None, max_tokens=None):
            prompts.append((prompt, system_prompt))
            return reply("  have qedai_sg_1 : n + 0 = n := by\n    omega\n  omega")

        orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
        orchestrator.logger = logging.getLogger("test-orchestrator")
        orchestrator.config = SimpleNamespace(
            completion_samples=1, completion_revisions=0, completion_time_budget=60, prover_verify_parallelism=1
        )
        orchestrator.whole_proof_step = None
        orchestrator.dpps_formalizer = SimpleNamespace(complete=complete)
        orchestrator.lean_verification_step = SimpleNamespace(
            _verify_single_proof=lambda proof_id, proof_code, original_code: verifier(proof_id, proof_code)
        )
        metrics = QEDAIOrchestrator._empty_component_metrics()
        history = []
        result = asyncio.run(
            orchestrator._complete_partial_proof(
                SimpleNamespace(formal_statement=ROOT, required_imports=["Mathlib"]),
                {1: [candidate("omega")]},
                PLAN,
                None,
                metrics,
                history,
            )
        )
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(metrics["completion"]["calls"], 1)
        self.assertEqual(metrics["completion"]["verified"], 1)
        self.assertEqual(metrics["completion"]["islands"], 1)
        self.assertEqual(metrics["completion"]["holes"], 2)
        self.assertEqual(metrics["completion"]["verification_calls"], 1)
        self.assertIn("have qedai_sg_1 : n + 0 = n := by\n    omega", prompts[0][0])
        self.assertIn("proof completer", prompts[0][1])
        self.assertEqual(history, [])

    def test_refusals_are_counted_per_reason_in_component_metrics(self):
        import logging
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        async def complete(prompt, system_prompt=None, model_name=None, max_tokens=None):
            assert max_tokens == 8192
            return "no code block here"

        orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
        orchestrator.logger = logging.getLogger("test-orchestrator")
        orchestrator.config = SimpleNamespace(completion_samples=2, completion_revisions=0, completion_time_budget=60)
        orchestrator.whole_proof_step = None
        orchestrator.dpps_formalizer = SimpleNamespace(complete=complete)
        orchestrator.lean_verification_step = SimpleNamespace(_verify_single_proof=None)
        metrics = QEDAIOrchestrator._empty_component_metrics()
        history = []
        result = asyncio.run(
            orchestrator._complete_partial_proof(
                SimpleNamespace(formal_statement=ROOT, required_imports=["Mathlib"]),
                {1: [candidate("omega")]}, PLAN, None, metrics, history,
            )
        )
        self.assertFalse(result.success)
        self.assertEqual(metrics["completion"]["refusal_no_code_block"], 2)
        self.assertEqual(metrics["completion"]["verification_calls"], 0)
        self.assertEqual(len(history), 2)

    def test_no_islands_means_no_model_call(self):
        import logging
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        async def complete(prompt, system_prompt=None, model_name=None, max_tokens=None):
            raise AssertionError("the model must not be called without verified subgoals")

        orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
        orchestrator.logger = logging.getLogger("test-orchestrator")
        orchestrator.config = SimpleNamespace()
        orchestrator.whole_proof_step = None
        orchestrator.dpps_formalizer = SimpleNamespace(complete=complete)
        orchestrator.lean_verification_step = SimpleNamespace(_verify_single_proof=None)
        metrics = QEDAIOrchestrator._empty_component_metrics()
        result = asyncio.run(
            orchestrator._complete_partial_proof(
                SimpleNamespace(formal_statement=ROOT, required_imports=["Mathlib"]),
                {}, PLAN, None, metrics, [],
            )
        )
        self.assertIsNone(result)
        self.assertEqual(metrics["completion"]["calls"], 0)


if __name__ == "__main__":
    unittest.main()
