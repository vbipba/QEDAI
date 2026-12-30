"""Stages 6 and 7 on the sketch's gaps: several verified proofs per gap, the
Convergence Matcher assembling their combinations under Lean, the Pareto
selector ordering the complete assemblies for the final check."""

import asyncio
import hashlib
import logging
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.src.steps.convergence_matcher import (
    FORBIDDEN_PROOF_TOKENS,
    AssemblyVerification,
    ConvergenceMatcher,
    _executable_text,
)
from backend.src.steps.pareto_filter import ParetoFrontierFilter
from backend.src.steps.sketch_prove import (
    OPEN_GAP_BODY,
    GapProof,
    Sketch,
    SketchAssemblyBuilder,
    SketchProveResult,
    SketchProver,
    locate_holes,
)
from backend.src.steps.whole_proof import WholeProofStep, assemble_candidate, split_root
from backend.src.utils.config import AIConfig
from tests.test_sketch_prove import LEAN_OUTPUT, ROOT, SKETCH_BODY, reply
from tests.test_whole_proof import FakeLLM, fake_verifier

CONTEXT = "import Mathlib\n\nopen Finset"


def prover_config(**overrides):
    values = dict(
        prover_model_name="Goedel-Prover-V2-32B", prover_endpoint="http://prover.invalid/v1", prover_key="EMPTY",
        prover_samples=3, prover_revisions=0, prover_max_tokens=4096, prover_context_tokens=8192,
        prover_temperature=1.0, prover_time_budget=60.0, prover_verify_parallelism=3,
        model_endpoint="http://main.invalid/v1", model_key="k",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def demo_proof(tactic: str) -> str:
    return reply(f"theorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by\n  {tactic}\n")


class TestCollectingProofs(unittest.TestCase):
    """``WholeProofStep.prove(collect=k)`` returns up to k verified proofs of one round."""

    def test_the_round_ends_at_the_first_proof_unless_more_are_wanted(self):
        verifier = fake_verifier(lambda source: "omega" in source or "nlinarith" in source or "positivity" in source)
        replies = [demo_proof("omega"), demo_proof("nlinarith [sq_nonneg n]"), demo_proof("positivity")]
        step = WholeProofStep(prover_config(), llm=FakeLLM(list(replies)))
        result = asyncio.run(step.prove(ROOT, verifier))
        self.assertTrue(result.success)
        self.assertEqual(result.verified_sources, [result.proof_source])

        step = WholeProofStep(prover_config(), llm=FakeLLM(list(replies)))
        result = asyncio.run(step.prove(ROOT, verifier, collect=2))
        self.assertTrue(result.success)
        self.assertEqual(len(result.verified_sources), 2)
        self.assertEqual(result.verified_sources[0], result.proof_source)
        self.assertEqual(len(set(result.verified_sources)), 2)
        self.assertTrue(all("sorry" not in source for source in result.verified_sources))


class TestBuilder(unittest.TestCase):
    def sketch(self):
        root = split_root(ROOT)
        source = assemble_candidate(root, SKETCH_BODY, allow_sorry=True)
        return root, Sketch(source, locate_holes(source))

    def test_prefixes_leave_later_gaps_as_open_goals_never_sorry(self):
        root, sketch = self.sketch()
        candidates = {
            1: [GapProof("", " by\n  omega")],
            2: [GapProof("theorem aux (a : ℕ) (h : 2 ≤ a) : 0 < a := by\n  omega", "\n  aux n hn")],
        }
        builder = SketchAssemblyBuilder(root, sketch)
        prefix = builder.prefix((1,), {1: 0}, candidates)
        self.assertIn("  have h₁ : n * n ≥ 4 := by\n    (\n        omega\n      )\n", prefix)
        self.assertIn("  have h₂ : 0 < n := (by\n      skip\n    )\n", prefix)
        self.assertNotIn("sorry", prefix)
        self.assertNotIn("theorem aux", prefix)          # only the chosen proofs' helpers
        complete = builder.complete((1, 2), {1: 0, 2: 0}, candidates)
        self.assertEqual(len(complete), 1)
        self.assertNotIn("skip", complete[0])
        self.assertIn("exact (aux n hn)", complete[0])
        self.assertLess(complete[0].index("theorem aux"), complete[0].index("/-- Demo target. -/"))
        self.assertEqual(OPEN_GAP_BODY.strip(), "by\n  skip")

    def test_gap_proofs_look_like_dpps_candidates_to_the_matcher(self):
        proof = GapProof("", " by\n  have h : 1 ≤ n := by\n    omega\n  omega", proved_by="prover")
        self.assertEqual(proof.tactics, ["have h : 1 ≤ n := by", "omega", "omega"])
        self.assertAlmostEqual(proof.tactic_reliability, (0.45 + 0.62 + 0.62) / 3)
        self.assertTrue(proof.verified)
        self.assertEqual(proof.confidence_score, 1.0)
        self.assertEqual(GapProof("", "\n  by_contra h\n  omega").tactics, ["by_contra h", "omega"])

    def test_the_matchers_forbidden_scan_ignores_comments_and_strings(self):
        code = '/-- The axiom of choice is not used. -/\ntheorem t : "sorry" = "sorry" := by\n  -- no sorry here\n  rfl\n'
        self.assertIsNone(FORBIDDEN_PROOF_TOKENS.search(_executable_text(code)))
        self.assertIsNotNone(FORBIDDEN_PROOF_TOKENS.search(_executable_text(code + "  sorry\n")))
        self.assertIsNotNone(FORBIDDEN_PROOF_TOKENS.search(_executable_text("example : True := by\n  exact sorryAx _\n")))


class SketchLean:
    """Lean under the Convergence Matcher: a prefix with open gaps is accepted with
    unsolved goals; a complete assembly closes unless it combines the two proofs
    that clash (``nlinarith`` for the first gap with ``positivity`` for the second)."""

    def __init__(self, reject_complete=False):
        self.calls = []
        self.reject_complete = reject_complete

    async def verify(self, code, require_closed):
        self.calls.append((code, require_closed))
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
        if ("nlinarith" in code and "positivity" in code) or (require_closed and self.reject_complete):
            return AssemblyVerification(False, False, "", 0, ("type_mismatch",), "error: type mismatch", 0.01)
        if "skip" in code:
            return AssemblyVerification(not require_closed, False, digest, 1, ("unsolved_goals",), "error: unsolved goals", 0.01)
        return AssemblyVerification(True, True, digest, 0, (), "", 0.01)


class Harness:
    """Scripted sketch model, Lean and a prover that returns two proofs per gap."""

    def __init__(self, matcher, selector, gap_proofs=2, **settings):
        self.lemmas, self.final, self.collects = [], [], []
        self.step = SketchProver(
            self.generate, self.check, self.prove, self.verify, sketch_samples=1, sketch_revisions=0,
            gap_proofs=gap_proofs, matcher=matcher, selector=selector, **settings,
        )

    async def generate(self, prompt):
        return reply(SKETCH_BODY)

    async def check(self, code):
        return 0, LEAN_OUTPUT, False

    async def prove(self, source, budget, samples, informal="", collect=1):
        self.lemmas.append(source)
        self.collects.append(collect)
        root = split_root(source)
        tactics = ["omega", "nlinarith [sq_nonneg n]"] if "qedai_hole_1" in root.declaration else ["omega", "positivity"]
        sources = [assemble_candidate(root, f"{root.declaration} := by\n  {tactic}\n") for tactic in tactics[:collect]]
        return SimpleNamespace(success=True, proof_source=sources[0], verified_sources=sources,
                               samples_generated=len(sources), verification_calls=len(sources), failure_evidence=[])

    async def verify(self, proof_id, source):
        self.final.append(source)
        return SimpleNamespace(is_valid="sorry" not in source and "skip" not in source, lean_output="")

    def run(self):
        return asyncio.run(self.step.solve(ROOT, "A demo."))


class TestAssemblySelection(unittest.TestCase):
    def test_the_matcher_assembles_the_gap_proofs_and_pareto_orders_the_assemblies(self):
        lean = SketchLean()
        harness = Harness(ConvergenceMatcher(verifier=lean), ParetoFrontierFilter(), assembly_calls=16, assembly_chains=3)
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(harness.collects, [2, 2])
        self.assertEqual((result.holes, result.holes_proved, result.gap_proofs), (2, 2, 4))
        self.assertEqual([entry["proofs"] for entry in result.subgoals], [2, 2])
        # stage 6: prefixes with open gaps (as unsolved goals, never `sorry`) were checked
        # before any complete assembly; the Lean budget held
        prefixes = [code for code, closed in lean.calls if not closed]
        self.assertTrue(any("skip" in code for code in prefixes))
        self.assertIn("skip", lean.calls[0][0])
        self.assertTrue(all("sorry" not in code for code, _ in lean.calls))
        self.assertLessEqual(len(lean.calls), 16)
        self.assertEqual(result.convergence["calls"], 1)
        self.assertGreaterEqual(result.convergence["chains"], 1)
        self.assertEqual(result.assemblies_built, result.convergence["chains"])
        self.assertEqual(result.convergence["prefix_checks"], len(prefixes))
        # stage 7 ordered them; the first went to the strict verifier and passed
        self.assertEqual(result.pareto["calls"], 1)
        self.assertGreaterEqual(result.pareto["frontier"], 1)
        self.assertEqual((result.assembly_rank, len(harness.final), result.final_checks), (1, 1, 1))
        self.assertEqual(result.proof_source, harness.final[0])
        self.assertNotIn("skip", result.proof_source)
        self.assertFalse("nlinarith" in result.proof_source and "positivity" in result.proof_source)
        closed = [code for code, require in lean.calls if require]
        self.assertIn(result.proof_source, closed)

    def test_without_a_combination_the_plain_assembly_is_checked(self):
        lean = SketchLean(reject_complete=True)
        harness = Harness(ConvergenceMatcher(verifier=lean), ParetoFrontierFilter())
        result = harness.run()
        self.assertTrue(result.success, result.error_message)          # the strict verifier accepts the plain assembly
        self.assertEqual((result.convergence["calls"], result.convergence["chains"], result.assemblies_built), (1, 0, 0))
        self.assertEqual(result.pareto, {})
        self.assertTrue(any("no combination passed the Convergence Matcher" in item for item in result.failure_evidence))
        # the plain assembly: the first proof of every gap
        self.assertEqual(result.proof_source.count("omega"), 2)

    def test_a_failing_matcher_does_not_sink_the_sketch(self):
        class Broken:
            max_candidates_per_subgoal = 4

            async def match_and_stitch(self, *args, **kwargs):
                raise RuntimeError("REPL pool gone")

        harness = Harness(Broken(), ParetoFrontierFilter())
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.convergence.get("errors"), 1)
        self.assertTrue(any("convergence_error: RuntimeError" in item for item in result.failure_evidence))

    def test_one_proof_per_gap_needs_no_matcher(self):
        lean = SketchLean()
        harness = Harness(ConvergenceMatcher(verifier=lean), ParetoFrontierFilter(), gap_proofs=1)
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(harness.collects, [1, 1])
        self.assertEqual((result.gap_proofs, result.convergence, result.pareto, lean.calls), (2, {}, {}, []))
        self.assertEqual(result.assembly_rank, 1)


class TestWiring(unittest.TestCase):
    def orchestrator(self, captured, select=True):
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        class Prover:
            async def prove(self, formal_source, verifier, fallback_imports=(), informal="", time_budget=None,
                            samples=None, collect=1):
                captured["collect"] = collect
                return SimpleNamespace(success=False)

        orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
        orchestrator.logger = logging.getLogger("test-gap-selection")
        orchestrator.config = SimpleNamespace(
            sketch_select=select, sketch_gap_proofs=2, sketch_assembly_calls=9, sketch_assembly_beam=1,
            sketch_assembly_chains=2, sketch_assembly_checks=2, sketch_assembly_time_budget=30.0,
            sketch_max_tokens=100, sketch_informal_proof=False, sketch_search_gaps=False, sketch_library=False,
            sketch_refute=False,
        )
        orchestrator.whole_proof_steps = [Prover()]
        orchestrator.dpps_formalizer = SimpleNamespace(complete=None)
        orchestrator.lean_executor = SimpleNamespace(_run_lean=None)
        orchestrator.lean_verification_step = SimpleNamespace(_verify_single_proof=None)
        orchestrator.convergence_matcher = object()
        orchestrator.pareto_filter = object()
        orchestrator._name_index = lambda: None
        return orchestrator

    def test_the_step_gets_the_matcher_the_selector_and_the_settings(self):
        from backend.src.core import qedai_orchestrator as module

        captured = {}

        class FakeSketchProver:
            def __init__(self, generate, check, prove_lemma, verifier, **kwargs):
                captured["kwargs"] = kwargs
                captured["prove_lemma"] = prove_lemma

            async def solve(self, formal_source, informal="", fallback_imports=(), library=""):
                await captured["prove_lemma"]("import Mathlib\n\ntheorem qedai_hole_1 : True := by\n", 5.0, 2, collect=2)
                return SketchProveResult(
                    success=True, proof_source="p", holes=2, holes_proved=2, gap_proofs=4, assemblies_built=2,
                    assembly_rank=1,
                    convergence={"calls": 1, "chains": 2, "prefix_checks": 3, "full_checks": 2, "seconds": 1.5},
                    pareto={"calls": 1, "evaluated": 2, "frontier": 2, "seconds": 0.1},
                )

        orchestrator = self.orchestrator(captured)
        metrics = orchestrator._empty_component_metrics()
        statement = SimpleNamespace(formal_statement="import Mathlib\n\ntheorem t : True := by", required_imports=["Mathlib"])
        with patch.object(module, "SketchProver", FakeSketchProver):
            result = asyncio.run(orchestrator._run_sketch_prove(statement, "Prove it.", None, metrics))
        self.assertTrue(result.success)
        kwargs = captured["kwargs"]
        self.assertIs(kwargs["matcher"], orchestrator.convergence_matcher)
        self.assertIs(kwargs["selector"], orchestrator.pareto_filter)
        self.assertEqual(
            (kwargs["gap_proofs"], kwargs["assembly_calls"], kwargs["assembly_beam"], kwargs["assembly_chains"],
             kwargs["assembly_checks"], kwargs["assembly_time_budget"]),
            (2, 9, 1, 2, 2, 30.0),
        )
        self.assertEqual(captured["collect"], 2)      # prove_lemma hands `collect` to the prover
        self.assertEqual((metrics["sketch"]["gap_proofs"], metrics["sketch"]["assemblies_built"]), (4, 2))
        self.assertEqual(
            (metrics["convergence"]["calls"], metrics["convergence"]["chains_generated"],
             metrics["convergence"]["prefix_verification_calls"], metrics["convergence"]["matching_seconds"]),
            (1, 2, 3, 1.5),
        )
        self.assertEqual(
            (metrics["pareto"]["calls"], metrics["pareto"]["frontier_size"], metrics["pareto"]["selected_verified"]),
            (1, 2, 1),
        )
        # QEDAI_SKETCH_SELECT=0: no matcher, no selector
        orchestrator = self.orchestrator(captured, select=False)
        with patch.object(module, "SketchProver", FakeSketchProver):
            asyncio.run(orchestrator._run_sketch_prove(statement, "Prove it.", None, orchestrator._empty_component_metrics()))
        self.assertIsNone(captured["kwargs"]["matcher"])
        self.assertIsNone(captured["kwargs"]["selector"])

    def test_the_record_names_the_components_that_ran_on_the_gaps(self):
        from backend.src.steps.whole_proof import WholeProofResult
        from tests.test_model_vs_qedai import TestPipelineMode

        failed = WholeProofResult(success=False, samples_generated=8, error_message="none verified")
        orchestrator = TestPipelineMode.orchestrator(failed, "full")
        orchestrator.fallback_strategy = "sketch"
        proof = "import Mathlib\n\ntheorem t : True := by\n  trivial\n"

        async def run_sketch(autoformalize_result, informal, model_name, component_metrics):
            return SketchProveResult(success=True, proof_source=proof, holes=2, gap_proofs=4, assembly_rank=2,
                                     convergence={"calls": 1, "chains": 3}, pareto={"calls": 1, "frontier": 3})

        orchestrator._run_sketch_prove = run_sketch
        result = asyncio.run(orchestrator.solve_problem(
            "Prove it.", use_multi_agent=False, formal_statement="import Mathlib\n\ntheorem t : True := by",
        ))
        self.assertTrue(result.success)
        self.assertEqual(result.components_used[-3:], ["SketchProveStep", "ConvergenceMatcher", "ParetoFilter"])
        self.assertEqual((result.strategy["sketch_gap_proofs"], result.strategy["sketch_assembly_rank"]), (4, 2))

    def test_settings(self):
        with patch.dict(os.environ, {}, clear=False):
            for name in list(os.environ):
                if name.startswith("QEDAI_SKETCH_"):
                    del os.environ[name]
            config = AIConfig()
            self.assertEqual(
                (config.sketch_gap_proofs, config.sketch_select, config.sketch_assembly_calls, config.sketch_assembly_beam,
                 config.sketch_assembly_chains, config.sketch_assembly_checks, config.sketch_assembly_time_budget),
                (2, True, 16, 2, 3, 3, 240.0),
            )
        with patch.dict(os.environ, {"QEDAI_SKETCH_GAP_PROOFS": "1", "QEDAI_SKETCH_SELECT": "0"}):
            config = AIConfig()
            self.assertEqual((config.sketch_gap_proofs, config.sketch_select), (1, False))


if __name__ == "__main__":
    unittest.main()
