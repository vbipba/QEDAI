"""V2 stage 2: the proof in words comes first, and every gap carries its step in words (s, s′)."""

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.src.steps.sketch_prove import (
    INFORMAL_PROOF_LIMIT,
    SketchProver,
    describe_holes,
    locate_holes,
)
from backend.src.steps.whole_proof import assemble_candidate, split_root
from backend.src.utils.config import AIConfig
from tests.test_sketch_prove import LEAN_OUTPUT, ROOT, Harness, reply

COMMENTED_BODY = """theorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by
  -- Step 1: squaring both sides of 2 ≤ n gives 4 ≤ n * n.
  have h₁ : n * n ≥ 4 := by
    sorry
  -- Step 2: n is positive
  -- because 2 ≤ n.
  have h₂ : 0 < n := sorry
  exact ⟨h₁, h₂⟩
"""

INNER_COMMENT_BODY = """theorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by
  have h₁ : n * n ≥ 4 := by
    -- multiply the hypothesis by itself
    sorry
  have h₂ : 0 < n := sorry
  exact ⟨h₁, h₂⟩
"""

PROOF_IN_WORDS = (
    "Step 1: From 2 ≤ n, multiplying the inequality by itself gives 4 ≤ n * n.\n"
    "Step 2: Since 2 ≤ n and 0 < 2, n is positive.\n"
    "The two steps together give the conjunction."
)


def sketch_of(body: str):
    source = assemble_candidate(split_root(ROOT), body, allow_sorry=True)
    holes = locate_holes(source)
    return source, holes


class TestStepsInWords(unittest.TestCase):
    def test_the_comment_above_each_have_is_its_step(self):
        source, holes = sketch_of(COMMENTED_BODY)
        self.assertEqual(describe_holes(source, holes), 2)
        self.assertEqual(holes[0].informal, "squaring both sides of 2 ≤ n gives 4 ≤ n * n.")
        self.assertEqual(holes[1].informal, "n is positive because 2 ≤ n.")

    def test_a_comment_inside_the_proof_block_counts_too(self):
        source, holes = sketch_of(INNER_COMMENT_BODY)
        self.assertEqual(describe_holes(source, holes), 1)
        self.assertEqual(holes[0].informal, "multiply the hypothesis by itself")
        self.assertEqual(holes[1].informal, "")

    def test_a_step_without_a_comment_gets_nothing_from_its_neighbours(self):
        body = COMMENTED_BODY.replace("  -- Step 2: n is positive\n  -- because 2 ≤ n.\n", "")
        source, holes = sketch_of(body)
        self.assertEqual(describe_holes(source, holes), 1)
        self.assertEqual(holes[1].informal, "")


class InformalHarness(Harness):
    """A Harness whose sketch model also writes the proof in words, and whose prover takes it."""

    def __init__(self, replies, lean_outputs, proof=PROOF_IN_WORDS, fail_informal=False, **settings):
        self.informal_prompts, self.lemma_informal = [], []
        self.proof, self.fail_informal = proof, fail_informal
        super().__init__(replies, lean_outputs, informal_prover=self.write_proof, **settings)

    async def write_proof(self, prompt):
        self.informal_prompts.append(prompt)
        if self.fail_informal:
            raise RuntimeError("gateway 529")
        return self.proof

    async def prove(self, source, budget, samples, informal=""):
        self.lemma_informal.append(informal)
        return await super().prove(source, budget, samples)


class TestInformalProofFirst(unittest.TestCase):
    def test_the_proof_in_words_is_written_once_and_the_sketch_follows_it(self):
        harness = InformalHarness([reply(COMMENTED_BODY)], [(0, LEAN_OUTPUT, False)])
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.informal_proofs, 1)
        self.assertEqual(len(harness.informal_prompts), 1)
        self.assertIn("theorem demo (n : ℕ)", harness.informal_prompts[0])
        self.assertIn("Informal statement: A demo.", harness.informal_prompts[0])
        self.assertNotIn("```lean4\nimport", harness.informal_prompts[0].split("Return only")[0][-30:])
        sketch_prompt = harness.prompts[0]
        self.assertIn("Informal proof:\n\n" + PROOF_IN_WORDS, sketch_prompt)
        self.assertIn("-- Step k:", sketch_prompt)
        self.assertLess(sketch_prompt.index("Informal statement"), sketch_prompt.index("Informal proof:"))

    def test_each_gap_is_an_aligned_pair_and_the_prover_gets_the_words(self):
        harness = InformalHarness([reply(COMMENTED_BODY)], [(0, LEAN_OUTPUT, False)])
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.steps_described, 2)
        self.assertEqual(sorted(harness.lemma_informal), [
            "n is positive because 2 ≤ n.", "squaring both sides of 2 ≤ n gives 4 ≤ n * n.",
        ])
        self.assertEqual(len(result.subgoals), 2)
        first = result.subgoals[0]
        self.assertEqual(first["id"], "qedai_hole_1")
        self.assertEqual(first["informal"], "squaring both sides of 2 ≤ n gives 4 ≤ n * n.")
        self.assertEqual(first["formal"], "theorem qedai_hole_1 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4")
        self.assertEqual((first["proved"], first["refuted"], first["depth"]), (True, False, 0))

    def test_without_a_writer_the_sketch_is_made_from_the_statement_as_before(self):
        harness = Harness([reply(COMMENTED_BODY)], [(0, LEAN_OUTPUT, False)])
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.informal_proofs, 0)
        self.assertNotIn("Informal proof:", harness.prompts[0])
        self.assertIn("-- Step k:", harness.prompts[0])     # the pairing is asked for regardless
        self.assertEqual(result.steps_described, 2)
        self.assertEqual(len(harness.lemmas), 2)             # a three-parameter prover still works

    def test_a_failed_writer_costs_nothing_but_a_note(self):
        harness = InformalHarness([reply(COMMENTED_BODY)], [(0, LEAN_OUTPUT, False)], fail_informal=True)
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.informal_proofs, 0)
        self.assertNotIn("Informal proof:", harness.prompts[0])
        self.assertTrue(any(item.startswith("[Sketch:informal] RuntimeError") for item in result.failure_evidence))

    def test_a_very_long_proof_is_cut_before_the_sketch_prompt(self):
        harness = InformalHarness(
            [reply(COMMENTED_BODY)], [(0, LEAN_OUTPUT, False)], proof="Step 1: " + "x" * (INFORMAL_PROOF_LIMIT + 500)
        )
        harness.run()
        self.assertIn("[cut]", harness.prompts[0])
        self.assertLess(len(harness.prompts[0]), INFORMAL_PROOF_LIMIT + 3000)

    def test_nested_sketches_do_not_write_a_second_proof(self):
        step = SketchProver(
            lambda prompt: asyncio.sleep(0, ""), lambda code: asyncio.sleep(0, (0, "", False)),
            lambda source, budget, samples: asyncio.sleep(0, SimpleNamespace(success=False)),
            lambda proof_id, source: asyncio.sleep(0, SimpleNamespace(is_valid=False)),
            informal_prover=lambda prompt: asyncio.sleep(0, "words"),
        )
        self.assertTrue(step.informal_prover is not None)
        self.assertFalse(step._prover_takes_informal)


class SearchHarness(InformalHarness):
    """The prover fails on ``0 < n``; a scripted tactic search answers for it."""

    def __init__(self, replies, lean_outputs, tactics=("omega",), **settings):
        self.searches = []
        self.tactics = list(tactics)
        super().__init__(replies, lean_outputs, unprovable=("0 < n",), search_gap=self.search, **settings)

    async def search(self, statement, informal, context, budget):
        self.searches.append((statement, informal, context, budget))
        return self.tactics or None


class TestTacticSearchOnGaps(unittest.TestCase):
    def test_a_gap_the_prover_fails_goes_to_the_search_and_its_proof_is_verified(self):
        harness = SearchHarness([reply(COMMENTED_BODY)], [(0, LEAN_OUTPUT, False)], search_time_budget=120.0)
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.holes_searched, result.holes_proved_by_search), (1, 1))
        statement, informal, context, budget = harness.searches[0]
        self.assertTrue(statement.startswith("theorem qedai_hole_2 "))
        self.assertTrue(statement.endswith(": 0 < n"))
        self.assertEqual(informal, "n is positive because 2 ≤ n.")
        self.assertEqual(context.strip(), "import Mathlib\n\nopen Finset")
        self.assertLessEqual(budget, 120.0)
        # the searched tactics were checked as the gap's own lemma, which then enters the
        # sketch as a helper theorem that the gap applies
        searched = [source for source in harness.final if source.endswith(": 0 < n := by\n  omega\n")]
        self.assertEqual(len(searched), 1)
        self.assertIn("(h₁ : n * n ≥ 4) : 0 < n := by\n  omega", result.proof_source)
        self.assertIn("have h₂ : 0 < n := (by\n      exact qedai_hole_2 n hn h₁\n    )", result.proof_source)
        by = {item["id"]: item["proved_by"] for item in result.subgoals}
        self.assertEqual(by, {"qedai_hole_1": "prover", "qedai_hole_2": "search"})

    def test_without_an_answer_the_gap_fails_as_before(self):
        harness = SearchHarness([reply(COMMENTED_BODY)], [(0, LEAN_OUTPUT, False)], tactics=())
        result = harness.run()
        self.assertFalse(result.success)
        self.assertEqual((result.holes_searched, result.holes_proved_by_search), (1, 0))

    def test_a_searched_proof_the_verifier_rejects_is_not_used(self):
        harness = SearchHarness([reply(COMMENTED_BODY)], [(0, LEAN_OUTPUT, False)], tactics=("sorry",))
        result = harness.run()
        self.assertFalse(result.success)
        self.assertEqual(result.holes_proved_by_search, 0)
        self.assertTrue(any("[Sketch:search]" in item for item in result.failure_evidence))


class TestGapSearchWiring(unittest.TestCase):
    """``_search_gap`` builds one planner-style subgoal, runs PGTM and DPPS, and counts both."""

    def test_pgtm_then_dpps_on_the_extracted_theorem(self):
        import logging
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator
        from backend.src.steps.dpps import CandidateProof, DPPSResult

        seen = {}

        class PGTM:
            async def schedule_and_retrieve(self, subgoals, total_compute_budget=0.0, top_k=5):
                seen["subgoal"] = subgoals[0]
                seen["budget"] = total_compute_budget
                candidate = SimpleNamespace(
                    subgoal_id=subgoals[0]["id"], lemmas=[{"id": "Nat.pos_of_ne_zero", "statement": "...", "relevance_score": 0.7}],
                    tactics=[{"statement": "omega"}], compute_budget=total_compute_budget, priority_score=0.5,
                    gap_flag=False, fingerprint="fp", selected_arm_keys=["closer:omega"], imports=["Mathlib"],
                    formal_statement=subgoals[0]["formal_statement"],
                )
                return SimpleNamespace(
                    subgoal_candidates=[candidate], success=True, error_message=None, retrieval_time=0.2,
                    total_lemmas_retrieved=1, total_tactics_retrieved=1, avg_relevance_score=0.7,
                )

            def record_verifier_feedback(self, result, success, verifier_progress=None, repairability=None):
                seen["feedback"] = success

        class DPPS:
            async def search_proofs(self, packages, lean_feedback_history=None, use_feedback_aware_generation=True,
                                    model_name=None, beam_size=None, iteration_limit=None):
                package = packages[0]
                seen["package"] = package
                proof = CandidateProof(
                    subgoal_id=package.subgoal_id, proof_id=1, proof_script="omega", tactics=["omega"], rank=0,
                    confidence_score=0.9, generation_time=1.0, verified=True,
                )
                return DPPSResult(
                    subgoal_proofs={package.subgoal_id: [proof]}, total_proofs_generated=1, search_time=3.0,
                    total_subgoals_processed=1, subgoals_with_successful_generation=1, total_verification_calls=4,
                    action_outcomes={"omega|verified": 1},
                )

        orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
        orchestrator.logger = logging.getLogger("test-gap-search")
        orchestrator.pgtm, orchestrator.dpps = PGTM(), DPPS()
        metrics = {}
        statement = "theorem qedai_hole_2 (n : ℕ) (hn : 2 ≤ n)\n  (h₁ : n * n ≥ 4) : 0 < n"
        tactics = asyncio.run(orchestrator._search_gap(
            7, statement, "n is positive", "import Mathlib\n\nopen Finset\n\ndef two : ℕ := 2\n", 90.0, "glm-4.6", metrics,
        ))
        self.assertEqual(tactics, ["omega"])
        self.assertEqual(seen["subgoal"]["formal_statement"], statement)
        self.assertEqual(seen["subgoal"]["natural_language"], "n is positive")
        self.assertEqual(seen["subgoal"]["prelude"], "open Finset\n\ndef two : ℕ := 2")
        self.assertEqual(seen["subgoal"]["required_imports"], ["Mathlib"])
        self.assertEqual(seen["budget"], 90.0)
        package = seen["package"]
        self.assertEqual((package.subgoal_id, package.formal_statement, package.hypotheses), (7, statement, []))
        self.assertEqual((package.imports, package.prelude), (["Mathlib"], "open Finset\n\ndef two : ℕ := 2"))
        self.assertEqual(package.tactics, ["omega"])
        self.assertTrue(seen["feedback"])
        self.assertEqual((metrics["pgtm"]["calls"], metrics["pgtm"]["lemmas_retrieved"]), (1, 1))
        self.assertEqual((metrics["dpps"]["calls"], metrics["dpps"]["verified_subgoals"], metrics["dpps"]["verification_calls"]), (1, 1, 4))
        self.assertEqual(metrics["dpps"]["action_outcomes"], {"omega|verified": 1})

    def test_the_declaration_dpps_checks_is_the_extracted_theorem(self):
        from backend.src.steps.dpps import SubgoalPackage, SubprocessLeanExecutor

        statement = "theorem qedai_hole_2 (n : ℕ) (hn : 2 ≤ n)\n  (h₁ : n * n ≥ 4) : 0 < n"
        package = SubgoalPackage.from_planner_and_pgtm(
            {"id": 7, "formal_statement": statement, "natural_language": "n is positive", "hypotheses": [],
             "dependencies": [], "prelude": "open Finset"},
            SimpleNamespace(subgoal_id=7, lemmas=[], tactics=[], compute_budget=60.0, imports=["Mathlib"]),
        )
        code = SubprocessLeanExecutor.__new__(SubprocessLeanExecutor)._build_code(package, ["omega"])
        self.assertIn("import Mathlib\n\nopen Finset\n\nset_option autoImplicit false in\n" + statement + " := by\n  omega\n", code)


class TestSettings(unittest.TestCase):
    def test_search_switches(self):
        with patch.dict(os.environ, {}, clear=False):
            for name in ("QEDAI_SKETCH_SEARCH", "QEDAI_SKETCH_SEARCH_TIME_BUDGET"):
                os.environ.pop(name, None)
            config = AIConfig()
            self.assertTrue(config.sketch_search_gaps)
            self.assertEqual(config.sketch_search_time_budget, 300.0)
        with patch.dict(os.environ, {"QEDAI_SKETCH_SEARCH": "off", "QEDAI_SKETCH_SEARCH_TIME_BUDGET": "45"}):
            config = AIConfig()
            self.assertFalse(config.sketch_search_gaps)
            self.assertEqual(config.sketch_search_time_budget, 45.0)

    def test_switches(self):
        with patch.dict(os.environ, {}, clear=False):
            for name in ("QEDAI_SKETCH_INFORMAL_PROOF", "QEDAI_SKETCH_INFORMAL_MAX_TOKENS"):
                os.environ.pop(name, None)
            config = AIConfig()
            self.assertTrue(config.sketch_informal_proof)
            self.assertEqual(config.sketch_informal_max_tokens, 0)
        with patch.dict(os.environ, {"QEDAI_SKETCH_INFORMAL_PROOF": "0", "QEDAI_SKETCH_INFORMAL_MAX_TOKENS": "16384"}):
            config = AIConfig()
            self.assertFalse(config.sketch_informal_proof)
            self.assertEqual(config.sketch_informal_max_tokens, 16384)


if __name__ == "__main__":
    unittest.main()
