"""Sketch-and-prove: Lean checks a sketch, the prover fills its gaps, the whole is verified."""

import asyncio
import re
import unittest
from types import SimpleNamespace

from backend.src.core.qedai_orchestrator import FALLBACK_STRATEGIES, resolve_fallback_strategy
from backend.src.steps.sketch_prove import (
    Hole,
    SketchProver,
    fill_holes,
    find_sorries,
    insert_helpers,
    instrument,
    lemma_source,
    locate_holes,
    parse_extracted,
    split_proof,
)
from backend.src.steps.whole_proof import assemble_candidate, split_root
from benchmarks.minif2f.runner import _failure_category

ROOT = """import Mathlib

open Finset

/-- Demo target. -/
theorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by
"""

SKETCH_BODY = """theorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by
  have h₁ : n * n ≥ 4 := by
    sorry
  have h₂ : 0 < n := sorry
  exact ⟨h₁, h₂⟩
"""

# What real Lean (4.30, Mathlib) printed for an instrumented sketch of this shape.
LEAN_OUTPUT = """theorem qedai_hole_1 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 := sorry
theorem qedai_hole_2 (n : ℕ) (hn : 2 ≤ n)
  (h₁ : n * n ≥ 4) : 0 < n := sorry
T.lean:5:8: warning: declaration uses `sorry`
"""


def reply(body: str) -> str:
    return f"Sketch:\n```lean4\nimport Mathlib\n\nopen Finset\n\n{body}```\n"


class TestText(unittest.TestCase):
    def test_sorries_in_comments_and_strings_are_not_gaps(self):
        source = 'theorem t : True := by\n  -- sorry here\n  /- sorry /- nested sorry -/ -/\n  have h : "sorry" = "sorry" := rfl\n  sorry\n  exact my_sorry_lemma\n'
        spans = find_sorries(source)
        self.assertEqual(len(spans), 1)
        self.assertEqual(source[spans[0][0]:spans[0][1]], "sorry")
        self.assertEqual(source[:spans[0][0]].count("\n"), 4)

    def test_instrumentation_keeps_lines_and_names_every_gap(self):
        source = assemble_candidate(split_root(ROOT), SKETCH_BODY, allow_sorry=True)
        holes = locate_holes(source)
        self.assertEqual([hole.tactic_position for hole in holes], [True, False])
        probed = instrument(source, holes)
        self.assertEqual(probed.count("\n"), source.count("\n"))
        self.assertIn("    (extract_goal using qedai_hole_1; sorry)\n", probed)
        self.assertIn("have h₂ : 0 < n := (by extract_goal using qedai_hole_2; sorry)\n", probed)

    def test_extracted_statements_are_read_from_cli_and_repl_output(self):
        statements = parse_extracted(LEAN_OUTPUT)
        self.assertEqual(statements[1], "theorem qedai_hole_1 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4")
        self.assertTrue(statements[2].endswith("(h₁ : n * n ≥ 4) : 0 < n"))
        repl = "qedai_repl.lean:7:5: info: theorem demo.qedai_hole_7 (n : ℕ) : n = n := sorry\nqedai_repl.lean:5:8: warning: declaration uses 'sorry'"
        self.assertEqual(parse_extracted(repl), {7: "theorem qedai_hole_7 (n : ℕ) : n = n"})

    def test_a_goal_containing_assignments_or_sorry_is_read_to_its_end(self):
        # Seen on ProofBench P013 (job 11912): the goal has a `let`, and a value left open.
        output = (
            "theorem qedai_hole_22.{u_1} : ∀ {V : Type u_1} (t : ℕ),\n  1 ≤ t →\n"
            "      let Φ := sorry;\n      Φ ≤ t := sorry\n"
            "theorem qedai_hole_23 (n : ℕ) :\n  let k := n + 1\n  k > n := sorry\n"
            "T.lean:9:8: warning: declaration uses `sorry`\n"
        )
        statements = parse_extracted(output)
        self.assertTrue(statements[22].endswith("let Φ := sorry;\n      Φ ≤ t"))
        self.assertTrue(statements[22].startswith("theorem qedai_hole_22.{u_1} : ∀"))
        self.assertEqual(statements[23], "theorem qedai_hole_23 (n : ℕ) :\n  let k := n + 1\n  k > n")
        self.assertTrue(find_sorries(statements[22]))
        self.assertFalse(find_sorries(statements[23]))

    def test_declarations_after_a_gap_proof_are_not_pasted_into_the_sketch(self):
        # Job 11912, P041: text after the gap's theorem ended up inside the `have` block.
        context = "import Mathlib\n\nnamespace Demo"
        proof = (
            context + "\n\ntheorem qedai_hole_7 (n : ℕ) (hn : 2 ≤ n) : 0 < n := by\n"
            "  have h : 1 ≤ n := by\n    omega\n  omega\n\n"
            "theorem extra (n : ℕ) : True := by\n  trivial\n\n"
            "end Demo\n"
        )
        helpers, body = split_proof(proof, context, "qedai_hole_7")
        self.assertEqual(helpers, "")
        self.assertEqual(body, " by\n  have h : 1 ≤ n := by\n    omega\n  omega")
        source = assemble_candidate(split_root(ROOT), SKETCH_BODY, allow_sorry=True)
        holes = locate_holes(source)
        for hole in holes:
            hole.body = body
        filled = fill_holes(source, holes)
        self.assertNotIn("theorem extra", filled)
        self.assertNotIn("end Demo", filled)
        # a term-mode proof keeps going until the next command, not the next line
        term = context + "\n\ntheorem qedai_hole_7 (n : ℕ) : n = n :=\n  rfl\n\n#eval 1\n"
        self.assertEqual(split_proof(term, context, "qedai_hole_7")[1], "\n  rfl")

    def test_gaps_keep_the_roots_open_in(self):
        root = split_root(ROOT.replace("/-- Demo target. -/\n", "open Classical in\n/-- Demo target. -/\n"))
        source = lemma_source(root, "theorem qedai_hole_1 (n : ℕ) : n = n")
        self.assertIn("open Finset\n\nopen Classical in\n\ntheorem qedai_hole_1", source)
        self.assertNotIn("Demo target", source)
        # a proof of that lemma with a helper: the helper is found, the `open … in` is not part of it
        proof = assemble_candidate(
            split_root(source),
            "theorem aux : True := trivial\n\ntheorem qedai_hole_1 (n : ℕ) : n = n := by\n  rfl\n",
        )
        helpers, body = split_proof(proof, "import Mathlib\n\nopen Finset", "qedai_hole_1")
        self.assertEqual(helpers, "theorem aux : True := trivial")
        self.assertEqual(body.strip(), "by\n  rfl")

    def test_lemma_source_keeps_the_context_but_not_what_is_attached_to_the_root(self):
        root = split_root(ROOT)
        source = lemma_source(root, "theorem qedai_hole_1 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4")
        self.assertTrue(source.startswith("import Mathlib\n\nopen Finset\n\ntheorem qedai_hole_1"))
        self.assertNotIn("Demo target", source)
        self.assertTrue(source.endswith(":= by\n"))

    def test_verified_proofs_are_pasted_into_the_gaps(self):
        root = split_root(ROOT)
        source = assemble_candidate(root, SKETCH_BODY, allow_sorry=True)
        holes = locate_holes(source)
        context = "import Mathlib\n\nopen Finset"
        proof_1 = context + "\n\ntheorem qedai_hole_1 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 := by\n  have h : 2 * 2 ≤ n * n := by\n    exact Nat.mul_le_mul hn hn\n  omega\n"
        proof_2 = context + "\n\ntheorem aux (a : ℕ) (h : 2 ≤ a) : 0 < a := by\n  omega\n\ntheorem qedai_hole_2 (n : ℕ) (hn : 2 ≤ n) (h₁ : n * n ≥ 4) : 0 < n :=\n  aux n hn\n"
        holes[0].helpers, holes[0].body = split_proof(proof_1, context, "qedai_hole_1")
        holes[1].helpers, holes[1].body = split_proof(proof_2, context, "qedai_hole_2")
        self.assertEqual(holes[0].helpers, "")
        self.assertTrue(holes[1].helpers.startswith("theorem aux"))
        filled = insert_helpers(fill_holes(source, holes), root.name, [h.helpers for h in holes])
        self.assertEqual(find_sorries(filled), [])
        self.assertIn(
            "  have h₁ : n * n ≥ 4 := by\n    (\n        have h : 2 * 2 ≤ n * n := by\n          exact Nat.mul_le_mul hn hn\n        omega\n      )\n",
            filled,
        )
        self.assertIn("  have h₂ : 0 < n := (by\n      exact (aux n hn)\n    )\n", filled)
        # the helper lemma sits before the root's docstring, once
        self.assertLess(filled.index("theorem aux"), filled.index("/-- Demo target. -/"))
        self.assertEqual(filled.count("theorem aux"), 1)


class Harness:
    """Scripted planner model, Lean and prover around a SketchProver."""

    def __init__(self, replies, lean_outputs, unprovable=(), reject_final=(), **settings):
        self.replies = list(replies)
        self.lean_outputs = list(lean_outputs)
        self.unprovable = tuple(unprovable)
        self.reject_final = tuple(reject_final)   # the final verifier rejects proofs containing these
        self.prompts, self.checked, self.lemmas, self.final = [], [], [], []
        self.step = SketchProver(
            self.generate, self.check, self.prove, self.verify,
            sketch_samples=1, sketch_revisions=1, **settings,
        )

    async def generate(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else ""

    async def check(self, code):
        self.checked.append(code)
        return self.lean_outputs.pop(0)

    async def prove(self, source, budget, samples):
        self.lemmas.append(source)
        root = split_root(source)
        if any(marker in root.declaration for marker in self.unprovable):
            return SimpleNamespace(success=False, proof_source="", samples_generated=samples,
                                   verification_calls=samples, failure_evidence=["linarith failed"])
        proof = assemble_candidate(root, f"{root.declaration} := by\n  omega\n")
        return SimpleNamespace(success=True, proof_source=proof, samples_generated=1,
                               verification_calls=1, failure_evidence=[])

    async def verify(self, proof_id, source):
        self.final.append(source)
        rejected = any(marker in source for marker in self.reject_final)
        return SimpleNamespace(
            is_valid="sorry" not in source and not rejected,
            lean_output="T.lean:7:2: error: linarith failed\n" if rejected else "",
        )

    def run(self):
        return asyncio.run(self.step.solve(ROOT, "A demo."))


class TestSketchProver(unittest.TestCase):
    def test_sketch_is_checked_then_gaps_are_proved_and_the_whole_verified(self):
        harness = Harness([reply(SKETCH_BODY)], [(0, LEAN_OUTPUT, False)])
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.sketches_generated, result.sketch_checks, result.sketches_valid), (1, 1, 1))
        self.assertEqual((result.holes, result.holes_proved, result.final_checks), (2, 2, 1))
        self.assertIn("extract_goal using qedai_hole_1", harness.checked[0])
        self.assertEqual(len(harness.lemmas), 2)
        self.assertTrue(all(lemma.startswith("import Mathlib\n\nopen Finset\n\ntheorem qedai_hole_") for lemma in harness.lemmas))
        self.assertEqual(result.proof_source, harness.final[0])
        self.assertNotIn("sorry", result.proof_source)
        self.assertNotIn("extract_goal", result.proof_source)
        # the trusted statement and docstring are the root's own
        self.assertIn("/-- Demo target. -/", result.proof_source)
        self.assertIn("\ntheorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by\n", result.proof_source)

    def test_a_sketch_lean_rejects_is_revised_with_the_errors(self):
        broken = "T.lean:8:2: error: unknown identifier 'h₃'\nT.lean:6:8: warning: declaration uses `sorry`\n"
        harness = Harness([reply(SKETCH_BODY), reply(SKETCH_BODY.replace("⟨h₁, h₂⟩", "⟨h₁,  h₂⟩"))],
                          [(1, broken, False), (0, LEAN_OUTPUT.replace("hole_1", "hole_3").replace("hole_2", "hole_4"), False)])
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.sketch_rejections, {"lean_error": 1})
        self.assertEqual(len(harness.prompts), 2)
        self.assertIn("unknown identifier 'h₃'", harness.prompts[1])
        self.assertIn("Your previous sketch was", harness.prompts[1])

    def test_a_bare_sorry_is_not_a_sketch_but_one_step_is(self):
        trivial = "theorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by\n  sorry\n"
        harness = Harness([reply(trivial), "no code at all"], [])
        result = harness.run()
        self.assertFalse(result.success)
        self.assertEqual(harness.checked, [])
        self.assertEqual(result.sketch_rejections.get("bare_sorry"), 1)
        self.assertIn("whole proof is a single `sorry`", harness.prompts[1])
        self.assertTrue(result.error_message.startswith("Sketch-and-prove"))
        # One `have` step is a decomposition: Lean sees it and the prover proves the step.
        one_step = (
            "theorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by\n"
            "  have h₁ : n * n ≥ 4 := by\n    sorry\n  exact ⟨h₁, by omega⟩\n"
        )
        one_output = (
            "theorem qedai_hole_1 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 := sorry\n"
            "T.lean:5:8: warning: declaration uses `sorry`\n"
        )
        harness = Harness([reply(one_step)], [(0, one_output, False)])
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.holes, result.holes_proved, len(harness.checked)), (1, 1, 1))
        # The old minimum of two steps can be asked for; then it is refused unseen.
        harness = Harness([reply(one_step), "no code"], [], min_holes=2)
        result = harness.run()
        self.assertFalse(result.success)
        self.assertEqual(harness.checked, [])
        self.assertEqual(result.sketch_rejections.get("too_few_gaps"), 1)
        self.assertIn("at least 2", harness.prompts[1])

    def test_a_reply_without_gaps_is_checked_as_a_complete_proof(self):
        complete = "theorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by\n  constructor <;> nlinarith\n"
        harness = Harness([reply(complete)], [])
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(harness.checked, [])     # no sketch check and no gap: the verifier decides
        self.assertEqual(harness.lemmas, [])
        self.assertEqual(result.proof_source, harness.final[0])
        self.assertIn("constructor <;> nlinarith", result.proof_source)
        self.assertIn("/-- Demo target. -/", result.proof_source)
        self.assertEqual(
            (result.complete_proofs_checked, result.complete_proofs_verified, result.final_checks), (1, 1, 1)
        )
        self.assertEqual(result.sketch_rejections, {})
        self.assertEqual(result.sketches_valid, 0)

    def test_a_rejected_complete_proof_comes_back_with_the_errors_and_is_kept_for_refinement(self):
        wrong = "theorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by\n  constructor <;> linarith\n"
        harness = Harness([reply(wrong), reply(SKETCH_BODY)], [(0, LEAN_OUTPUT, False)], reject_final=("linarith",))
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.sketch_rejections, {"complete_proof_rejected": 1})
        self.assertEqual((result.complete_proofs_checked, result.complete_proofs_verified), (1, 0))
        self.assertIn("Lean rejected it as a complete proof", harness.prompts[1])
        self.assertIn("linarith failed", harness.prompts[1])
        self.assertIn("Your previous sketch was", harness.prompts[1])
        self.assertEqual(len(result.partial_candidates), 1)
        self.assertEqual(result.partial_candidates[0]["origin"], "sketch")
        self.assertIn("constructor <;> linarith", result.partial_candidates[0]["source"])

    def test_a_changed_statement_is_replaced_by_the_trusted_one_and_axioms_refused(self):
        weaker = SKETCH_BODY.replace("(hn : 2 ≤ n)", "(hn : 5 ≤ n)", 1)
        harness = Harness([reply(weaker)], [(0, LEAN_OUTPUT, False)])
        result = harness.run()
        self.assertIn("theorem demo (n : ℕ) (hn : 2 ≤ n)", harness.checked[0])
        self.assertNotIn("5 ≤ n", harness.checked[0])
        cheat = "axiom magic : False\n\n" + SKETCH_BODY
        harness = Harness([reply(cheat)], [])
        result = harness.run()
        self.assertFalse(result.success)
        self.assertEqual(harness.checked, [])

    def test_an_unprovable_gap_is_sketched_again_and_then_gives_up(self):
        nested_reply = (
            "```lean4\nimport Mathlib\n\nopen Finset\n\n"
            "theorem qedai_hole_2 (n : ℕ) (hn : 2 ≤ n)\n  (h₁ : n * n ≥ 4) : 0 < n := by\n"
            "  have k : 1 ≤ n := by\n    sorry\n  omega\n```"
        )
        nested_output = "theorem qedai_hole_3 (n : ℕ) (hn : 2 ≤ n) (h₁ : n * n ≥ 4) : 1 ≤ n := sorry\n"
        # depth 1: the gap "0 < n" fails, its own sketch reduces it to "1 ≤ n", which is proved
        harness = Harness([reply(SKETCH_BODY), nested_reply],
                          [(0, LEAN_OUTPUT, False), (0, nested_output, False)],
                          unprovable=(": 0 < n",), max_depth=1)
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.recursive_sketches, 1)
        self.assertEqual((result.holes, result.holes_proved), (3, 3))
        self.assertIn("have k : 1 ≤ n := by", result.proof_source)
        # depth 0: no second sketch, the problem stays unsolved and says why
        harness = Harness([reply(SKETCH_BODY)], [(0, LEAN_OUTPUT, False)], unprovable=(": 0 < n",), max_depth=0)
        result = harness.run()
        self.assertFalse(result.success)
        self.assertEqual(harness.final, [])
        self.assertIn("no complete proof", result.error_message)
        self.assertTrue(any("linarith failed" in item for item in result.failure_evidence))

    def test_a_gap_that_depends_on_an_open_value_is_rejected(self):
        output = LEAN_OUTPUT.replace(": 0 < n := sorry", ":\n  let c := sorry\n  c < n := sorry")
        harness = Harness([reply(SKETCH_BODY)], [(0, output, False)])
        result = harness.run()
        self.assertFalse(result.success)
        self.assertEqual(result.sketch_rejections.get("gap_depends_on_gap"), 1)
        self.assertEqual(harness.lemmas, [])
        self.assertIn("never as a value", harness.prompts[1])

    def test_gaps_with_unnamed_hypotheses_are_rejected(self):
        output = LEAN_OUTPUT.replace("(hn : 2 ≤ n) : n * n ≥ 4", "(a✝ : 2 ≤ n) : n * n ≥ 4")
        harness = Harness([reply(SKETCH_BODY)], [(0, output, False)])
        result = harness.run()
        self.assertFalse(result.success)
        self.assertEqual(result.sketch_rejections.get("inaccessible_names"), 1)
        self.assertEqual(harness.lemmas, [])


class TestSettings(unittest.TestCase):
    def test_fallback_strategy(self):
        self.assertEqual(FALLBACK_STRATEGIES, ("classic", "sketch", "sketch+classic"))
        self.assertEqual(resolve_fallback_strategy("", 0), "classic")
        self.assertEqual(resolve_fallback_strategy(" Sketch ", 1), "sketch")
        with self.assertRaises(ValueError):
            resolve_fallback_strategy("sketch", 0)   # no prover for the gaps
        with self.assertRaises(ValueError):
            resolve_fallback_strategy("dfs", 1)

    def test_pipeline_runs_the_sketch_step_after_the_prover_and_before_planning(self):
        from backend.src.steps.sketch_prove import SketchProveResult
        from backend.src.steps.whole_proof import WholeProofResult
        from tests.test_model_vs_qedai import TestPipelineMode

        def solve(strategy, sketch_result):
            failed = WholeProofResult(success=False, samples_generated=8, error_message="none verified")
            orchestrator = TestPipelineMode.orchestrator(failed, "full")  # its planner raises if reached
            orchestrator.fallback_strategy = strategy
            calls = []

            async def run_sketch(autoformalize_result, informal, model_name, component_metrics):
                calls.append(autoformalize_result.formal_statement)
                return sketch_result

            orchestrator._run_sketch_prove = run_sketch
            result = asyncio.run(orchestrator.solve_problem(
                "Prove it.", use_multi_agent=False, formal_statement="import Mathlib\n\ntheorem t : True := by",
            ))
            return result, calls

        proof = "import Mathlib\n\ntheorem t : True := by\n  trivial\n"
        result, calls = solve("sketch", SketchProveResult(success=True, proof_source=proof, holes=2))
        self.assertTrue(result.success)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.lean_proof, proof)
        self.assertEqual(result.strategy["planning_strategy"], "sketch_prove")
        self.assertEqual(result.components_used[-2:], ["WholeProofStep", "SketchProveStep"])

        unsolved = SketchProveResult(
            success=False, error_message="Sketch-and-prove: 1 of 3 gaps proved in 1 compiled sketch(es); no complete proof",
            failure_evidence=["[Sketch:gap theorem qedai_hole_2 …] linarith failed"],
        )
        result, _ = solve("sketch", unsolved)   # "sketch" stops here: the planner is never reached
        self.assertFalse(result.success)
        self.assertTrue(result.error_message.startswith("Sketch-and-prove"))
        self.assertIn("linarith failed", result.lean_output)

    def test_failure_category(self):
        self.assertEqual(
            _failure_category(
                pipeline_success=False, statement_match=False, timed_out=False,
                error_message="Sketch-and-prove: 1 of 3 gaps proved in 1 compiled sketch(es); no complete proof",
                lean_output="[Sketch:gap] type mismatch",
            ),
            "sketch_unsolved",
        )


if __name__ == "__main__":
    unittest.main()
