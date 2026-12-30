"""V2 stage 9: rule repair, model repair with notes, and the hand-back to stage 2."""

import asyncio
import logging
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.src.steps.error_repair import RobustSERAVGPController
from backend.src.steps.refinement import (
    FailedCandidate,
    RefinementLoop,
    as_candidates,
    describe_change,
    error_count,
    first_error,
    notes_for_replan,
)
from backend.src.steps.whole_proof import assemble_candidate, split_root
from backend.src.utils.config import AIConfig
from tests.test_sketch_prove import LEAN_OUTPUT, ROOT, reply
from tests.test_v2_informal_steps import COMMENTED_BODY, InformalHarness

ROOT_OBJ = split_root(ROOT)
BROKEN = assemble_candidate(ROOT_OBJ, f"{ROOT_OBJ.declaration} := by\n  constructor\n  · nlinarith\n  · linarith\n")
# Lean's message for the broken proof: the second bullet (line 10 of the assembled
# source) leaves its goal open.  SERA classifies this as unsolved_goals, one of the
# categories it has deterministic repairs for.
BROKEN_OUTPUT = "T.lean:10:4: error: unsolved goals\nn : ℕ\nhn : 2 ≤ n\n⊢ 0 < n\n"
GOOD_BODY = f"{ROOT_OBJ.declaration} := by\n  constructor\n  · nlinarith\n  · omega\n"


class Scripted:
    """A verifier that accepts sources containing ``omega`` and a model that answers from a list."""

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.prompts, self.checked = [], []

    async def verify(self, proof_id, source):
        self.checked.append(source)
        ok = "omega" in source and "sorry" not in source
        return SimpleNamespace(is_valid=ok, lean_output="" if ok else BROKEN_OUTPUT)

    async def model(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else ""


def candidate(source=BROKEN, output=BROKEN_OUTPUT, origin="prover"):
    return {"source": source, "lean_output": output, "origin": origin, "errors": error_count(output)}


class TestText(unittest.TestCase):
    def test_error_count_and_first_error(self):
        output = "A.lean:3:2: error: unknown identifier 'foo'\nA.lean:5:0: warning: x\nA.lean:9:4: error: type mismatch\n"
        self.assertEqual(error_count(output), 2)
        self.assertEqual(first_error(output), "line 3: unknown identifier 'foo'")
        self.assertEqual(first_error(""), "no message")

    def test_describe_change(self):
        self.assertEqual(describe_change("a\n  linarith\nc", "a\n  omega\nc"), "replaced `linarith` by `omega` (1 line changed)")
        self.assertTrue(describe_change("a\nb", "a\nb\n  omega").startswith("added `omega`"))
        self.assertEqual(describe_change("a", "a"), "returned the proof unchanged")

    def test_candidates_are_read_from_dicts_and_rank_sorry_last(self):
        items = as_candidates([candidate(), {"source": "x sorry", "lean_output": "", "origin": "sketch"}, {"source": ""}])
        self.assertEqual([item.origin for item in items], ["prover", "sketch"])
        self.assertEqual([item.has_sorry for item in items], [False, True])

    def test_notes_for_replan(self):
        self.assertEqual(notes_for_replan([]), "")
        text = notes_for_replan(["Round 1: replaced `a` by `b`; Lean: line 3: failed"])
        self.assertIn("Earlier attempts at this theorem failed", text)
        self.assertIn("- Round 1: replaced `a` by `b`; Lean: line 3: failed", text)


class TestLevels(unittest.TestCase):
    def test_level_1_repairs_a_failing_closer_without_the_model(self):
        scripted = Scripted()
        loop = RefinementLoop(scripted.model, scripted.verify, RobustSERAVGPController(), rule_repairs=8, rounds=3)
        # SERA replaces the failing tactic by its closers; "omega" is not among them, so
        # we make the verifier accept the first deterministic alternative instead.
        async def verify(proof_id, source):
            scripted.checked.append(source)
            ok = "assumption" in source or "simp" in source or "aesop" in source
            return SimpleNamespace(is_valid=ok, lean_output="" if ok else BROKEN_OUTPUT)
        loop.verifier = verify
        result = asyncio.run(loop.refine(ROOT, [candidate()], "A demo."))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.rule_verified, result.model_rounds), (1, 0))
        self.assertGreaterEqual(result.rule_repairs, 1)
        self.assertEqual(scripted.prompts, [])
        self.assertIn("theorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by", result.proof_source)
        self.assertIn("  · nlinarith\n  assumption\n", result.proof_source)   # the failing line was replaced
        self.assertNotIn("sorry", result.proof_source)

    def test_level_2_repairs_with_notes_and_climbs(self):
        still_broken = GOOD_BODY.replace("omega", "positivity")
        scripted = Scripted([reply(still_broken), reply(GOOD_BODY)])
        loop = RefinementLoop(scripted.model, scripted.verify, RobustSERAVGPController(), rule_repairs=2, rounds=4)
        result = asyncio.run(loop.refine(ROOT, [candidate()], "A demo."))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.model_rounds, result.model_verified), (2, 1))
        self.assertEqual(result.rule_repairs, 2)             # level 1 ran first and failed
        first, second = scripted.prompts
        self.assertIn("Lean reports:", first)
        self.assertIn("unsolved goals", first)
        self.assertIn("Informal statement: A demo.", first)
        # round 1 already knows what the rule repairs tried; round 2 also knows round 1
        self.assertIn("Earlier repairs that failed", first)
        self.assertIn("- Rule repair: Replace only the failing tactic with `assumption`", first)
        self.assertNotIn("Round 1:", first)
        self.assertIn("Round 1: replaced `· linarith` by `· positivity`", second)
        self.assertTrue(any(note.startswith("Rule repair:") for note in result.notes))
        # round 2 started from round 1's attempt (same error count), not from the original
        self.assertIn("· positivity", second.split("```lean4", 1)[1])
        self.assertEqual(result.proof_source, scripted.checked[-1])

    def test_unchanged_and_refused_replies_become_notes(self):
        scripted = Scripted([reply(BROKEN.split("\n\n", 2)[-1]), "no code here", reply(GOOD_BODY)])
        loop = RefinementLoop(scripted.model, scripted.verify, None, rounds=5)
        result = asyncio.run(loop.refine(ROOT, [candidate()]))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.model_rounds, 3)
        self.assertTrue(any("came back unchanged" in note for note in result.notes))
        self.assertTrue(any("refused before Lean" in note for note in result.notes))

    def test_a_partial_sketch_is_repaired_by_the_model_only(self):
        partial = assemble_candidate(
            ROOT_OBJ, f"{ROOT_OBJ.declaration} := by\n  have h₁ : n * n ≥ 4 := by\n    nlinarith\n  have h₂ : 0 < n := by\n    sorry\n  exact ⟨h₁, h₂⟩\n",
            allow_sorry=True,
        )
        fixed = partial.replace("    sorry", "    omega")
        scripted = Scripted([reply(fixed.split("\n\n", 2)[-1])])
        controller = RobustSERAVGPController()
        loop = RefinementLoop(scripted.model, scripted.verify, controller, rounds=2)
        result = asyncio.run(loop.refine(
            ROOT, [candidate(partial, "error: step left open, no proof found: theorem qedai_hole_2 ... : 0 < n\n", "sketch")]
        ))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.rule_repairs, 0)          # level 1 never touches a source with sorry
        self.assertIn("Replace every `sorry` by a real proof", scripted.prompts[0])
        self.assertNotIn("sorry", result.proof_source)

    def test_failure_returns_the_notes_for_the_replan(self):
        scripted = Scripted([reply(GOOD_BODY.replace("omega", "positivity"))] * 2)
        loop = RefinementLoop(scripted.model, scripted.verify, None, rounds=2)
        result = asyncio.run(loop.refine(ROOT, [candidate()], prior_notes=["older note"]))
        self.assertFalse(result.success)
        self.assertEqual(result.notes[0], "older note")
        self.assertEqual(len(result.notes), 3)
        self.assertIn("no verified proof", result.error_message)

    def test_level_2_by_the_prover_gets_source_and_lean_output(self):
        scripted = Scripted()
        turns = []

        async def repair_turn(source, lean_output):
            turns.append((source, lean_output))
            return reply(GOOD_BODY.replace("omega", "positivity")) if len(turns) == 1 else reply(GOOD_BODY)
        loop = RefinementLoop(scripted.model, scripted.verify, None, rounds=4, repair_turn=repair_turn)
        result = asyncio.run(loop.refine(ROOT, [candidate()], "A demo."))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.model_rounds, result.model_verified), (2, 1))
        self.assertEqual(scripted.prompts, [])                  # the sketch model is never asked
        self.assertEqual(turns[0], (BROKEN, BROKEN_OUTPUT))
        self.assertIn("· positivity", turns[1][0])              # the climb continues from round 1
        self.assertTrue(any(note.startswith("Round 1:") for note in result.notes))

    def test_no_candidates_and_a_failing_model_are_handled(self):
        scripted = Scripted()
        loop = RefinementLoop(scripted.model, scripted.verify, None)
        self.assertEqual(asyncio.run(loop.refine(ROOT, [])).error_message, "Refinement: no candidate to repair")

        async def broken_model(prompt):
            raise RuntimeError("gateway 529")
        loop = RefinementLoop(broken_model, scripted.verify, None, rounds=3)
        result = asyncio.run(loop.refine(ROOT, [candidate()]))
        self.assertFalse(result.success)
        self.assertEqual(result.model_rounds, 0)
        self.assertTrue(any("[Refine:model] RuntimeError" in item for item in result.failure_evidence))


class TestCandidatesFromTheStages(unittest.TestCase):
    def test_the_prover_keeps_its_closest_misses(self):
        from backend.src.steps.whole_proof import WholeProofStep
        from tests.test_kimi_api_prover import kimi_config

        step = WholeProofStep(kimi_config(prover_extra_body=""))
        replies = iter([reply(GOOD_BODY.replace("omega", "positivity")), reply(GOOD_BODY.replace("omega", "nlinarith"))])

        class LLM:
            async def ainvoke(self, messages, config=None, max_tokens=None):
                return SimpleNamespace(content=next(replies))
        step.llm = LLM()
        step.revisions = 0

        async def verify(proof_id, source):
            errors = "T.lean:8:4: error: a\nT.lean:9:4: error: b\n" if "positivity" in source else "T.lean:9:4: error: c\n"
            return SimpleNamespace(is_valid=False, lean_output=errors)
        result = asyncio.run(step.prove(ROOT, verify, samples=2))
        self.assertFalse(result.success)
        self.assertEqual([item["errors"] for item in result.failed_candidates], [1, 2])
        self.assertIn("nlinarith", result.failed_candidates[0]["source"])
        self.assertEqual(result.failed_candidates[0]["origin"], "prover")

    def test_the_prover_repairs_in_its_own_revision_format(self):
        from backend.src.steps.whole_proof import REVISION_PROMPT, WholeProofStep
        from tests.test_kimi_api_prover import kimi_config

        step = WholeProofStep(kimi_config(
            prover_model_name="Goedel-LM/Goedel-Prover-V2-32B", prover_prompt_profile="goedel", prover_extra_body="",
        ))
        seen = []

        class LLM:
            async def ainvoke(self, messages, config=None, max_tokens=None):
                seen.append((messages, max_tokens))
                return SimpleNamespace(content=reply(GOOD_BODY))
        step.llm = LLM()
        answer = asyncio.run(step.repair(ROOT, BROKEN, BROKEN_OUTPUT, ["Mathlib"], "A demo."))
        self.assertIn("omega", str(answer))
        self.assertFalse(answer.truncated)
        (messages, max_tokens), = seen
        self.assertEqual([role for role, _ in messages], ["user", "assistant", "user"])
        self.assertTrue(messages[0][1].startswith("Complete the following Lean 4 code:"))
        self.assertEqual(messages[1][1], f"```lean4\n{BROKEN.rstrip()}\n```")
        self.assertTrue(messages[2][1].startswith(REVISION_PROMPT.split("{")[0] + "0)"))
        self.assertIn("<error>", messages[2][1])                # Goedel's error layout
        self.assertEqual(max_tokens, 32768)

    def test_a_sketch_with_an_open_step_leaves_a_partial_candidate(self):
        harness = InformalHarness([reply(COMMENTED_BODY)], [(0, LEAN_OUTPUT, False)], unprovable=("0 < n",))
        result = harness.run()
        self.assertFalse(result.success)
        self.assertEqual(len(result.partial_candidates), 1)
        partial = result.partial_candidates[0]
        self.assertEqual((partial["origin"], partial["errors"]), ("sketch", 1))
        # the proved step applies its verified lemma, which sits before the root theorem
        self.assertIn("theorem qedai_hole_1 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 := by\n  omega", partial["source"])
        self.assertIn("have h₁ : n * n ≥ 4 := by\n    (\n        exact qedai_hole_1 n hn\n      )", partial["source"])
        self.assertIn("have h₂ : 0 < n := sorry", partial["source"])
        self.assertIn("step left open", partial["lean_output"])


class TestWiring(unittest.TestCase):
    def test_run_refinement_uses_the_sketch_model_and_counts(self):
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        calls = []

        class Formalizer:
            async def complete(self, prompt, system_prompt=None, model_name=None, max_tokens=None):
                calls.append((system_prompt.split(".")[0], model_name, max_tokens))
                return reply(GOOD_BODY)

        async def verify(proof_id, proof_code, original_code):
            return SimpleNamespace(is_valid="omega" in proof_code, lean_output="" if "omega" in proof_code else BROKEN_OUTPUT)

        orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
        orchestrator.logger = logging.getLogger("test-refine-wiring")
        orchestrator.config = SimpleNamespace(
            refine_rule_repairs=0, refine_rounds=3, refine_candidates=2, refine_time_budget=60.0,
            refine_max_tokens=0, sketch_max_tokens=16384,
        )
        orchestrator.dpps_formalizer = Formalizer()
        orchestrator.sketch_formalizer = Formalizer()
        orchestrator.error_repair = RobustSERAVGPController()
        orchestrator.lean_verification_step = SimpleNamespace(_verify_single_proof=verify)
        metrics = {}
        result = asyncio.run(orchestrator._run_refinement(
            SimpleNamespace(formal_statement=ROOT, required_imports=["Mathlib"]), "A demo.", "glm-4.6", metrics,
            [candidate()],
        ))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(calls, [("You are an expert in Lean 4 with Mathlib", None, 16384)])
        refinement = metrics["refinement"]
        self.assertEqual((refinement["calls"], refinement["candidates"], refinement["model_rounds"], refinement["verified"]), (1, 1, 1, 1))

    def test_run_refinement_by_the_prover(self):
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        sketch_calls, prover_calls = [], []

        class Formalizer:
            async def complete(self, prompt, system_prompt=None, model_name=None, max_tokens=None):
                sketch_calls.append(prompt)
                return reply(GOOD_BODY)

        class Prover:
            async def repair(self, formal_source, source, lean_output, fallback_imports=(), informal=""):
                prover_calls.append((source, lean_output, list(fallback_imports), informal))
                return reply(GOOD_BODY)

        async def verify(proof_id, proof_code, original_code):
            return SimpleNamespace(is_valid="omega" in proof_code, lean_output="" if "omega" in proof_code else BROKEN_OUTPUT)

        def orchestrator_with(refine_model, provers):
            orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
            orchestrator.logger = logging.getLogger("test-refine-prover")
            orchestrator.config = SimpleNamespace(
                refine_rule_repairs=0, refine_rounds=3, refine_candidates=2, refine_time_budget=60.0,
                refine_max_tokens=0, sketch_max_tokens=16384, refine_model=refine_model,
            )
            orchestrator.dpps_formalizer = Formalizer()
            orchestrator.sketch_formalizer = None
            orchestrator.whole_proof_steps = provers
            orchestrator.error_repair = RobustSERAVGPController()
            orchestrator.lean_verification_step = SimpleNamespace(_verify_single_proof=verify)
            return orchestrator

        def run(orchestrator):
            return asyncio.run(orchestrator._run_refinement(
                SimpleNamespace(formal_statement=ROOT, required_imports=["Mathlib"]), "A demo.", "qwen", {},
                [candidate()],
            ))

        result = run(orchestrator_with("prover", [Prover()]))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(prover_calls, [(BROKEN, BROKEN_OUTPUT, ["Mathlib"], "A demo.")])
        self.assertEqual(sketch_calls, [])
        # no prover in the arm: the sketch model repairs, as before
        self.assertTrue(run(orchestrator_with("prover", [])).success)
        self.assertEqual(len(sketch_calls), 1)

    def test_settings(self):
        with patch.dict(os.environ, {}, clear=False):
            for name in ("QEDAI_REFINE", "QEDAI_REFINE_ROUNDS", "QEDAI_REFINE_REPLAN", "QEDAI_REPLAN_TIME_BUDGET",
                         "QEDAI_REFINE_MODEL", "QEDAI_SKETCH_MIN_HOLES"):
                os.environ.pop(name, None)
            config = AIConfig()
            self.assertTrue(config.refine_enabled and config.refine_replan)
            self.assertEqual((config.refine_rounds, config.refine_rule_repairs, config.refine_candidates), (6, 4, 2))
            self.assertEqual((config.refine_time_budget, config.replan_time_budget), (600.0, 600.0))
            self.assertEqual(config.refine_model, "sketch")
            self.assertEqual(config.sketch_min_holes, 1)
        with patch.dict(os.environ, {"QEDAI_REFINE": "0", "QEDAI_REFINE_ROUNDS": "2", "QEDAI_REFINE_REPLAN": "no",
                                     "QEDAI_REFINE_MODEL": "Prover", "QEDAI_SKETCH_MIN_HOLES": "2"}):
            config = AIConfig()
            self.assertFalse(config.refine_enabled or config.refine_replan)
            self.assertEqual(config.refine_rounds, 2)
            self.assertEqual(config.refine_model, "prover")
            self.assertEqual(config.sketch_min_holes, 2)


if __name__ == "__main__":
    unittest.main()
