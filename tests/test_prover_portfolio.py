"""Prover portfolio, Kimina prompts, declaration prefixes and named Lean diagnostics."""

import asyncio
import logging
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.src.steps import dpps as DPPS
from backend.src.steps.convergence_matcher import root_prelude
from backend.src.steps.lean_text import (
    detach_declaration_prefix,
    normalize_diagnostics,
    split_attached_tail,
    strip_comments,
)
from backend.src.steps.whole_proof import (
    GOEDEL_PROFILE,
    KIMINA_PROFILE,
    WholeProofResult,
    WholeProofStep,
    assemble_candidate,
    format_lean_errors,
    format_lean_errors_kimina,
    resolve_prompt_profile,
    split_root,
)
from backend.src.utils.config import AIConfig

PROOFBENCH_LIKE = """import Mathlib

open Finset

def IsSigning {V : Type*} (χ : V → ℤ) : Prop :=
  ∀ v, χ v = -1 ∨ χ v = 1

open Classical in
/-- The target, with a docstring
spanning two lines. -/
@[simp]
theorem P900 (p : Prop) : p ∨ ¬p := by"""


def prover_config(**overrides):
    values = dict(
        prover_model_name="AI-MO/Kimina-Prover-72B",
        prover_endpoint="http://kimina.invalid/v1",
        prover_key="EMPTY",
        prover_samples=1,
        prover_revisions=1,
        prover_max_tokens=16384,
        prover_context_tokens=40960,
        prover_temperature=0.6,
        prover_time_budget=60.0,
        prover_verify_parallelism=1,
        prover_prompt_profile="",
        model_endpoint="http://main.invalid/v1",
        model_key="k",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeLLM:
    def __init__(self, replies, delay=0.0):
        self.replies = list(replies)
        self.calls = []
        self.delay = delay

    async def ainvoke(self, messages, config=None, **kwargs):
        self.calls.append((list(messages), kwargs))
        if self.delay:
            await asyncio.sleep(self.delay)
        return SimpleNamespace(content=self.replies.pop(0) if self.replies else "")


class TestLeanText(unittest.TestCase):
    def test_named_diagnostics_become_plain(self):
        output = (
            "x.lean:2:13: error(lean.unknownIdentifier): Unknown identifier `s5`\n"
            "x.lean:3:0: warning(linter.unusedVariables): unused variable `h`\n"
            "x.lean:4:2: error: plain stays"
        )
        normalised = normalize_diagnostics(output)
        self.assertIn("x.lean:2:13: error: Unknown identifier `s5`", normalised)
        self.assertIn("x.lean:3:0: warning: unused variable `h`", normalised)
        self.assertIn("x.lean:4:2: error: plain stays", normalised)

    def test_attached_tail_holds_docstring_attributes_and_combinators(self):
        prelude = split_root(PROOFBENCH_LIKE).preamble
        head, tail = split_attached_tail(prelude)
        self.assertEqual(head + tail, prelude)
        self.assertTrue(head.rstrip().endswith("∀ v, χ v = -1 ∨ χ v = 1"))
        self.assertTrue(tail.strip().startswith("open Classical in"))
        self.assertIn("spanning two lines. -/", tail)
        self.assertTrue(tail.strip().endswith("@[simp]"))
        self.assertEqual(split_attached_tail("import Mathlib\n\ndef a := 1"), ("import Mathlib\n\ndef a := 1", ""))

    def test_detached_prelude_keeps_combinators_only(self):
        detached = detach_declaration_prefix(split_root(PROOFBENCH_LIKE).preamble)
        self.assertTrue(detached.endswith("open Classical in"))
        self.assertNotIn("docstring", detached)
        self.assertNotIn("@[simp]", detached)
        self.assertIn("def IsSigning", detached)

    def test_strip_comments_handles_nesting(self):
        self.assertEqual(strip_comments("a /- x /- y -/ z -/ b -- c\nd").replace(" ", ""), "ab\nd")


class TestPreludeForDPPS(unittest.TestCase):
    def test_subgoal_check_follows_the_combinator_not_the_docstring(self):
        prelude = root_prelude(PROOFBENCH_LIKE)
        pkg = DPPS.SubgoalPackage(
            subgoal_id=0, natural_language_statement="", formal_statement="p ∨ ¬p",
            hypotheses=[], dependencies=[], imports=["Mathlib"], lemmas=[], tactics=[],
            compute_budget=1.0, priority_score=0.0, gap_flag=False,
            context_binders="(p : Prop)", prelude=prelude,
        )
        code = DPPS.SubprocessLeanExecutor(workspace_dir=".")._build_code(pkg, ())
        # Checked against Lean 4.30: `/-- doc -/` then `set_option … in` is a parse
        # error, `open Classical in` then `set_option … in` is fine.
        self.assertIn("open Classical in\n\nset_option autoImplicit false in\ntheorem qedai_dpps_subgoal_0", code)
        self.assertNotIn("-/", code)


class TestHelperPlacement(unittest.TestCase):
    def test_helpers_go_before_the_roots_prefix(self):
        root = split_root(PROOFBENCH_LIKE)
        candidate = (
            "lemma helper (p : Prop) : p → p := id\n\n"
            "theorem P900 (p : Prop) : p ∨ ¬p := by\n  exact em p"
        )
        source = assemble_candidate(root, candidate)
        self.assertLess(source.index("lemma helper"), source.index("open Classical in"))
        self.assertLess(source.index("open Classical in"), source.index("theorem P900"))
        self.assertLess(source.index("@[simp]"), source.index("theorem P900"))
        # Without helpers the source is the root verbatim plus the body.
        plain = assemble_candidate(root, "theorem P900 (p : Prop) : p ∨ ¬p := by\n  exact em p")
        self.assertTrue(plain.startswith(root.preamble))


class TestProfiles(unittest.TestCase):
    def test_profile_resolution(self):
        self.assertIs(resolve_prompt_profile("AI-MO/Kimina-Prover-72B"), KIMINA_PROFILE)
        self.assertIs(resolve_prompt_profile("Goedel-LM/Goedel-Prover-V2-32B"), GOEDEL_PROFILE)
        self.assertIs(resolve_prompt_profile("my-local-name", "kimina"), KIMINA_PROFILE)
        with self.assertRaises(ValueError):
            resolve_prompt_profile("x", "unknown")

    def test_kimina_first_round_matches_the_model_card(self):
        llm = FakeLLM(["```lean4\nimport Mathlib\n\ntheorem demo (a : ℕ) : a = a := by\n  rfl\n```"])
        step = WholeProofStep(prover_config(), llm=llm)
        source = "import Mathlib\n\ntheorem demo (a : ℕ) : a = a := by"

        async def accept(proof_id, code):
            return SimpleNamespace(is_valid=True, verification_time=0.1, lean_output="", error_details=None)

        result = asyncio.run(step.prove(source, accept, informal="Show a = a."))
        self.assertTrue(result.success, result.error_message)
        messages, kwargs = llm.calls[0]
        self.assertEqual(messages[0], ("system", "You are an expert in mathematics and proving theorems in Lean 4."))
        self.assertEqual(
            messages[1][1],
            "Think about and solve the following problem step by step in Lean 4."
            "\n# Problem:Show a = a."
            "\n# Formal statement:\n```lean4\nimport Mathlib\n\ntheorem demo (a : ℕ) : a = a := by\n```\n",
        )
        self.assertEqual(kwargs["max_tokens"], 16384)

    def test_kimina_revision_is_the_formatted_errors_alone(self):
        bad = "```lean4\nimport Mathlib\n\ntheorem demo (a : ℕ) : a = a := by\n  simp\n  exact foo\n```"
        good = "```lean4\nimport Mathlib\n\ntheorem demo (a : ℕ) : a = a := by\n  rfl\n```"
        llm = FakeLLM([bad, good])
        step = WholeProofStep(prover_config(), llm=llm)
        source = "import Mathlib\n\ntheorem demo (a : ℕ) : a = a := by"

        async def verify(proof_id, code):
            ok = "rfl" in code
            return SimpleNamespace(
                is_valid=ok, verification_time=0.1, error_details=None,
                lean_output="" if ok else "x.lean:5:8: error(lean.unknownIdentifier): Unknown identifier `foo`",
            )

        result = asyncio.run(step.prove(source, verify, informal="a = a"))
        self.assertTrue(result.success, result.error_message)
        revision = llm.calls[1][0]
        self.assertEqual([role for role, _ in revision], ["system", "user", "assistant", "user"])
        feedback = revision[-1][1]
        self.assertTrue(feedback.startswith("# Error 1:\nError message: \nUnknown identifier `foo`"), feedback)
        self.assertIn("Lean 4 code snippet with error:\n```lean4\n", feedback)
        self.assertIn("005 >   exact foo", feedback)
        self.assertNotIn("The proof (Round", feedback)

    def test_goedel_formatter_reads_named_errors(self):
        source = "import Mathlib\n\ntheorem t : s5 = s5 := by\n  rfl\n"
        text = format_lean_errors(source, "x.lean:3:12: error(lean.unknownIdentifier): Unknown identifier `s5`")
        self.assertIn("Error 1:", text)
        self.assertIn("Unknown identifier `s5`", text)
        self.assertIn("<error>", text)

    def test_kimina_formatter_caps_errors_and_reports_system_errors(self):
        source = "\n".join(f"line {i}" for i in range(1, 11))
        output = "\n".join(f"x.lean:{i}:0: error: e{i}" for i in (2, 4, 6, 8))
        text = format_lean_errors_kimina(source, output)
        self.assertEqual(text.count("# Error "), 3)
        self.assertNotIn("e8", text)
        self.assertTrue(format_lean_errors_kimina(source, "lake: no such file").startswith("# System Error:"))


class TestPortfolioConfig(unittest.TestCase):
    def test_second_prover_inherits_settings_but_not_the_profile(self):
        env = {
            "QEDAI_PROVER2_MODEL_NAME": "AI-MO/Kimina-Prover-72B",
            "QEDAI_PROVER2_ENDPOINT": "http://kimina.invalid/v1",
            "QEDAI_PROVER2_TEMPERATURE": "0.6",
            "QEDAI_PROVER2_MAX_TOKENS": "16384",
        }
        with patch.dict(os.environ, env, clear=False):
            for name in ("QEDAI_PROVER3_MODEL_NAME", "QEDAI_PROVER4_MODEL_NAME"):
                os.environ.pop(name, None)
            config = AIConfig(
                model_name="main", model_key="k",
                prover_model_name="Goedel-LM/Goedel-Prover-V2-32B",
                prover_endpoint="http://goedel.invalid/v1",
                prover_time_budget=1500.0, prover_prompt_profile="goedel",
            )
            configs = config.prover_configs()
        self.assertEqual([c.prover_model_name for c in configs], ["Goedel-LM/Goedel-Prover-V2-32B", "AI-MO/Kimina-Prover-72B"])
        kimina = configs[1]
        self.assertEqual(kimina.prover_endpoint, "http://kimina.invalid/v1")
        self.assertEqual(kimina.prover_temperature, 0.6)
        self.assertEqual(kimina.prover_max_tokens, 16384)
        self.assertEqual(kimina.prover_time_budget, 1500.0)
        self.assertEqual(kimina.prover_prompt_profile, "")
        self.assertIs(resolve_prompt_profile(kimina.prover_model_name, kimina.prover_prompt_profile), KIMINA_PROFILE)

    def test_missing_endpoint_is_an_error(self):
        with patch.dict(os.environ, {"QEDAI_PROVER2_MODEL_NAME": "x"}, clear=False):
            os.environ.pop("QEDAI_PROVER2_ENDPOINT", None)
            with self.assertRaisesRegex(ValueError, "QEDAI_PROVER2_ENDPOINT"):
                AIConfig(model_name="main", prover_model_name="g").prover_configs()

    def test_extra_body_for_glm(self):
        config = AIConfig(model_name="glm-4.6", model_extra_body='{"chat_template_kwargs": {"enable_thinking": false}}')
        self.assertEqual(config.extra_body(), {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(AIConfig(model_name="m", model_extra_body="").extra_body(), {})
        with self.assertRaises(ValueError):
            AIConfig(model_name="m", model_extra_body="{not json").extra_body()
        from backend.src.formalizer.llm_formalizer import LLMFormalizer

        formalizer = LLMFormalizer(
            AIConfig(model_name="glm-4.6", model_key="EMPTY", model_endpoint="http://localhost:1/v1",
                     model_extra_body='{"chat_template_kwargs": {"enable_thinking": false}}')
        )
        self.assertEqual(formalizer.llm.extra_body, {"chat_template_kwargs": {"enable_thinking": False}})


class TestPortfolioRun(unittest.TestCase):
    def orchestrator(self, steps):
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
        orchestrator.logger = logging.getLogger("test-portfolio")
        orchestrator.whole_proof_steps = steps
        orchestrator.whole_proof_step = steps[0]
        return orchestrator, QEDAIOrchestrator._empty_component_metrics()

    @staticmethod
    def step(name, result, delay):
        class Step:
            model_name = name
            calls = 0
            cancelled = False

            async def prove(self, formal, verifier, fallback_imports=(), informal=""):
                type(self).calls += 1
                try:
                    await asyncio.sleep(delay)
                except asyncio.CancelledError:
                    type(self).cancelled = True
                    raise
                return result

        return Step()

    def test_first_verified_prover_wins_and_the_other_is_cancelled(self):
        slow = self.step("Goedel-LM/Goedel-Prover-V2-32B", WholeProofResult(success=False), 30)
        fast = self.step("AI-MO/Kimina-Prover-72B", WholeProofResult(success=True, proof_source="proof", samples_generated=3, verification_calls=2), 0.01)
        orchestrator, metrics = self.orchestrator([slow, fast])
        formal = SimpleNamespace(formal_statement="theorem t : True := by", required_imports=["Mathlib"])
        result, winner = asyncio.run(orchestrator._run_whole_proof_portfolio(formal, "informal", None, metrics))
        self.assertTrue(result.success)
        self.assertIs(winner, fast)
        self.assertTrue(type(slow).cancelled)
        whole = metrics["whole_proof"]
        self.assertEqual(whole["verified"], 1)
        self.assertEqual(whole["prover_kimina_prover_72b_verified"], 1)
        self.assertEqual(whole["prover_kimina_prover_72b_samples"], 3)
        self.assertEqual(whole["cancelled_provers"], 1)
        self.assertNotIn("prover_goedel_prover_v2_32b_verified", whole)

    def test_all_fail_reports_every_prover(self):
        a = self.step("A/one", WholeProofResult(success=False, error_message="no luck", samples_generated=2), 0.01)
        b = self.step("B/two", WholeProofResult(success=False, error_message="cut off", samples_generated=1), 0.02)
        orchestrator, metrics = self.orchestrator([a, b])
        formal = SimpleNamespace(formal_statement="theorem t : True := by", required_imports=[])
        result, winner = asyncio.run(orchestrator._run_whole_proof_portfolio(formal, "", None, metrics))
        self.assertIsNone(winner)
        self.assertIn("A/one: no luck", result.error_message)
        self.assertIn("B/two: cut off", result.error_message)
        self.assertEqual(metrics["whole_proof"]["samples_generated"], 3)
        self.assertEqual(metrics["whole_proof"]["verified"], 0)
        self.assertEqual(metrics["whole_proof"]["prover_one_verified"], 0)


if __name__ == "__main__":
    unittest.main()
