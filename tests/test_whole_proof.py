"""Tests for the whole-proof prover step, per-role models and Lean extraction."""

import asyncio
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.src.formalizer.llm_formalizer import LLMFormalizer
from backend.src.steps.whole_proof import (
    CandidateRejected,
    WholeProofStep,
    assemble_candidate,
    extract_candidate,
    format_lean_errors,
    split_root,
)
from backend.src.utils.config import AIConfig


ROOT = Path(__file__).resolve().parents[1]

ROOT_SOURCE = """import Mathlib
import Aesop

set_option maxHeartbeats 400000

open BigOperators Real Nat Topology Rat

theorem demo (a b : ℕ) (h₀ : 0 < a ∧ 0 < b) : a + b = b + a := by"""

GOOD_REPLY = """### Plan
Commutativity. A draft that must be ignored:
```lean4
theorem demo : False := by sorry
```
### Final proof
```lean4
import Mathlib
import Aesop

set_option maxHeartbeats 0

open BigOperators Real Nat Topology Rat

theorem demo (a b : ℕ) (h₀ : 0 < a ∧ 0 < b) :
    a + b = b + a := by
  omega
```
"""


def prover_config(**overrides):
    values = dict(
        prover_model_name="Goedel-LM/Goedel-Prover-V2-32B",
        prover_endpoint="http://prover.invalid/v1",
        prover_key="EMPTY",
        prover_samples=2,
        prover_revisions=1,
        prover_max_tokens=32768,
        prover_context_tokens=40960,
        prover_temperature=1.0,
        prover_time_budget=60.0,
        prover_verify_parallelism=2,
        model_endpoint="http://main.invalid/v1",
        model_key="k",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def ainvoke(self, messages, config=None, **kwargs):
        self.calls.append((list(messages), kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(content=reply)


def fake_verifier(accept):
    seen = []

    async def verify(proof_id, source):
        seen.append(source)
        ok = accept(source)
        return SimpleNamespace(
            is_valid=ok,
            verification_time=0.5,
            lean_output="" if ok else "C:\\tmp\\x.lean:10:2: error: omega could not prove the goal\n  a b : ℕ",
            error_details=None,
        )

    verify.seen = seen
    return verify


class TestExtractionRegression(unittest.TestCase):
    def setUp(self):
        self.formalizer = LLMFormalizer.__new__(LLMFormalizer)

    def test_prop_connectives_are_preserved(self):
        code = self.formalizer._extract_lean_code(
            "```lean\ntheorem t (p q : Prop) (h : p ∧ q) : q ∨ p := by\n  exact Or.inl h.2\n```"
        )
        self.assertIn("p ∧ q", code)
        self.assertIn("q ∨ p", code)
        self.assertNotIn("&&", code)
        self.assertNotIn("||", code)

    def test_reasoning_drafts_are_not_extracted(self):
        code = self.formalizer._extract_lean_code(
            "<think>\n```lean\nexact draft\n```\n</think>\n```lean\nsimp\n```"
        )
        self.assertEqual(code, "simp")


class TestRoleModels(unittest.TestCase):
    def test_roles_fall_back_to_the_main_model(self):
        env = {"QEDAI_MODEL_NAME": "main", "OPENAI_API_KEY": "k"}
        with patch.dict(os.environ, env, clear=False):
            for name in list(os.environ):
                if name.startswith(("QEDAI_DPPS_", "QEDAI_PLANNER_", "QEDAI_FORMALIZER_")):
                    del os.environ[name]
            config = AIConfig(model_name="main", model_key="k")
            self.assertIs(config.for_role("dpps"), config)
            os.environ["QEDAI_DPPS_MODEL_NAME"] = "tactic-model"
            os.environ["QEDAI_DPPS_MODEL_ENDPOINT"] = "http://dpps.invalid/v1"
            dpps = config.for_role("dpps")
            self.assertEqual(dpps.model_name, "tactic-model")
            self.assertEqual(dpps.model_endpoint, "http://dpps.invalid/v1")
            self.assertEqual(dpps.model_key, "k")
            self.assertEqual(config.for_role("planner").model_name, "main")
            with self.assertRaises(ValueError):
                config.for_role("unknown")


class TestCandidateAssembly(unittest.TestCase):
    def setUp(self):
        self.root = split_root(ROOT_SOURCE)

    def test_root_is_split_at_the_proof_assignment(self):
        self.assertEqual(self.root.name, "demo")
        self.assertTrue(self.root.declaration.endswith("a + b = b + a"))
        self.assertTrue(self.root.prompt_statement.endswith(":= by\n  sorry\n"))
        self.assertIn("import Mathlib", self.root.preamble)

    def test_binder_default_is_not_the_proof_assignment(self):
        root = split_root("theorem t (n : Nat := 2) : n = n := by")
        self.assertTrue(root.declaration.endswith("n = n"))
        self.assertTrue(root.preamble.startswith("import Mathlib"))

    def test_last_block_is_used_and_statement_comes_from_the_root(self):
        source = assemble_candidate(self.root, extract_candidate(GOOD_REPLY))
        self.assertTrue(source.startswith(self.root.preamble))
        self.assertIn(self.root.declaration + " := by\n  omega", source)
        self.assertEqual(source.count("import Mathlib"), 1)
        self.assertNotIn("maxHeartbeats 0", source)
        self.assertNotIn("False", source)

    def test_thinking_and_truncated_replies(self):
        reply = "<think>```lean4\nbad\n```</think>\n```lean4\ngood\n```"
        self.assertEqual(extract_candidate(reply), "good")
        with self.assertRaisesRegex(CandidateRejected, "no_code_block"):
            extract_candidate("plan...\n```lean4\ntheorem demo : True := by\n  triv")

    def test_changed_statement_is_rejected(self):
        weaker = "theorem demo (a b : ℕ) : a + b = b + a := by\n  omega"
        with self.assertRaisesRegex(CandidateRejected, "statement_changed"):
            assemble_candidate(self.root, weaker)
        with self.assertRaisesRegex(CandidateRejected, "missing_root_theorem"):
            assemble_candidate(self.root, "theorem other : True := by trivial")

    def test_helper_lemmas_are_kept_but_other_commands_are_refused(self):
        statement = "theorem demo (a b : ℕ) (h₀ : 0 < a ∧ 0 < b) : a + b = b + a := by\n  exact aux a b"
        helper = "lemma aux (a b : ℕ) : a + b = b + a := by\n  omega\n\n"
        source = assemble_candidate(self.root, helper + statement)
        self.assertLess(source.index("lemma aux"), source.index("theorem demo"))
        for command in (
            "def ℕ' := Unit\n\n",
            'local notation "ℕ" => Unit\n\n',
            "instance : Add Nat := ⟨fun _ _ => 0⟩\n\n",
            "namespace Evil\n\n",
        ):
            with self.assertRaisesRegex(CandidateRejected, "unsupported_helper_command"):
                assemble_candidate(self.root, command + statement)

    def test_forbidden_constructs_are_rejected(self):
        cheat = "theorem demo (a b : ℕ) (h₀ : 0 < a ∧ 0 < b) : a + b = b + a := by\n  sorry"
        with self.assertRaisesRegex(CandidateRejected, "forbidden_construct"):
            assemble_candidate(self.root, cheat)

    def test_errors_are_rendered_in_goedel_format(self):
        source = "import Mathlib\n\ntheorem t : 1 = 2 := by\n  simp\n  rfl\n"
        text = format_lean_errors(
            source,
            "x.lean:4:2: error: simp made no progress\nx.lean:1:0: warning: unused",
        )
        self.assertIn("Error 1:", text)
        self.assertIn("  <error>simp</error>", text)
        self.assertIn("Error Message: simp made no progress", text)
        self.assertNotIn("unused", text)
        self.assertEqual(format_lean_errors(source, "lake failed"), "lake failed")


class TestOrchestratorWiring(unittest.TestCase):
    def test_prover_runs_between_formalization_and_planning(self):
        import ast

        source = (ROOT / "backend/src/core/qedai_orchestrator.py").read_text(
            encoding="utf-8"
        )
        ast.parse(source)
        markers = [
            "self._provided_formalization(",
            "await self._run_whole_proof_portfolio(",
            "self.planning_step.plan_proof(",
        ]
        positions = [source.index(marker) for marker in markers]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("self.lean_verification_step._verify_single_proof(", source)


class TestWholeProofStep(unittest.TestCase):
    def test_first_verified_sample_wins(self):
        llm = FakeLLM([GOOD_REPLY.replace("omega", "simp"), GOOD_REPLY])
        step = WholeProofStep(prover_config(), llm=llm)
        verifier = fake_verifier(lambda source: "omega" in source)
        result = asyncio.run(step.prove(ROOT_SOURCE, verifier))
        self.assertTrue(result.success)
        self.assertIn("omega", result.proof_source)
        self.assertEqual(result.samples_generated, 2)
        self.assertEqual(result.verification_calls, 2)
        self.assertEqual(result.revision_rounds, 0)
        messages, kwargs = llm.calls[0]
        self.assertEqual(len(messages), 1)
        self.assertTrue(messages[0][1].startswith("Complete the following Lean 4 code:\n\n```lean4\nimport Mathlib"))
        self.assertIn(":= by\n  sorry\n```\n\nBefore producing", messages[0][1])
        self.assertEqual(kwargs["max_tokens"], 32768)

    def test_a_reply_cut_off_at_the_token_limit_is_counted_not_refused(self):
        cut = SimpleNamespace(
            content="Let me think about the parity of n first.",
            response_metadata={"stop_reason": "max_tokens"},
            usage_metadata={"input_tokens": 500, "output_tokens": 32768, "total_tokens": 33268},
        )

        class MetadataLLM(FakeLLM):
            async def ainvoke(self, messages, config=None, **kwargs):
                self.calls.append((list(messages), kwargs))
                return self.replies.pop(0)

        llm = MetadataLLM([cut, SimpleNamespace(content=GOOD_REPLY)])
        step = WholeProofStep(prover_config(), llm=llm)
        result = asyncio.run(step.prove(ROOT_SOURCE, fake_verifier(lambda source: "omega" in source)))
        self.assertTrue(result.success)
        self.assertEqual(result.samples_generated, 2)
        self.assertEqual(result.truncated_replies, 1)
        self.assertEqual(result.rejected_candidates, 0)  # a cut-off is not a statement-guard refusal

        llm = MetadataLLM([cut, cut])
        step = WholeProofStep(prover_config(), llm=llm)
        result = asyncio.run(step.prove(ROOT_SOURCE, fake_verifier(lambda source: False)))
        self.assertFalse(result.success)
        self.assertEqual((result.truncated_replies, result.rejected_candidates), (2, 0))
        self.assertTrue(any("cut off at the token limit after 32768 output tokens" in e for e in result.failure_evidence),
                        result.failure_evidence)

    def test_verified_sample_does_not_wait_for_slower_samples(self):
        class SlowSecondLLM(FakeLLM):
            async def ainvoke(self, messages, config=None, **kwargs):
                index = len(self.calls)
                self.calls.append((list(messages), kwargs))
                if index:
                    await asyncio.sleep(30)
                return SimpleNamespace(content=GOOD_REPLY)

        import time

        step = WholeProofStep(prover_config(), llm=SlowSecondLLM([]))
        started = time.time()
        result = asyncio.run(step.prove(ROOT_SOURCE, fake_verifier(lambda s: True)))
        self.assertTrue(result.success)
        self.assertLess(time.time() - started, 10)
        self.assertEqual(result.samples_generated, 1)
        self.assertEqual(result.verification_calls, 1)

    def test_failed_sample_is_revised_with_compiler_feedback(self):
        bad = GOOD_REPLY.replace("omega", "simp")
        llm = FakeLLM([bad, GOOD_REPLY])
        step = WholeProofStep(prover_config(prover_samples=1), llm=llm)
        verifier = fake_verifier(lambda source: "omega" in source)
        result = asyncio.run(step.prove(ROOT_SOURCE, verifier))
        self.assertTrue(result.success)
        self.assertEqual(result.revision_rounds, 1)
        messages, kwargs = llm.calls[1]
        self.assertEqual([role for role, _ in messages], ["user", "assistant", "user"])
        self.assertEqual(messages[1][1], bad)
        self.assertTrue(messages[2][1].startswith("The proof (Round 0) is not correct."))
        self.assertIn("Error 1:", messages[2][1])
        self.assertIn("Error Message: omega could not prove the goal", messages[2][1])
        self.assertLess(kwargs["max_tokens"], 40960)

    def test_failure_reports_evidence_and_never_raises(self):
        llm = FakeLLM([RuntimeError("503"), "no code here", "also none"])
        step = WholeProofStep(prover_config(), llm=llm)
        verifier = fake_verifier(lambda source: True)
        result = asyncio.run(step.prove(ROOT_SOURCE, verifier))
        self.assertFalse(result.success)
        self.assertEqual(verifier.seen, [])
        self.assertEqual(result.rejected_candidates, 2)
        self.assertTrue(any("model_error" in item for item in result.failure_evidence))
        self.assertIn("no verified proof", result.error_message)

    def test_unparseable_root_skips_the_step(self):
        step = WholeProofStep(prover_config(), llm=FakeLLM([]))
        result = asyncio.run(step.prove("def x := 1", fake_verifier(lambda s: True)))
        self.assertFalse(result.success)
        self.assertIn("skipped", result.error_message)

    @unittest.skipUnless(shutil.which("lean"), "Lean executable is unavailable")
    def test_assembled_candidate_passes_real_lean(self):
        root_source = "theorem demo (a b : Nat) (h : 0 < a ∧ 0 < b) : a + b = b + a := by"
        reply = (
            "```lean4\nlemma_placeholder\n```\nFinal:\n```lean4\n"
            "theorem aux (a b : Nat) : a + b = b + a := by\n  omega\n\n"
            "theorem demo (a b : Nat) (h : 0 < a ∧ 0 < b) : a + b = b + a := by\n"
            "  exact aux a b\n```"
        )

        async def lean_verifier(proof_id, source):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "candidate.lean"
                path.write_text(source, encoding="utf-8")
                run = await asyncio.to_thread(
                    subprocess.run, ["lean", str(path)], capture_output=True, timeout=120
                )
            output = (run.stdout + run.stderr).decode("utf-8", errors="replace")
            return SimpleNamespace(
                is_valid=run.returncode == 0, lean_output=output, verification_time=0.0
            )

        for body, expected in ((reply, True), (reply.replace("omega", "rfl"), False)):
            step = WholeProofStep(
                prover_config(prover_samples=1, prover_revisions=0), llm=FakeLLM([body])
            )
            result = asyncio.run(
                step.prove(root_source, lean_verifier, fallback_imports=("Init",))
            )
            self.assertEqual(result.success, expected, result.failure_evidence)
            if not expected:
                self.assertIn("<error>", result.failure_evidence[0])


if __name__ == "__main__":
    unittest.main()
