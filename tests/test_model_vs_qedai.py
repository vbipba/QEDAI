"""Trust fixes and the model-alone baseline behind docs/MODEL_VS_QEDAI.md.

* Lean's "declaration uses sorry" warning fails a proof even when no `sorry`
  is written (the ``stop`` tactic, a partial ``apply?``, ``sorryAx``).
* ``#print axioms`` output is matched under the theorem's namespaced name.
* ``QEDAI_PIPELINE_MODE=prover-only`` stops after the whole-proof prover(s).
"""

import asyncio
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.src.core.qedai_orchestrator import (
    PIPELINE_MODES,
    QEDAIOrchestrator,
    resolve_pipeline_mode,
)
from backend.src.steps.whole_proof import (
    GENERIC_PROFILE,
    GOEDEL_PROFILE,
    KIMINA_PROFILE,
    RootTheorem,
    WholeProofResult,
    resolve_prompt_profile,
)
from backend.src.verifier.lean_verifier import (
    LeanVerifier,
    forbidden_trust_tokens,
    promote_sorry_warnings,
    sorry_warnings,
)
from benchmarks.minif2f.runner import _failure_category
from benchmarks.proofbench.lean_env import parse_axioms, qualified_theorem_name

WARNING_BACKTICK = "C:/tmp/x.lean:11:8: warning: declaration uses `sorry`"
WARNING_QUOTE = "/scratch/u/x.lean:3:8: warning: declaration uses 'sorry'"


class TestSorryDetection(unittest.TestCase):
    def test_warnings_in_both_quote_styles_are_found_and_promoted(self):
        output = f"{WARNING_BACKTICK}\nsome info\n{WARNING_QUOTE}\n"
        self.assertEqual(sorry_warnings(output), [WARNING_BACKTICK, WARNING_QUOTE])
        promoted = promote_sorry_warnings(output)
        self.assertIn("C:/tmp/x.lean:11:8: error: declaration uses `sorry`", promoted)
        self.assertIn("/scratch/u/x.lean:3:8: error: declaration uses 'sorry'", promoted)
        self.assertIn("some info", promoted)
        self.assertEqual(sorry_warnings(promoted), [])

    def test_other_warnings_are_left_alone(self):
        output = "x.lean:1:0: warning: unused variable `h`"
        self.assertEqual(promote_sorry_warnings(output), output)

    def test_token_scan_catches_sorry_ax(self):
        self.assertEqual(forbidden_trust_tokens("theorem t : False := by\n  exact sorryAx _ false"), ["sorryax"])
        self.assertEqual(forbidden_trust_tokens("theorem t : True := by\n  trivial -- sorryAx"), [])

    def test_verifier_fails_a_proof_lean_only_warns_about(self):
        verifier = LeanVerifier(SimpleNamespace(lean_executable="lean"))
        completed = SimpleNamespace(returncode=0, stdout=(WARNING_BACKTICK + "\n").encode(), stderr=b"")
        with patch("backend.src.verifier.lean_verifier.subprocess.run", return_value=completed):
            result = asyncio.run(verifier._verify_with_lean_cli("x.lean", timeout=5))
        self.assertFalse(result.success)
        self.assertTrue(any("declaration uses" in error["message"] for error in result.errors))
        self.assertIn("error: declaration uses `sorry`", result.lean_output)

    def test_verifier_still_accepts_a_clean_compile(self):
        verifier = LeanVerifier(SimpleNamespace(lean_executable="lean"))
        completed = SimpleNamespace(returncode=0, stdout=b"x.lean:1:0: warning: unused variable `h`\n", stderr=b"")
        with patch("backend.src.verifier.lean_verifier.subprocess.run", return_value=completed):
            result = asyncio.run(verifier._verify_with_lean_cli("x.lean", timeout=5))
        self.assertTrue(result.success)


class TestAxiomNames(unittest.TestCase):
    SOURCE = (
        "import Mathlib\n\nopen Finset\n\n"
        "/- namespace Fake (inside a comment, ignored) -/\n"
        "namespace RangeCapturing\n\n"
        "noncomputable section\n"
        "def stripFamily (d : ℕ) : ℕ := d\n"
        "end\n\n"
        "/-- docstring -/\n"
        "theorem P034 (d : ℕ) : stripFamily d = d := by\n  rfl\n"
    )

    def test_namespaced_theorem(self):
        self.assertEqual(qualified_theorem_name(self.SOURCE, "P034"), "RangeCapturing.P034")

    def test_top_level_and_closed_namespaces(self):
        self.assertEqual(qualified_theorem_name("theorem P001 : True := trivial", "P001"), "P001")
        closed = "namespace A\ndef f := 1\nend A\ntheorem P002 : True := trivial"
        self.assertEqual(qualified_theorem_name(closed, "P002"), "P002")
        nested = "namespace A\nnamespace B.C\nsection S\ntheorem P003 : True := trivial"
        self.assertEqual(qualified_theorem_name(nested, "P003"), "A.B.C.P003")
        self.assertEqual(qualified_theorem_name(nested, "_root_.P003"), "P003")
        self.assertEqual(qualified_theorem_name("namespace A\n", "Missing"), "Missing")

    def test_parse_accepts_the_qualified_name(self):
        output = "'RangeCapturing.P034' depends on axioms: [propext, Classical.choice, Quot.sound]"
        self.assertIsNone(parse_axioms(output, "P034"))  # the old behaviour, kept for bare names
        self.assertEqual(
            parse_axioms(output, "P034", "RangeCapturing.P034"),
            ("propext", "Classical.choice", "Quot.sound"),
        )
        self.assertEqual(parse_axioms("'P001' does not depend on any axioms", "P001", "P001"), ())
        self.assertIsNone(parse_axioms("'Other.P034' depends on axioms: []", "P034", "RangeCapturing.P034"))

    def test_sorry_ax_is_reported(self):
        output = "'RangeCapturing.P034' depends on axioms: [propext, sorryAx, Classical.choice, Quot.sound]"
        self.assertIn("sorryAx", parse_axioms(output, "P034", "RangeCapturing.P034"))


class TestGenericProfile(unittest.TestCase):
    def test_resolution_by_model_name(self):
        self.assertIs(resolve_prompt_profile("glm-4.6"), GENERIC_PROFILE)
        self.assertIs(resolve_prompt_profile("qwen3-30b"), GENERIC_PROFILE)
        self.assertIs(resolve_prompt_profile("Goedel-LM/Goedel-Prover-V2-32B"), GOEDEL_PROFILE)
        self.assertIs(resolve_prompt_profile("deepseek-ai/DeepSeek-Prover-V2-7B"), GOEDEL_PROFILE)
        self.assertIs(resolve_prompt_profile("AI-MO/Kimina-Prover-72B"), KIMINA_PROFILE)
        self.assertIs(resolve_prompt_profile("my-model", "generic"), GENERIC_PROFILE)

    def test_prover_extra_body_switches_glm_thinking_off(self):
        from backend.src.steps.whole_proof import WholeProofStep
        from backend.src.utils.config import AIConfig

        off = '{"chat_template_kwargs": {"enable_thinking": false}}'
        env = {
            "QEDAI_PROVER_MODEL_NAME": "glm-4.6", "QEDAI_PROVER_EXTRA_BODY": off,
            "QEDAI_PROVER2_MODEL_NAME": "Goedel-LM/Goedel-Prover-V2-32B", "QEDAI_PROVER2_ENDPOINT": "http://x/v1",
        }
        with patch.dict("os.environ", env):
            first, second = AIConfig().prover_configs()
        self.assertEqual(
            WholeProofStep._extra_body(first), {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        )
        self.assertEqual(WholeProofStep._extra_body(second), {})  # a model family's switch is not inherited
        with patch.dict("os.environ", {"QEDAI_PROVER_EXTRA_BODY": "[1]"}):
            with self.assertRaises(ValueError):
                AIConfig().prover_extra_body_dict()

    def test_prompt_carries_statement_and_informal_text(self):
        root = RootTheorem(preamble="import Mathlib", declaration="theorem t : 1 + 1 = 2", name="t")
        prompt = GENERIC_PROFILE.first_round.format(statement=root.prompt_statement, informal="One plus one.")
        self.assertIn("theorem t : 1 + 1 = 2 := by\n  sorry", prompt)
        self.assertIn("One plus one.", prompt)
        self.assertIn("```lean4", prompt)


class TestPipelineMode(unittest.TestCase):
    def test_resolution(self):
        self.assertEqual(PIPELINE_MODES, ("full", "prover-only", "loop"))
        self.assertEqual(resolve_pipeline_mode("", 0), "full")
        self.assertEqual(resolve_pipeline_mode(" Prover-Only ", 1), "prover-only")
        self.assertEqual(resolve_pipeline_mode("loop", 0), "loop")   # needs no prover
        with self.assertRaises(ValueError):
            resolve_pipeline_mode("prover-only", 0)
        with self.assertRaises(ValueError):
            resolve_pipeline_mode("llm-only", 1)

    @staticmethod
    def orchestrator(result: WholeProofResult, mode: str):
        class Step:
            model_name = "AI-MO/Kimina-Prover-72B"

            async def prove(self, formal, verifier, fallback_imports=(), informal=""):
                return result

        class Planner:
            async def plan_proof(self, *args, **kwargs):
                raise AssertionError("the planner must not run in prover-only mode")

        orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
        orchestrator.logger = logging.getLogger("test-prover-only")
        orchestrator.whole_proof_steps = [Step()]
        orchestrator.whole_proof_step = orchestrator.whole_proof_steps[0]
        orchestrator.pipeline_mode = mode
        orchestrator.proof_planner = Planner()
        orchestrator.lean_verification_step = SimpleNamespace()
        orchestrator._reset_llm_usage = lambda: None
        orchestrator._usage_result_fields = lambda: {}
        return orchestrator

    def solve(self, orchestrator):
        return asyncio.run(
            orchestrator.solve_problem(
                "Prove it.",
                use_multi_agent=False,
                formal_statement="import Mathlib\n\ntheorem t : True := by",
            )
        )

    def test_unsolved_stops_before_planning(self):
        failed = WholeProofResult(success=False, samples_generated=4, error_message="4 samples, none verified")
        failed.failure_evidence = [
            "[WholeProof:round0:sample0] error: unknown identifier 'Finset.card_le_of_subset'",
            "[WholeProof:round0:sample1] statement_changed: the reply does not restate the theorem exactly",
        ]
        result = self.solve(self.orchestrator(failed, "prover-only"))
        self.assertFalse(result.success)
        self.assertEqual(result.strategy["planning_strategy"], "prover_only")
        self.assertEqual(result.strategy["whole_proof_samples"], 4)
        self.assertTrue(result.error_message.startswith("Prover-only mode:"))
        self.assertIn("WholeProofStep", result.components_used)
        self.assertIn("sample0] error: unknown identifier", result.lean_output)
        self.assertIn("sample1] statement_changed", result.lean_output)

    def test_solved_reports_the_whole_proof(self):
        solved = WholeProofResult(success=True, proof_source="theorem t : True := by\n  trivial\n")
        result = self.solve(self.orchestrator(solved, "prover-only"))
        self.assertTrue(result.success)
        self.assertEqual(result.strategy["planning_strategy"], "whole_proof")

    def test_failure_category(self):
        self.assertEqual(
            _failure_category(
                pipeline_success=False,
                statement_match=False,
                timed_out=False,
                error_message="Prover-only mode: AI-MO/Kimina-Prover-72B: type mismatch",
                lean_output="",
            ),
            "prover_only_unsolved",
        )


class TestComparisonReport(unittest.TestCase):
    @staticmethod
    def write_run(directory, records, recheck=None):
        import json

        directory.mkdir(parents=True)
        (directory / "attempts.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
        if recheck is not None:
            (directory / "axiom_recheck.json").write_text(json.dumps({"results": recheck}), encoding="utf-8")

    @staticmethod
    def record(problem_id, solved, category="calibration", tokens=100, seconds=10.0):
        return {
            "problem_key": f"main/{problem_id}", "problem_id": problem_id, "attempt": 1,
            "category": category, "benchmark_success": solved,
            "total_tokens": tokens, "wall_time_seconds": seconds,
        }

    def test_mcnemar_exact(self):
        from scripts.compare_runs import mcnemar_exact

        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(0, 6), 2 / 64)
        self.assertAlmostEqual(mcnemar_exact(3, 3), 1.0)

    def test_pairs_arms_and_applies_the_axiom_recheck(self):
        import tempfile
        from pathlib import Path

        from scripts.compare_runs import compare, discover, render

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_run(root / "alone-goedel", [
                self.record("P001", True), self.record("P002", False), self.record("P003", False),
            ])
            self.write_run(
                root / "qedai-goedel",
                [
                    self.record("P001", True, tokens=300), self.record("P002", True, tokens=500),
                    self.record("P003", False, category="research"), self.record("P004", True),
                ],
                # P003's proof was rejected only by the old namespace bug.
                recheck=[{"problem_key": "main/P003", "ok": True, "verdict": "pass"}],
            )
            arms = discover([str(root)])
            summary = compare(arms["goedel"]["alone"], arms["goedel"]["qedai"])
            self.assertEqual(summary["problems"], 3)  # P004 has no alone result yet
            self.assertEqual((summary["alone"], summary["qedai"], summary["both"]), (1, 3, 1))
            self.assertEqual(summary["only_qedai"], ["P002", "P003"])
            self.assertEqual(summary["unfinished"], {"alone_only": 0, "qedai_only": 1})
            self.assertEqual(summary["by_group"]["research"]["qedai"], 1)
            report = render({"goedel": summary})
            self.assertIn("| goedel | 3 | 1 | 3 | 1 | 0 | 2 |", report)


class TestRecheckVerdicts(unittest.TestCase):
    def test_verdicts(self):
        from scripts.recheck_axioms import verdict

        self.assertEqual(verdict(["propext"], True), "pass")
        self.assertEqual(verdict(["propext", "sorryAx"], False), "uses_sorry")
        self.assertEqual(verdict(["Lean.ofReduceBool"], False), "other_axioms")
        self.assertEqual(verdict([], False), "check_failed")


if __name__ == "__main__":
    unittest.main()
