"""The plain loop: one model writing and repairing one proof, the baseline QEDAI is measured against."""

import asyncio
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.src.steps.refinement import PlainLoop
from backend.src.utils.model_text import ModelText
from backend.src.utils.config import AIConfig
from tests.test_sketch_prove import ROOT, reply
from tests.test_v2_refinement import BROKEN_OUTPUT, GOOD_BODY, ROOT_OBJ

BAD_BODY = GOOD_BODY.replace("omega", "positivity")


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts, self.checked = [], []

    async def model(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else ""

    async def verify(self, proof_id, source):
        self.checked.append(source)
        ok = "omega" in source and "sorry" not in source
        return SimpleNamespace(is_valid=ok, lean_output="" if ok else BROKEN_OUTPUT)


class TestPlainLoop(unittest.TestCase):
    def test_a_first_draft_that_compiles_ends_the_loop(self):
        scripted = Scripted([reply(GOOD_BODY)])
        result = asyncio.run(PlainLoop(scripted.model, scripted.verify).run(ROOT, "A demo."))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.drafts, result.rounds, result.lean_checks), (1, 0, 1))
        prompt = scripted.prompts[0]
        self.assertIn("Informal statement: A demo.", prompt)
        self.assertIn("theorem demo (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 ∧ 0 < n := by\n  sorry", prompt)
        self.assertIn("Work out the mathematical argument first", prompt)
        self.assertEqual(result.proof_source, scripted.checked[0])

    def test_a_broken_draft_is_repaired_with_notes(self):
        scripted = Scripted([reply(BAD_BODY), reply(BAD_BODY.replace("positivity", "nlinarith")), reply(GOOD_BODY)])
        result = asyncio.run(PlainLoop(scripted.model, scripted.verify, rounds=5).run(ROOT, "A demo."))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.drafts, result.rounds, result.lean_checks), (1, 2, 3))
        # the repair prompts carry Lean's message and, from round 2, the note of round 1
        self.assertIn("Lean reports:", scripted.prompts[1])
        self.assertIn("unsolved goals", scripted.prompts[1])
        self.assertNotIn("Earlier repairs that failed", scripted.prompts[1])
        self.assertIn("Round 1: replaced `· positivity` by `· nlinarith`", scripted.prompts[2])
        self.assertEqual(len(result.notes), 1)

    def test_refused_drafts_are_asked_again_then_given_up(self):
        scripted = Scripted(["no code", "still no code", "nothing"])
        result = asyncio.run(PlainLoop(scripted.model, scripted.verify, draft_attempts=3).run(ROOT))
        self.assertFalse(result.success)
        self.assertEqual((result.drafts, result.rounds, result.lean_checks), (3, 0, 0))
        self.assertTrue(result.error_message.startswith("Plain loop: no compilable first draft"))

    def test_cut_off_replies_do_not_use_up_draft_attempts(self):
        cut = ModelText("I will first consider", truncated=True, output_tokens=32768, stop_reason="max_tokens")
        scripted = Scripted([cut, cut, cut, reply(GOOD_BODY)])
        result = asyncio.run(PlainLoop(scripted.model, scripted.verify, draft_attempts=3).run(ROOT))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.drafts, result.truncated, result.rounds, result.lean_checks), (4, 3, 0, 1))
        self.assertIn("[Loop:draft 1] cut off at the token limit after 32768 output tokens; asked again", result.failure_evidence)
        # but not forever: draft_attempts + 1 cut-offs end the loop
        scripted = Scripted([cut] * 6)
        result = asyncio.run(PlainLoop(scripted.model, scripted.verify, draft_attempts=3).run(ROOT))
        self.assertFalse(result.success)
        self.assertEqual((result.drafts, result.truncated), (4, 4))
        self.assertEqual(result.error_message, "Plain loop: no compilable first draft in 4 request(s), 4 cut off at the token limit")
        # a cut-off repair round is noted as such
        scripted = Scripted([reply(BAD_BODY), cut, reply(GOOD_BODY)])
        result = asyncio.run(PlainLoop(scripted.model, scripted.verify, rounds=5).run(ROOT))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.drafts, result.rounds, result.truncated), (1, 2, 1))
        self.assertIn("Round 1: the reply was cut off at the token limit after 32768 output tokens before the code", scripted.prompts[2])

    def test_the_round_budget_ends_the_loop(self):
        scripted = Scripted([reply(BAD_BODY)] + [reply(BAD_BODY.replace("positivity", f"nlinarith [sq_nonneg {k}]")) for k in range(10)])
        result = asyncio.run(PlainLoop(scripted.model, scripted.verify, rounds=3).run(ROOT))
        self.assertFalse(result.success)
        self.assertEqual((result.drafts, result.rounds), (1, 3))
        self.assertIn("3 repair round(s)", result.error_message)
        self.assertEqual(len(result.notes), 3)


class TestWiring(unittest.TestCase):
    def test_loop_mode_runs_the_model_alone_and_returns_a_record(self):
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        calls = []

        class Formalizer:
            async def complete(self, prompt, system_prompt=None, model_name=None, max_tokens=None):
                calls.append((system_prompt.split(" with")[0], model_name, max_tokens))
                return reply(GOOD_BODY)

        class Planner:
            async def plan_proof(self, *args, **kwargs):
                raise AssertionError("the planner must not run in loop mode")

        async def verify(proof_id, proof_code, original_code):
            return SimpleNamespace(is_valid="omega" in proof_code, lean_output="")

        orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
        orchestrator.logger = logging.getLogger("test-loop")
        orchestrator.config = SimpleNamespace(loop_rounds=4, loop_time_budget=60.0, loop_max_tokens=0, sketch_max_tokens=20000)
        orchestrator.pipeline_mode = "loop"
        orchestrator.whole_proof_steps = []
        orchestrator.whole_proof_step = None
        orchestrator.proof_planner = Planner()
        orchestrator.dpps_formalizer = Formalizer()
        orchestrator.sketch_formalizer = Formalizer()
        orchestrator.lean_verification_step = SimpleNamespace(_verify_single_proof=verify)
        orchestrator._reset_llm_usage = lambda: None
        orchestrator._usage_result_fields = lambda: {}
        result = asyncio.run(orchestrator.solve_problem("Prove it.", use_multi_agent=False, formal_statement=ROOT))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.strategy["planning_strategy"], "plain_loop")
        self.assertEqual((result.strategy["loop_drafts"], result.strategy["loop_rounds"]), (1, 0))
        self.assertEqual(result.components_used[-1], "PlainLoop")
        self.assertEqual(calls, [("You are an expert in mathematics and in proving theorems", None, 20000)])
        self.assertEqual(result.component_metrics["plain_loop"]["verified"], 1)
        self.assertIn("omega", result.lean_proof)

    def test_settings(self):
        with patch.dict(os.environ, {}, clear=False):
            for name in ("QEDAI_LOOP_ROUNDS", "QEDAI_LOOP_TIME_BUDGET", "QEDAI_LOOP_MAX_TOKENS"):
                os.environ.pop(name, None)
            config = AIConfig()
            self.assertEqual((config.loop_rounds, config.loop_time_budget, config.loop_max_tokens), (30, 3000.0, 0))
        with patch.dict(os.environ, {"QEDAI_LOOP_ROUNDS": "8", "QEDAI_LOOP_TIME_BUDGET": "900"}):
            config = AIConfig()
            self.assertEqual((config.loop_rounds, config.loop_time_budget), (8, 900.0))

    def test_failure_category(self):
        from benchmarks.minif2f.runner import _failure_category

        self.assertEqual(
            _failure_category(pipeline_success=False, statement_match=False, timed_out=False,
                              error_message="Plain loop: no verified proof after 1 draft(s) and 30 repair round(s)",
                              lean_output=""),
            "loop_unsolved",
        )


class TestCompareRuns(unittest.TestCase):
    def test_the_loop_arm_is_a_second_baseline(self):
        from scripts.compare_runs import BASELINES, discover, main

        def record(key, solved, tokens=1000):
            return json.dumps({"problem_key": key, "problem_id": key, "benchmark_success": solved,
                               "total_tokens": tokens, "wall_time_seconds": 10, "category": "algebra"})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = {
                "alone-kimi": [("a", False), ("b", True)],
                "loop-kimi": [("a", True), ("b", True)],
                "qedai-kimi": [("a", True), ("b", True)],
            }
            for name, rows in runs.items():
                (root / name).mkdir()
                (root / name / "attempts.jsonl").write_text("\n".join(record(k, s) for k, s in rows) + "\n", encoding="utf-8")
            arms = discover([str(root)])
            self.assertEqual(sorted(arms["kimi"]), ["alone", "loop", "qedai"])
            self.assertEqual(list(BASELINES), ["alone", "loop"])
            out = root / "numbers.json"
            with patch("sys.stdout"):
                self.assertEqual(main([str(root), "--json", str(out)]), 0)
            numbers = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(numbers["alone"]["kimi"]["alone"], 1)
            self.assertEqual(numbers["loop"]["kimi"]["alone"], 2)      # "alone" is the baseline's count in the numbers
            self.assertEqual(numbers["loop"]["kimi"]["qedai"], 2)


if __name__ == "__main__":
    unittest.main()
