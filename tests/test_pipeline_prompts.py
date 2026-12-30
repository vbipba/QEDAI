"""The planner and DPPS talk to the model with their own schema, not the formalizer persona."""

import asyncio
import unittest
from types import SimpleNamespace

from backend.src.formalizer.llm_formalizer import LLMFormalizer
from backend.src.planner.proof_planner import PLANNER_SYSTEM_PROMPT, ProofPlanner
from backend.src.steps import dpps as DPPS
from backend.src.utils.llm_usage import LLMUsageTracker


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    async def ainvoke(self, messages, config=None, **kwargs):
        self.calls.append(list(messages))
        return SimpleNamespace(content=self.reply)


def formalizer_with(reply):
    formalizer = LLMFormalizer.__new__(LLMFormalizer)
    formalizer.llm = FakeLLM(reply)
    formalizer.usage_tracker = LLMUsageTracker()
    formalizer.logger = SimpleNamespace(info=lambda *a, **k: None, error=lambda *a, **k: None)
    return formalizer


SCHEMA_REPLY = """Here is the decomposition.

SG1:
NL: Show the base equality.
LEAN: n + 0 = n
HYPOTHESES: n : Nat
DEPENDS: none
DIFFICULTY: 1

SG2:
NL: Use it in the target.
LEAN: n + 0 + 0 = n
HYPOTHESES: n : Nat
DEPENDS: SG1
DIFFICULTY: 2
"""


class TestComplete(unittest.TestCase):
    def test_complete_returns_raw_text_with_own_system_prompt(self):
        formalizer = formalizer_with("<think>draft ```lean\nbad\n```</think>SG1:\nNL: x\nLEAN: True")
        text = asyncio.run(formalizer.complete("decompose", system_prompt="planner persona"))
        self.assertEqual(text, "SG1:\nNL: x\nLEAN: True")
        messages = formalizer.llm.calls[0]
        self.assertEqual([type(m).__name__ for m in messages], ["SystemMessage", "HumanMessage"])
        self.assertEqual(messages[0].content, "planner persona")
        self.assertEqual(messages[1].content, "decompose")
        self.assertEqual(formalizer.usage_tracker.snapshot().calls, 0)  # fake LLM emits no callbacks

    def test_complete_passes_a_per_request_token_limit_only_when_asked(self):
        class RecordingLLM(FakeLLM):
            def __init__(self):
                super().__init__("ok")
                self.kwargs = []

            async def ainvoke(self, messages, config=None, **kwargs):
                self.kwargs.append(dict(kwargs))
                return await super().ainvoke(messages, config=config)

        formalizer = formalizer_with("ok")
        formalizer.llm = RecordingLLM()
        asyncio.run(formalizer.complete("short answer"))
        asyncio.run(formalizer.complete("whole proof", max_tokens=8192))
        self.assertEqual(formalizer.llm.kwargs, [{}, {"max_tokens": 8192}])

    def test_complete_propagates_model_errors(self):
        formalizer = formalizer_with("")

        async def boom(*args, **kwargs):
            raise RuntimeError("503 upstream")

        formalizer.llm.ainvoke = boom
        with self.assertRaisesRegex(RuntimeError, "503"):
            asyncio.run(formalizer.complete("x"))


class TestPlannerDecomposition(unittest.TestCase):
    def planner(self, reply):
        planner = ProofPlanner.__new__(ProofPlanner)
        planner.config = SimpleNamespace(model_name="test-model")
        planner.logger = SimpleNamespace(info=lambda *a, **k: None)
        planner.llm_formalizer = formalizer_with(reply)
        return planner

    def test_schema_reply_yields_several_subgoals(self):
        planner = self.planner(SCHEMA_REPLY)
        formalization = SimpleNamespace(lean_skeleton="theorem root (n : Nat) : n + 0 + 0 = n := by")
        result = asyncio.run(planner._neuro_symbolic_planning(formalization))
        self.assertEqual(len(result.subgoals), 2)
        self.assertEqual(result.subgoals[1]["dependencies"], [0])
        self.assertEqual(result.confidence, 0.85)
        messages = planner.llm_formalizer.llm.calls[0]
        self.assertEqual(messages[0].content, PLANNER_SYSTEM_PROMPT)
        self.assertIn("SG1:", messages[1].content)

    def test_schema_survives_a_leading_lean_block(self):
        # Through formalize_problem this reply would have been reduced to the
        # ```lean block and parsed as a single root subgoal.
        planner = self.planner("```lean\n-- plan\n```\n" + SCHEMA_REPLY)
        formalization = SimpleNamespace(lean_skeleton="theorem root (n : Nat) : n + 0 + 0 = n := by")
        result = asyncio.run(planner._neuro_symbolic_planning(formalization))
        self.assertEqual(len(result.subgoals), 2)

    def test_unstructured_reply_falls_back_to_root_with_low_confidence(self):
        planner = self.planner("I would start by simplifying.")
        formalization = SimpleNamespace(lean_skeleton="theorem root : True := by")
        result = asyncio.run(planner._neuro_symbolic_planning(formalization))
        self.assertEqual(len(result.subgoals), 1)
        self.assertEqual(result.subgoals[0]["formal_statement"], "theorem root : True := by")
        self.assertEqual(result.confidence, 0.5)


class TestSubgoalDeclaration(unittest.TestCase):
    def test_bare_proposition_gets_the_planner_hypotheses_as_binders(self):
        declaration = DPPS._normalize_declaration(
            "f n = n",
            3,
            ["n : Nat", "h : ∀ x", "0 < f x", "(hn : 0 < n)", "none"],
        )
        self.assertEqual(
            declaration,
            "theorem qedai_dpps_subgoal_3 (n : Nat) (h : ∀ x, 0 < f x) (hn : 0 < n) : f n = n",
        )

    def test_full_declaration_and_empty_hypotheses_are_unchanged(self):
        full = "theorem demo (a b : Nat) : a + b = b + a := by\n  omega"
        self.assertEqual(
            DPPS._normalize_declaration(full, 0, ["a : Nat"]),
            "theorem demo (a b : Nat) : a + b = b + a",
        )
        self.assertEqual(DPPS._normalize_declaration("True", 1, []), "theorem qedai_dpps_subgoal_1 : True")

    def test_build_code_uses_the_binders(self):
        executor = DPPS.SubprocessLeanExecutor(lean_command=["never"])
        package = DPPS.SubgoalPackage(
            subgoal_id=0,
            natural_language_statement="base case",
            formal_statement="n + 0 = n",
            hypotheses=["n : Nat"],
            dependencies=[],
            imports=["Mathlib"],
            lemmas=[],
            tactics=[],
            compute_budget=10.0,
            priority_score=1.0,
            gap_flag=False,
        )
        code = executor._build_code(package, ["simp"])
        self.assertIn("theorem qedai_dpps_subgoal_0 (n : Nat) : n + 0 = n := by\n  simp", code)


class TestDppsTacticProposals(unittest.TestCase):
    def test_actions_come_from_the_raw_reply(self):
        formalizer = formalizer_with("```lean\n1. omega\n- simp [Nat.add_comm]\nnlinarith\nsorry\n```")
        search = DPPS.DistributedParallelProofSearch(formalizer, lean_executor=SimpleNamespace())
        package = DPPS.SubgoalPackage(
            subgoal_id=0,
            natural_language_statement="commutativity",
            formal_statement="theorem demo (a b : Nat) : a + b = b + a",
            hypotheses=[],
            dependencies=[],
            imports=["Mathlib"],
            lemmas=[],
            tactics=[],
            compute_budget=10.0,
            priority_score=1.0,
            gap_flag=False,
        )
        state = SimpleNamespace(goals=("a b : Nat\n⊢ a + b = b + a",))
        actions = asyncio.run(search._llm_actions(package, state, [], None))
        self.assertEqual(actions, ["omega", "simp [Nat.add_comm]", "nlinarith"])
        messages = formalizer.llm.calls[0]
        self.assertEqual(messages[0].content, DPPS.DPPS_SYSTEM_PROMPT)
        self.assertIn("Return at most four alternative single tactics", messages[1].content)


if __name__ == "__main__":
    unittest.main()
