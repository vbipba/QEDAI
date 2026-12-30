"""The planner keeps decompositions small enough for convergence to close them."""

import asyncio
import unittest
from types import SimpleNamespace

from backend.src.planner.proof_planner import ProofPlanner


def schema_reply(count):
    blocks = []
    for index in range(1, count + 1):
        depends = "none" if index == 1 else f"SG{index - 1}"
        blocks.append(
            f"SG{index}:\nNL: step {index}\nLEAN: n + {index} = {index} + n\n"
            f"HYPOTHESES: none\nDEPENDS: {depends}\nDIFFICULTY: 2\n"
        )
    return "\n".join(blocks)


class ScriptedFormalizer:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    async def complete(self, prompt, system_prompt=None, model_name=None):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def planner_with(replies, cap):
    planner = ProofPlanner.__new__(ProofPlanner)
    planner.config = SimpleNamespace(model_name="test-model", max_subgoals=cap)
    planner.logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    planner.llm_formalizer = ScriptedFormalizer(replies)
    planner.proof_config = SimpleNamespace()
    return planner


FORMALIZATION = SimpleNamespace(
    lean_skeleton="theorem t (n : ℕ) : n + 0 = n := by\n  sorry",
    formal_statement="theorem t (n : ℕ) : n + 0 = n := by\n  sorry",
)


class TestSubgoalCap(unittest.TestCase):
    def test_prompt_states_the_cap_and_the_syntax_rules(self):
        planner = planner_with([], cap=4)
        prompt = planner._create_planning_prompt(FORMALIZATION)
        self.assertIn("Use at most 4 subgoals", prompt)
        self.assertIn("∑ i ∈ Finset.range n, f i", prompt)
        self.assertIn("declared with its type in HYPOTHESES", prompt)

    def test_oversized_plan_is_merged_once(self):
        planner = planner_with([schema_reply(13), schema_reply(4)], cap=6)
        result = asyncio.run(planner._neuro_symbolic_planning(FORMALIZATION))
        self.assertEqual(len(result.subgoals), 4)
        self.assertEqual(len(planner.llm_formalizer.prompts), 2)
        self.assertIn("13 subgoals, which is too many", planner.llm_formalizer.prompts[1])
        self.assertIn("at most 6", planner.llm_formalizer.prompts[1])

    def test_original_plan_is_kept_when_the_merge_does_not_comply(self):
        planner = planner_with([schema_reply(9), schema_reply(8)], cap=6)
        result = asyncio.run(planner._neuro_symbolic_planning(FORMALIZATION))
        self.assertEqual(len(result.subgoals), 9)

    def test_plans_within_the_cap_cost_one_call(self):
        planner = planner_with([schema_reply(3)], cap=6)
        result = asyncio.run(planner._neuro_symbolic_planning(FORMALIZATION))
        self.assertEqual(len(result.subgoals), 3)
        self.assertEqual(len(planner.llm_formalizer.prompts), 1)


class TestSubgoalRepair(unittest.TestCase):
    def subgoals(self):
        return {
            0: {"formal_statement": "n + 0 = n", "hypotheses": [], "natural_language": "base"},
            1: {"formal_statement": "s_5 = p * s_4 + q", "hypotheses": [], "natural_language": "recurrence"},
            2: {"formal_statement": "∑ k in Finset.range 3, k = 3", "hypotheses": ["k : ℕ"], "natural_language": "sum"},
        }

    def test_rejected_subgoals_are_restated_by_their_sg_number(self):
        reply = (
            "SG2:\nNL: recurrence\nLEAN: s5 = p * s4 + q * s3\n"
            "HYPOTHESES: (p q s3 s4 s5 : ℝ)\nDEPENDS: none\nDIFFICULTY: 2\n\n"
            "SG3:\nNL: sum\nLEAN: ∑ k ∈ Finset.range 3, k = 3\nHYPOTHESES: none\nDEPENDS: none\nDIFFICULTY: 1\n"
        )
        planner = planner_with([reply], cap=6)
        failures = {
            1: ("typeclass instance problem is stuck", "theorem qedai_dpps_subgoal_1 (a b : ℝ) : s_5 = p * s_4 + q"),
            2: ("unexpected token 'in'; expected ','", "theorem qedai_dpps_subgoal_2 ..."),
        }
        repaired = asyncio.run(planner.repair_subgoals(FORMALIZATION, failures, self.subgoals()))
        self.assertEqual(sorted(repaired), [1, 2])
        self.assertEqual(repaired[1]["formal_statement"], "s5 = p * s4 + q * s3")
        self.assertEqual(repaired[1]["hypotheses"], ["(p q s3 s4 s5 : ℝ)"])
        self.assertEqual(repaired[2]["hypotheses"], [])
        prompt = planner.llm_formalizer.prompts[0]
        self.assertIn("SG2:", prompt)
        self.assertIn("typeclass instance problem is stuck", prompt)
        self.assertIn("theorem qedai_dpps_subgoal_1", prompt)
        self.assertNotIn("SG1:", prompt)  # only the rejected subgoals are sent

    def test_unchanged_unknown_and_failed_answers_are_dropped(self):
        unchanged = "SG2:\nNL: recurrence\nLEAN: s_5 = p * s_4 + q\nHYPOTHESES: none\nDEPENDS: none\nDIFFICULTY: 2\n"
        planner = planner_with([unchanged + "SG9:\nNL: x\nLEAN: True\nHYPOTHESES: none\nDEPENDS: none\nDIFFICULTY: 1\n"], cap=6)
        failures = {1: ("stuck", "theorem ...")}
        self.assertEqual(asyncio.run(planner.repair_subgoals(FORMALIZATION, failures, self.subgoals())), {})
        self.assertEqual(asyncio.run(planner.repair_subgoals(FORMALIZATION, {}, self.subgoals())), {})

        class Failing(ScriptedFormalizer):
            async def complete(self, prompt, system_prompt=None, model_name=None):
                raise RuntimeError("down")

        planner = planner_with([], cap=6)
        planner.llm_formalizer = Failing([])
        self.assertEqual(asyncio.run(planner.repair_subgoals(FORMALIZATION, failures, self.subgoals())), {})


if __name__ == "__main__":
    unittest.main()
