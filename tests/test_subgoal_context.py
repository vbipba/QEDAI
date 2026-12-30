"""DPPS searches each subgoal in the context convergence will stitch it into."""

import unittest

from backend.src.steps import dpps as DPPS


ROOT = (
    "import Mathlib\n\n"
    "theorem aime_1983_p1 (x y z w : ℕ) (ht : 1 < x ∧ 1 < y ∧ 1 < z) (hw : 0 ≤ w)\n"
    "    (h0 : Real.log w / Real.log x = 24) (h1 : Real.log w / Real.log y = 40)\n"
    "    (h2 : Real.log w / Real.log (x * y * z) = 12) :\n"
    "    Real.log w / Real.log z = 60 := by\n"
)


class TestRootBinders(unittest.TestCase):
    def test_binders_are_taken_from_the_last_declaration(self):
        binders = DPPS.root_binders(ROOT)
        self.assertTrue(binders.startswith("(x y z w : ℕ) (ht : 1 < x ∧ 1 < y ∧ 1 < z)"))
        self.assertTrue(binders.endswith("(h2 : Real.log w / Real.log (x * y * z) = 12)"))
        self.assertEqual(DPPS._binder_names(binders), {"x", "y", "z", "w", "ht", "hw", "h0", "h1", "h2"})

    def test_instance_and_implicit_binders_and_no_binders(self):
        self.assertEqual(
            DPPS.root_binders("theorem t {V : Type*} [Fintype V] (G : SimpleGraph V) : G.chromaticNumber ≤ 3 := by"),
            "{V : Type*} [Fintype V] (G : SimpleGraph V)",
        )
        self.assertEqual(DPPS.root_binders("theorem t : (2 : ℕ) + 2 = 4 := by"), "")
        self.assertEqual(DPPS.root_binders("example : True := trivial"), "")

    def test_subgoal_proposition_strips_any_wrapper(self):
        self.assertEqual(DPPS.subgoal_proposition("Real.log w / Real.log x = 24"), "Real.log w / Real.log x = 24")
        self.assertEqual(DPPS.subgoal_proposition("theorem sg1 (x : ℕ) : 0 < x := by\n  omega"), "0 < x")
        self.assertEqual(DPPS.subgoal_proposition("```lean\nx y : ℕ\n⊢ x + y = y + x\n```"), "x + y = y + x")


class TestDeclarationContext(unittest.TestCase):
    def test_bare_names_and_sg_references_are_dropped(self):
        declaration = DPPS._normalize_declaration(
            "Real.log x = Real.log w / 24", 2, ["h₀", "SG1", "h0, h1"], context_binders="(x w : ℕ) (h0 : Real.log w / Real.log x = 24)"
        )
        self.assertEqual(
            declaration,
            "theorem qedai_dpps_subgoal_2 (x w : ℕ) (h0 : Real.log w / Real.log x = 24) : Real.log x = Real.log w / 24",
        )

    def test_dependencies_become_hypotheses_and_clashes_are_dropped(self):
        declaration = DPPS._normalize_declaration(
            "Real.log z = Real.log w / 60",
            3,
            ["x : ℕ", "hk : 0 < k", "k : ℕ"],
            context_binders="(x y z w : ℕ) (h0 : Real.log w / Real.log x = 24)",
            dependency_hypotheses=["qedai_sg_1 : Real.log x = Real.log w / 24", "qedai_sg_2 : Real.log y = Real.log w / 40"],
        )
        self.assertEqual(
            declaration,
            "theorem qedai_dpps_subgoal_3 (x y z w : ℕ) (h0 : Real.log w / Real.log x = 24) "
            "(qedai_sg_1 : Real.log x = Real.log w / 24) (qedai_sg_2 : Real.log y = Real.log w / 40) "
            "(hk : 0 < k) (k : ℕ) : Real.log z = Real.log w / 60",
        )

    def test_planner_declaration_is_rebound_to_the_root_context(self):
        declaration = DPPS._normalize_declaration(
            "theorem sg (x : ℕ) (hx : 0 < x) : x ≠ 0", 4, [], context_binders="(x y : ℕ) (h : 0 < x)"
        )
        self.assertEqual(declaration, "theorem qedai_dpps_subgoal_4 (x y : ℕ) (h : 0 < x) (hx : 0 < x) : x ≠ 0")
        # without a known context the planner's own declaration is kept as before
        self.assertEqual(
            DPPS._normalize_declaration("theorem sg (x : ℕ) (hx : 0 < x) : x ≠ 0 := by omega", 4, []),
            "theorem sg (x : ℕ) (hx : 0 < x) : x ≠ 0",
        )

    def test_legacy_behaviour_without_context_is_unchanged(self):
        self.assertEqual(
            DPPS._normalize_declaration("f n = n", 3, ["n : Nat", "h : ∀ x", "0 < f x", "(hn : 0 < n)", "none"]),
            "theorem qedai_dpps_subgoal_3 (n : Nat) (h : ∀ x, 0 < f x) (hn : 0 < n) : f n = n",
        )

    def test_build_code_uses_the_context(self):
        executor = DPPS.SubprocessLeanExecutor(lean_command=["never"])
        package = DPPS.SubgoalPackage.from_mapping(
            {
                "subgoal_id": 1,
                "natural_language_statement": "first ratio",
                "formal_statement": "Real.log x = Real.log w / 24",
                "hypotheses": ["h0"],
                "dependencies": [],
                "imports": ["Mathlib"],
                "lemmas": [],
                "tactics": [],
                "compute_budget": 10.0,
                "context_binders": DPPS.root_binders(ROOT),
                "dependency_hypotheses": [],
            },
            0,
        )
        code = executor._build_code(package, ["field_simp"])
        self.assertIn("theorem qedai_dpps_subgoal_1 (x y z w : ℕ) (ht : 1 < x ∧ 1 < y ∧ 1 < z)", code)
        self.assertIn(": Real.log x = Real.log w / 24 := by\n  field_simp", code)
        self.assertNotIn("(h0)", code)


class TestLean3Names(unittest.TestCase):
    def test_lean3_tactics_are_rejected(self):
        for action in ("ring_exp", "library_search", "tidy", "norm_num1"):
            self.assertTrue(DPPS._is_incomplete_tactic(action), action)
        self.assertFalse(DPPS._is_incomplete_tactic("ring_nf"))


if __name__ == "__main__":
    unittest.main()
