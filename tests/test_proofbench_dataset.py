"""ProofBench loading cuts files at the target's proof entry and guards statement and preamble."""

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.proofbench import lean_env
from benchmarks.proofbench.dataset import (
    DatasetValidationError,
    declaration_matches_reference,
    difficulty_group,
    load_problems,
    prefix_commands,
    prefix_matches_reference,
    select_problems,
    with_extra_imports,
)

MAIN = """import Mathlib.Tactic
import ProofBench.Mathlib_Problems.Combinatorics.Thing

open Finset

namespace Demo

/-- A signing. -/
def IsSigning {V : Type*} (χ : V → ℤ) : Prop :=
  ∀ v, χ v = -1 ∨ χ v = 1

end Demo

variable {V : Type*} [Fintype V]

open Classical in
/-- The target. -/
theorem P900 (A : Finset V) (t : ℕ) (ht : 1 ≤ t) :
    ∃ χ : V → ℤ, Demo.IsSigning χ ∧ |∑ v ∈ A, χ v| ≤ 2 * (t : ℤ) - 1 := by
  constructor
  · sorry
  · sorry

/-- A consequence stated after the target; never part of the target source. -/
theorem P900_after (n : ℕ) : n = n := by
  sorry
"""

PREAMBLE_SORRY = """import Mathlib.Tactic

theorem P901_aux : True := sorry

theorem P901 : True := sorry
"""

DATABASE = [
    {"id": "900", "name": "Demo signing", "difficulty": "Calibration (short)",
     "informal_statement_summary": "Find a signing of small discrepancy.", "msc": ["05D40"]},
    {"id": "901", "name": "Aux", "difficulty": "Open", "permitted_axioms": ["propext", "Quot.sound"]},
    {"id": "902", "name": "No file", "difficulty": "Research"},
]


def make_checkout(root: Path) -> None:
    (root / "lean-toolchain").write_text("leanprover/lean4:v4.34.1\n", encoding="utf-8")
    problems = root / "ProofBench" / "PROBLEMS"
    (problems / "P900").mkdir(parents=True)
    (problems / "P900" / "P900.lean").write_text(MAIN, encoding="utf-8")
    (problems / "P900" / "P900_UB.lean").write_text("import ProofBench.PROBLEMS.P900.P900\n", encoding="utf-8")
    (problems / "P900" / "P900_LB.lean").write_text("import ProofBench.PROBLEMS.P900.P900\n", encoding="utf-8")
    (problems / "P901").mkdir()
    (problems / "P901" / "P901.lean").write_text(PREAMBLE_SORRY, encoding="utf-8")
    (problems / "P902").mkdir()
    (root / "ProofBench" / "DATABASE").mkdir()
    (root / "ProofBench" / "DATABASE" / "Database.json").write_text(
        json.dumps(DATABASE, ensure_ascii=False), encoding="utf-8"
    )


class TestLoader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_checkout(self.root)
        self.problems, self.skipped = load_problems(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_target_is_cut_at_the_proof_entry_and_keeps_the_preamble(self):
        self.assertEqual([p.problem_id for p in self.problems], ["P900"])
        problem = self.problems[0]
        self.assertTrue(problem.formal_source.endswith(":= by\n"))
        self.assertNotIn("sorry", problem.formal_source)
        self.assertNotIn("P900_after", problem.formal_source)
        self.assertIn("def IsSigning", problem.formal_source)
        self.assertIn("open Classical in", problem.formal_source)
        self.assertEqual(problem.trailing_declarations, 1)
        self.assertEqual(problem.theorem_name, "P900")
        self.assertEqual(problem.variants, ("LB", "UB"))
        self.assertEqual(problem.imports, ("Mathlib.Tactic", "ProofBench.Mathlib_Problems.Combinatorics.Thing"))
        self.assertEqual(problem.module, "ProofBench.PROBLEMS.P900.P900")
        self.assertEqual(problem.difficulty_group, "calibration")
        self.assertEqual(problem.natural_language, "Find a signing of small discrepancy.")
        self.assertEqual(problem.permitted_axioms, ("propext", "Classical.choice", "Quot.sound"))
        self.assertEqual(problem.key, "main/P900")

    def test_files_with_sorry_in_the_preamble_are_skipped_with_a_reason(self):
        reasons = {item["problem_id"]: item["reason"] for item in self.skipped}
        self.assertIn("P901", reasons)
        self.assertIn("sorry", reasons["P901"])
        self.assertIn("P902", reasons)  # folder without a main file

    def test_statement_guard(self):
        problem = self.problems[0]
        good = problem.formal_source + "  sorry\n"
        self.assertTrue(declaration_matches_reference(good, problem))
        weaker = good.replace("(ht : 1 ≤ t)", "(ht : 2 ≤ t)")
        self.assertFalse(declaration_matches_reference(weaker, problem))
        self.assertFalse(declaration_matches_reference("theorem other : True := by trivial", problem))

    def test_preamble_guard_allows_helper_lemmas_but_not_changed_definitions(self):
        problem = self.problems[0]
        source = problem.formal_source + "  sorry\n"
        self.assertTrue(prefix_matches_reference(source, problem))
        with_helper = source.replace(
            "open Classical in", "theorem helper (n : ℕ) : n + 0 = n := by simp\n\nopen Classical in"
        )
        self.assertTrue(prefix_matches_reference(with_helper, problem))
        reformatted = source.replace("∀ v, χ v = -1 ∨ χ v = 1", "∀ v,\n    χ v = -1 ∨ χ v = 1")
        self.assertTrue(prefix_matches_reference(reformatted, problem))
        cheat = source.replace("∀ v, χ v = -1 ∨ χ v = 1", "True")
        self.assertFalse(prefix_matches_reference(cheat, problem))
        new_axiom = source.replace("open Classical in", "axiom magic : False\n\nopen Classical in")
        self.assertFalse(prefix_matches_reference(new_axiom, problem))
        dropped_variable = source.replace("variable {V : Type*} [Fintype V]\n", "")
        self.assertFalse(prefix_matches_reference(dropped_variable, problem))

    def test_extra_imports_join_the_trusted_header(self):
        problem = self.problems[0]
        widened = with_extra_imports(problem, ["Mathlib"])
        header = widened.formal_source.split("\n\n", 1)[0].splitlines()
        self.assertEqual(header, [
            "import Mathlib.Tactic",
            "import ProofBench.Mathlib_Problems.Combinatorics.Thing",
            "import Mathlib",
        ])
        self.assertEqual(widened.imports[-1], "Mathlib")
        self.assertEqual(widened.reference_declaration, problem.reference_declaration)
        source = widened.formal_source + "  sorry\n"
        self.assertTrue(prefix_matches_reference(source, widened))
        self.assertTrue(declaration_matches_reference(source, widened))
        # the old reference does not accept the widened header, nor the new one the old
        self.assertFalse(prefix_matches_reference(source, problem))
        self.assertFalse(prefix_matches_reference(problem.formal_source + "  sorry\n", widened))
        self.assertIs(with_extra_imports(problem, ["Mathlib.Tactic"]), problem)  # already imported
        self.assertIs(with_extra_imports(problem, []), problem)
        for hidden in ("ProofBench.Mathlib", "ProofBench.Mathlib.Combinatorics.Helper", "Mathlib; axiom x : False"):
            with self.assertRaises(DatasetValidationError):
                with_extra_imports(problem, [hidden])
        self.assertIn(
            "import ProofBench.Mathlib_Problems.Other",
            with_extra_imports(problem, ["ProofBench.Mathlib_Problems.Other"]).formal_source,
        )

    def test_resume_treats_a_missing_extra_imports_entry_as_none(self):
        from benchmarks.proofbench.runner import ResultStore

        base = {"proofbench_root": "r", "attempts": 1, "budget_profile": "economy",
                "problem_keys": ["main/P900"], "model_name": "m"}
        with tempfile.TemporaryDirectory() as tmp:
            store = ResultStore(Path(tmp), resume=False)
            store.write_manifest(base, resume=False)  # written before the key existed
            ResultStore(Path(tmp), resume=True).write_manifest({**base, "extra_imports": []}, resume=True)
            with self.assertRaises(ValueError):
                ResultStore(Path(tmp), resume=True).write_manifest({**base, "extra_imports": ["Mathlib"]}, resume=True)

    def test_prefix_commands_ignore_comments_and_docstrings(self):
        left = prefix_commands("/-- doc -/\ndef a : ℕ := 1 -- note\n\ntheorem t : True := trivial\n")
        right = prefix_commands("def a : ℕ :=\n  1\n")
        self.assertEqual(left, right)
        self.assertEqual(left, ("def a : ℕ := 1",))

    def test_selection(self):
        self.assertEqual(len(select_problems(self.problems, ids=["900"])), 1)
        self.assertEqual(len(select_problems(self.problems, ids=["P900"], difficulties=["calibration"])), 1)
        self.assertEqual(select_problems(self.problems, difficulties=["open"]), [])
        with self.assertRaises(ValueError):
            select_problems(self.problems, ids=["P999"])

    def test_difficulty_groups(self):
        self.assertEqual(difficulty_group("Calibration (upper-end)"), "calibration")
        self.assertEqual(difficulty_group("Research (existence form of X)"), "research")
        self.assertEqual(difficulty_group("Open"), "open")
        self.assertEqual(difficulty_group("Undergraduate"), "undergraduate")
        self.assertEqual(difficulty_group(""), "other")


class TestLeanEnv(unittest.TestCase):
    def test_toolchain_reading_and_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lean-toolchain").write_text("leanprover/lean4:v4.34.1\n", encoding="utf-8")
            repl = root / "repl" / ".lake" / "build" / "bin"
            repl.mkdir(parents=True)
            (repl / "repl").write_text("", encoding="utf-8")
            (root / "repl" / "lean-toolchain").write_text("leanprover/lean4:v4.30.0-rc2\n", encoding="utf-8")
            report = lean_env.check_toolchain(root, str(repl / "repl"), run_lake=False)
            self.assertEqual(report.project_toolchain, "v4.34.1")
            self.assertEqual(report.repl_toolchain, "v4.30.0-rc2")
            self.assertFalse(report.ok)
            self.assertIn("built for v4.30.0-rc2", report.problems[0])
            (root / "repl" / "lean-toolchain").write_text("leanprover/lean4:v4.34.1\n", encoding="utf-8")
            self.assertTrue(lean_env.check_toolchain(root, str(repl / "repl"), run_lake=False).ok)
            missing = lean_env.check_toolchain(root, str(root / "nowhere"), run_lake=False)
            self.assertIn("does not exist", missing.problems[0])

    def test_axiom_output_parsing(self):
        output = "'P013' depends on axioms: [propext, Classical.choice, Quot.sound]\n"
        self.assertEqual(lean_env.parse_axioms(output, "P013"), ("propext", "Classical.choice", "Quot.sound"))
        self.assertEqual(lean_env.parse_axioms("'P013' does not depend on any axioms", "P013"), ())
        self.assertIsNone(lean_env.parse_axioms("'other' depends on axioms: [sorryAx]", "P013"))
        cheat = "'P013' depends on axioms: [propext, sorryAx]"
        self.assertEqual(lean_env.parse_axioms(cheat, "P013"), ("propext", "sorryAx"))

    def test_built_module_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / ".lake" / "build" / "lib" / "lean" / "ProofBench" / "PROBLEMS" / "P013"
            target.mkdir(parents=True)
            (target / "P013.olean").write_text("", encoding="utf-8")
            self.assertTrue(lean_env.built_module_exists(root, "ProofBench.PROBLEMS.P013.P013"))
            self.assertFalse(lean_env.built_module_exists(root, "ProofBench.PROBLEMS.P014.P014"))


if __name__ == "__main__":
    unittest.main()
