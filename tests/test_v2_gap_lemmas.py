"""Gap proofs enter the sketch as named lemmas (job 12964, P035): the verified lemma is
kept verbatim before the root theorem and the gap is closed by applying it, and a
``let``/``have`` inside a statement no longer passes for the proof's ``:=``."""

import asyncio
import unittest
from types import SimpleNamespace

from backend.src.steps.sketch_prove import (
    GapProof,
    SketchProver,
    explicit_arguments,
    fill_holes,
    gap_filling,
    insert_helpers,
    lemma_block,
    lemma_source,
    locate_holes,
    parse_extracted,
)
from backend.src.steps.whole_proof import CandidateRejected, assemble_candidate, split_root
from tests.test_sketch_prove import LEAN_OUTPUT, ROOT, SKETCH_BODY, Harness, reply

CONTEXT = "import Mathlib\n\nopen Finset"


class TestLetInStatements(unittest.TestCase):
    """How Lean 4.34 prints a `set` variable of the context: `: let T := v; goal`."""

    def test_the_proof_assignment_is_not_the_lets(self):
        output = (
            "theorem qedai_hole_3 (E : Finset ℕ) (p : ℕ) (hp : p ∈ E) :\n"
            "  let T := E.erase p\n  T ⊆ E → T.card + 1 = E.card := sorry\n"
            "T.lean:9:8: warning: declaration uses `sorry`\n"
        )
        statement = parse_extracted(output)[3]
        source = lemma_source(split_root(ROOT), statement)
        root = split_root(source)
        self.assertTrue(root.declaration.endswith("let T := E.erase p\n  T ⊆ E → T.card + 1 = E.card"))
        self.assertTrue(root.prompt_statement.endswith("T ⊆ E → T.card + 1 = E.card := by\n  sorry\n"))
        proof = assemble_candidate(root, f"{root.declaration} := by\n  intro T h2\n  simp [T, Finset.card_erase_add_one hp]\n")
        helpers, lemma, script = lemma_block(proof, CONTEXT, "qedai_hole_3")
        self.assertEqual(helpers, "")
        self.assertTrue(lemma.startswith("theorem qedai_hole_3 (E : Finset ℕ)"))
        self.assertTrue(lemma.endswith("simp [T, Finset.card_erase_add_one hp]"))
        self.assertEqual(script.strip(), "by\n  intro T h2\n  simp [T, Finset.card_erase_add_one hp]")
        # the statement guard now sees the whole statement: a goal rewritten after the let is refused
        with self.assertRaises(CandidateRejected):
            assemble_candidate(root, "theorem qedai_hole_3 (E : Finset ℕ) (p : ℕ) (hp : p ∈ E) :\n  let T := E.erase p\n  True := by\n  intro T\n  trivial\n")

    def test_have_and_binder_defaults_and_words_containing_let(self):
        root = split_root("import Mathlib\n\ntheorem t (complete : ℕ) (k : ℕ := 2) :\n  have h : complete = complete := rfl\n  k = k := by\n  rfl\n")
        self.assertTrue(root.declaration.endswith("have h : complete = complete := rfl\n  k = k"))
        root = split_root("import Mathlib\n\ntheorem t (n : ℕ := 2) : n = n := by\n  rfl\n")
        self.assertEqual(root.declaration, "theorem t (n : ℕ := 2) : n = n")


class TestArguments(unittest.TestCase):
    def test_explicit_binders_are_the_arguments(self):
        self.assertEqual(
            explicit_arguments("theorem qedai_hole_1 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4"), (["n", "hn"], False)
        )
        self.assertEqual(
            explicit_arguments("theorem qedai_hole_2 {α : Type*} [Fintype α] [DecidableEq α] (s t : Finset α) (h : s ⊆ t) :\n  s.card ≤ t.card"),
            (["s", "t", "h"], False),
        )
        self.assertEqual(explicit_arguments("theorem qedai_hole_4 (x : ℕ := 2) (h₁ : x = x) : True"), (["x", "h₁"], False))
        self.assertEqual(
            explicit_arguments("theorem qedai_hole_3 (E : Finset ℕ) (p : ℕ) (hp : p ∈ E) :\n  let T := E.erase p\n  T ⊆ E → T.card + 1 = E.card"),
            (["E", "p", "hp"], True),
        )
        self.assertEqual(
            explicit_arguments("theorem qedai_hole_22.{u_1} : ∀ {V : Type u_1} (t : ℕ),\n  1 ≤ t →\n  let Φ := t;\n  Φ ≤ t"),
            ([], True),
        )
        self.assertEqual(explicit_arguments("theorem qedai_hole_5 (f : ℕ → ℕ) (hf : ∀ x, f x = x) : f 1 = 1"), (["f", "hf"], False))
        self.assertIsNone(explicit_arguments("theorem qedai_hole_6 (⟨a, b⟩ : ℕ × ℕ) : True"))
        self.assertIsNone(explicit_arguments("not a theorem"))

    def test_the_filling_applies_the_lemma(self):
        self.assertEqual(
            gap_filling("qedai_hole_1", "theorem qedai_hole_1 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4"),
            " by\n  exact qedai_hole_1 n hn",
        )
        self.assertEqual(
            gap_filling("qedai_hole_3", "theorem qedai_hole_3 (E : Finset ℕ) (p : ℕ) :\n  let T := E.erase p\n  T ⊆ E → p ∉ T"),
            " by\n  apply (qedai_hole_3 E p) <;> assumption",
        )
        self.assertIsNone(gap_filling("x", "theorem x (⟨a, b⟩ : ℕ × ℕ) : True"))

    def test_lemma_block_keeps_helpers_and_what_is_attached(self):
        proof = (
            CONTEXT + "\n\ntheorem aux (a : ℕ) (h : 2 ≤ a) : 0 < a := by\n  omega\n\n"
            "open Classical in\ntheorem qedai_hole_2 (n : ℕ) (hn : 2 ≤ n) (h₁ : n * n ≥ 4) : 0 < n :=\n  aux n hn\n\n#eval 1\n"
        )
        helpers, lemma, script = lemma_block(proof, CONTEXT, "qedai_hole_2")
        self.assertEqual(helpers, "theorem aux (a : ℕ) (h : 2 ≤ a) : 0 < a := by\n  omega")
        self.assertEqual(lemma, "open Classical in\ntheorem qedai_hole_2 (n : ℕ) (hn : 2 ≤ n) (h₁ : n * n ≥ 4) : 0 < n :=\n  aux n hn")
        self.assertEqual(script, "\n  aux n hn")


class TestAssembly(unittest.TestCase):
    def test_the_lemma_is_a_helper_and_the_gap_applies_it(self):
        root = split_root(ROOT)
        source = assemble_candidate(root, SKETCH_BODY, allow_sorry=True)
        holes = locate_holes(source)
        statements = parse_extracted(LEAN_OUTPUT)
        for hole in holes:
            hole.statement = statements[hole.index]
        aux = "theorem aux (a : ℕ) (h : 2 ≤ a) : 0 < a := by\n  omega"
        lemmas = {
            1: "theorem qedai_hole_1 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 := by\n  nlinarith",
            2: "theorem qedai_hole_2 (n : ℕ) (hn : 2 ≤ n)\n  (h₁ : n * n ≥ 4) : 0 < n :=\n  aux n hn",
        }
        for hole in holes:
            helpers = aux if hole.index == 2 else ""
            hole.helpers = f"{helpers}\n\n{lemmas[hole.index]}".strip()
            hole.body = gap_filling(f"qedai_hole_{hole.index}", hole.statement)
        filled = insert_helpers(fill_holes(source, holes), root.name, [hole.helpers for hole in holes])
        self.assertIn("  have h₁ : n * n ≥ 4 := by\n    (\n        exact qedai_hole_1 n hn\n      )\n", filled)
        self.assertIn("  have h₂ : 0 < n := (by\n      exact qedai_hole_2 n hn h₁\n    )\n", filled)
        for text in (lemmas[1], lemmas[2], aux):
            self.assertEqual(filled.count(text), 1)
            self.assertLess(filled.index(text), filled.index("/-- Demo target. -/"))
        self.assertNotIn("sorry", filled)

    def test_helpers_shared_by_two_gaps_are_written_once(self):
        aux = "/-- doc -/\ntheorem aux (a : ℕ) (h : 2 ≤ a) : 0 < a := by\n  omega"
        source = "import Mathlib\n\n/-- Demo target. -/\ntheorem demo : True := by\n  trivial\n"
        filled = insert_helpers(source, "demo", [aux + "\n\ntheorem qedai_hole_1 : True := trivial", aux + "\n\ntheorem qedai_hole_2 : True := trivial"])
        self.assertEqual(filled.count("theorem aux"), 1)
        self.assertEqual(filled.count("/-- doc -/"), 1)
        self.assertIn("theorem qedai_hole_1 : True := trivial\n\ntheorem qedai_hole_2 : True := trivial", filled)
        self.assertLess(filled.index("theorem aux"), filled.index("qedai_hole_1"))

    def test_end_to_end_the_assembled_proof_applies_named_lemmas(self):
        harness = Harness([reply(SKETCH_BODY)], [(0, LEAN_OUTPUT, False)])
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        proof = result.proof_source
        self.assertIn("theorem qedai_hole_1 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 := by\n  omega", proof)
        self.assertIn("exact qedai_hole_1 n hn\n", proof)
        self.assertIn("exact qedai_hole_2 n hn h₁\n", proof)
        self.assertLess(proof.index("theorem qedai_hole_1"), proof.index("/-- Demo target. -/"))
        hole_proofs = [entry["proofs"] for entry in result.subgoals]
        self.assertEqual(hole_proofs, [1, 1])

    def test_a_gap_proof_keeps_its_own_script_for_the_objectives(self):
        proof = GapProof(helpers="theorem qedai_hole_1 (n : ℕ) : n = n := by\n  rfl", body=" by\n  exact qedai_hole_1 n",
                         script=" by\n  rfl", lemma_name="qedai_hole_1")
        self.assertEqual(proof.tactics, ["rfl"])
        self.assertEqual(GapProof("", " by\n  omega").tactics, ["omega"])


if __name__ == "__main__":
    unittest.main()
