"""Lean Eval, ArXivLean and Formal Conjectures load as guarded single-target sources."""

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.proofbench.adapters import load_benchmark
from benchmarks.proofbench.dataset import declaration_matches_reference, prefix_matches_reference, select_problems
from benchmarks.proofbench.lean_source import (
    command_starts,
    index_declarations,
    module_name,
    remove_sorry_theorems,
    sanitize_module_syntax,
)
from backend.src.steps.lean_text import split_attached_tail

FC_FILE = '''/-
Copyright 2025 The Formal Conjectures Authors.
-/
module

public import FormalConjecturesUtil
meta import Mathlib.Tactic

/-!
# Erdős Problem 900
-/

@[expose] public section

namespace Erdos900

/-- A set is good if it is infinite. -/
abbrev IsGood (A : Set ℕ) : Prop := A.Infinite

theorem isGood_example : IsGood {n | 2 ≤ n} := by
  sorry

theorem computed_fact : (2 : ℕ) + 2 = 4 := by
  native_decide

theorem proved_fact : (1 : ℕ) + 1 = 2 := by
  norm_num

set_option linter.style.formal_proof_palomar false in
/--
Is there a good set? The DeepMind prover agent found a disproof.
-/
@[category research solved, question, AMS 11,
formal_proof using formal_conjectures at "https://example.org/x[1]"]
theorem erdos_900.parts.i : ∃ A, IsGood A := by
  sorry

theorem erdos_900.parts.ii :
∀ n : ℕ, n = n := by
  sorry

/-- The target: an infinite good set exists. -/
@[category research open, AMS 11]
theorem erdos_900 : ∃ A : Set ℕ, IsGood A ∧ 0 ∈ A := by
  sorry

def erdos_901.answer : ℕ := sorry

/-- An answer problem: needs a value. -/
@[category research open, AMS 11]
theorem erdos_901 : erdos_901.answer = 3 := by
  sorry

end Erdos900
'''

FC_SUBSET = '''module

public import FormalConjecturesUtil.DeclName

@[expose] public section

namespace Subsets.FC100SolvedSet1

open Lean in
def problems : List Name := [
  decl_name% Erdos900.erdos_900,
  decl_name% Erdos900.erdos_901,
  decl_name% Erdos900.missing,
]
'''


class TestLeanSource(unittest.TestCase):
    def test_module_header_and_imports(self):
        text = sanitize_module_syntax(FC_FILE)
        self.assertTrue(text.lstrip().startswith("import FormalConjecturesUtil\nimport Mathlib.Tactic"))
        self.assertNotIn("\nmodule\n", text)
        self.assertNotIn("Copyright", text)
        self.assertIn("@[expose] public section", text)

    def test_declaration_index_is_namespace_aware(self):
        sites = {site.full_name: site for site in index_declarations(sanitize_module_syntax(FC_FILE))}
        self.assertIn("Erdos900.erdos_900", sites)
        self.assertIn("Erdos900.erdos_900.parts.i", sites)
        self.assertEqual(sites["Erdos900.IsGood"].keyword, "abbrev")
        self.assertEqual(sites["Erdos900.erdos_900"].local_name, "erdos_900")

    def test_multiline_attribute_and_column0_statement_continuations(self):
        lines = sanitize_module_syntax(FC_FILE).split("\n")
        starts = {lines[index].split()[0] for index in command_starts(lines)}
        self.assertNotIn("formal_proof", starts)  # second line of the attribute
        self.assertNotIn("∀", starts)  # statement continued at column 0

    def test_other_targets_and_native_decide_lemmas_leave_the_preamble(self):
        text = sanitize_module_syntax(FC_FILE)
        site = next(s for s in index_declarations(text) if s.full_name == "Erdos900.erdos_900")
        kept, removed = remove_sorry_theorems(text[: site.offset])
        self.assertEqual(sorted(removed), sorted(["isGood_example", "computed_fact", "erdos_900.parts.i", "erdos_900.parts.ii"]))
        self.assertIn("theorem proved_fact", kept)
        self.assertIn("abbrev IsGood", kept)
        self.assertNotIn("DeepMind prover", kept)  # removed with its docstring
        self.assertNotIn("formal_proof using", kept)  # and its attribute
        self.assertTrue(kept.rstrip().endswith("@[category research open, AMS 11]"))

    def test_attached_tail_spans_multiline_attributes(self):
        prefix = 'def a := 1\n\n/-- doc -/\n@[category research solved,\nformal_proof using x at "https://a.org/[1]"]\n'
        head, tail = split_attached_tail(prefix)
        self.assertEqual(head.rstrip(), "def a := 1")
        self.assertTrue(tail.strip().startswith("/-- doc -/"))

    def test_module_names(self):
        self.assertEqual(module_name("FormalConjectures/ErdosProblems/12.lean"), "FormalConjectures.ErdosProblems.«12»")
        self.assertEqual(module_name("LeanEval/Algebra/AbelRuffini.lean"), "LeanEval.Algebra.AbelRuffini")


class TestFormalConjectures(unittest.TestCase):
    def test_subset_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "FormalConjectures" / "ErdosProblems").mkdir(parents=True)
            (root / "FormalConjectures" / "Subsets").mkdir()
            (root / "FormalConjectures" / "ErdosProblems" / "900.lean").write_text(FC_FILE, encoding="utf-8")
            (root / "FormalConjectures" / "Subsets" / "FC100SolvedSet1.lean").write_text(FC_SUBSET, encoding="utf-8")
            targets, skipped = load_benchmark("formal-conjectures", root, "FC100SolvedSet1")
        self.assertEqual([t.problem_id for t in targets], ["Erdos900.erdos_900"])
        target = targets[0]
        self.assertEqual(target.difficulty_group, "research_open")
        self.assertEqual(target.natural_language, "The target: an infinite good set exists.")
        self.assertEqual(target.module, "FormalConjectures.ErdosProblems.«900»")
        self.assertEqual(target.key, "formal-conjectures/Erdos900.erdos_900")
        self.assertNotIn("sorry", target.formal_source)
        self.assertNotIn("native_decide", target.formal_source)
        self.assertTrue(target.formal_source.endswith(":= by\n"))
        source = target.formal_source + "  sorry\n"
        self.assertTrue(declaration_matches_reference(source, target))
        self.assertTrue(prefix_matches_reference(source, target))
        self.assertFalse(prefix_matches_reference(source.replace("A.Infinite", "True"), target))
        reasons = {item["problem_id"]: item["reason"] for item in skipped}
        self.assertIn("answer value", reasons["Erdos900.erdos_901"])
        self.assertIn("not found", reasons["Erdos900.missing"])


class TestLeanEval(unittest.TestCase):
    def test_v1_single_theorem_holes(self):
        module = (
            "import Mathlib\nimport EvalTools.Markers\n\nnamespace LeanEval\nnamespace Demo\n\n"
            "/-- Other problem. -/\n@[eval_problem]\ntheorem other_problem : (1 : ℕ) = 1 := by\n  sorry\n\n"
            "/-- Two plus two. -/\n@[eval_problem]\ntheorem two_plus_two : (2 : ℕ) + 2 = 4 := by\n  sorry\n\n"
            "@[eval_problem]\ndef witness : ℕ := sorry\n\nend Demo\nend LeanEval\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "LeanEval" / "Demo").mkdir(parents=True)
            (root / "LeanEval" / "Demo" / "Basic.lean").write_text(module, encoding="utf-8")
            problems = root / "manifests" / "problems"
            problems.mkdir(parents=True)
            (root / "manifests" / "sets").mkdir()
            for pid, holes in (("two_plus_two", ["two_plus_two"]), ("witness", ["witness"]), ("pair", ["a", "b"])):
                (problems / f"{pid}.toml").write_text(
                    f'id = "{pid}"\ntitle = "Title {pid}"\nstatus = "active"\nmodule = "LeanEval.Demo.Basic"\n'
                    f'holes = {json.dumps(holes)}\ntags = []\ninformal_solution = "SECRET SKETCH"\n',
                    encoding="utf-8",
                )
            (root / "manifests" / "sets" / "v1.toml").write_text(
                'id = "v1"\nmembers = [{ problem_id = "two_plus_two" }, { problem_id = "witness" }, { problem_id = "pair" }]\n',
                encoding="utf-8",
            )
            (root / "generated" / "two_plus_two").mkdir(parents=True)
            (root / "generated" / "two_plus_two" / "config.json").write_text(
                json.dumps({"permitted_axioms": ["propext", "Quot.sound"]}), encoding="utf-8"
            )
            targets, skipped = load_benchmark("lean-eval", root, "v1")
        self.assertEqual([t.problem_id for t in targets], ["two_plus_two"])
        target = targets[0]
        self.assertEqual(target.permitted_axioms, ("propext", "Quot.sound"))
        self.assertNotIn("other_problem", target.formal_source)
        self.assertNotIn("SECRET", target.natural_language)
        self.assertIn("Two plus two.", target.natural_language)
        reasons = {item["problem_id"]: item["reason"] for item in skipped}
        self.assertIn("is a def", reasons["witness"])
        self.assertIn("2 holes", reasons["pair"])


class TestArXivLean(unittest.TestCase):
    def test_theorem_and_prove_or_disprove_releases(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            pq.write_table(pa.Table.from_pylist([{
                "problem_idx": 1, "problem": "Show 1 = 1.", "answer": "", "source": "2603.00001", "title": "T",
                "formal_statement": "theorem one_eq_one : (1 : ℕ) = 1 := by\n  sorry", "arxiv_id": "2603.00001v1",
            }]), data / "arxivlean-0326.parquet")
            pq.write_table(pa.Table.from_pylist([{
                "problem_idx": 7, "problem": "Every n is n.", "answer": "", "source": "2609.00007", "title": "U",
                "formal_statement": "import Mathlib\n\ndef helper (n : ℕ) : Prop := n = n\n\ndef arxivleanConjecture : Prop := ∀ n, helper n",
                "arxiv_id": "2609.00007v1",
            }]), data / "arxivlean-0926.parquet")
            targets, skipped = load_benchmark("arxivlean", data, "0326,0926", data_dir=data)
        ids = [t.problem_id for t in targets]
        self.assertEqual(ids, ["AL0326-01", "AL0926-07-prove", "AL0926-07-disprove"])
        first, prove, disprove = targets
        self.assertTrue(first.formal_source.startswith("import Mathlib\n\ntheorem one_eq_one"))
        self.assertEqual(prove.group_key, "AL0926-07")
        self.assertEqual(disprove.group_key, "AL0926-07")
        self.assertIn("theorem arxivlean_conjecture_fails : ¬ arxivleanConjecture := by", disprove.formal_source)
        self.assertTrue(disprove.natural_language.startswith("Disprove"))
        for target in targets:
            source = target.formal_source + "  sorry\n"
            self.assertTrue(declaration_matches_reference(source, target))
            self.assertTrue(prefix_matches_reference(source, target))
        redefined = prove.formal_source.replace("helper n", "True") + "  trivial\n"
        self.assertFalse(prefix_matches_reference(redefined, prove))
        self.assertEqual(len(select_problems(targets, ids=["AL0926-07-prove"])), 1)
        self.assertEqual(len(select_problems(targets, difficulties=["arxivlean_0326"])), 1)


class TestSummaryCountsAlternativesOnce(unittest.TestCase):
    def test_prove_or_disprove_counts_once(self):
        from benchmarks.proofbench.metrics import build_summary

        catalogue = [
            {"key": "arxivlean/A-prove", "category": "arxivlean_0926", "group_key": "A"},
            {"key": "arxivlean/A-disprove", "category": "arxivlean_0926", "group_key": "A"},
            {"key": "arxivlean/B", "category": "arxivlean_0326", "group_key": ""},
        ]
        records = [
            {"problem_key": "arxivlean/A-prove", "attempt": 1, "benchmark_success": False},
            {"problem_key": "arxivlean/A-disprove", "attempt": 1, "benchmark_success": True},
            {"problem_key": "arxivlean/B", "attempt": 1, "benchmark_success": False},
        ]
        overall = build_summary(records, catalogue)["overall"]
        self.assertEqual(overall["solved_problems"], 1)
        self.assertEqual(overall["problems"], 3)
        self.assertEqual(overall["problems_counting_alternatives_once"], 2)
        self.assertEqual(overall["solved_problems_counting_alternatives_once"], 1)


if __name__ == "__main__":
    unittest.main()
