"""ProofNet# loading in the miniF2F harness: statement mapping, per-header validation, exclusions."""

from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from benchmarks.minif2f import dataset
from benchmarks.minif2f.dataset import (
    DATASET_ID,
    DATASET_REVISION,
    PROOFNET_DATASET_ID,
    PROOFNET_DATASET_REVISION,
    DatasetValidationError,
    attribute_lean_errors,
    default_revision,
    expected_split_size,
    is_pinned_dataset,
    proofnet_problem_from_row,
    validate_reference_signatures,
)
from benchmarks.minif2f.runner import _read_excluded, _select_problems, build_parser

HEADER = "import Mathlib\n\nopen Function Fintype Subgroup\nopen scoped BigOperators"

ROW_GROUP = {
    "id": "Artin|exercise_2_3_2",
    "nl_statement": "Let a, b be elements of a group.  Prove that ba is conjugate to ab.",
    "nl_proof": "SECRET INFORMAL PROOF",
    "lean4_src_header": HEADER,
    "lean4_formalization": (
        "theorem exercise_2_3_2 {G : Type*} [Group G] (a b : G) :\n"
        "  ∃ g : G, b* a = g * a * b * g⁻¹ :="
    ),
}
ROW_DEF = {
    "id": "Munkres|exercise_16_6",
    "nl_statement": "Show that the rational rectangles form a basis.",
    "nl_proof": "SECRET INFORMAL PROOF",
    "lean4_src_header": "import Mathlib\n\nopen Set",
    "lean4_formalization": (
        "def rational (x : ℝ) := x ∈ range ((↑) : ℚ → ℝ)\n\n"
        "theorem exercise_16_6 (S : Set (Set (ℝ × ℝ))) : S = S :="
    ),
}


class ProofNetMappingTests(unittest.TestCase):
    def test_statement_gets_an_open_proof_entry_and_keeps_its_header(self):
        problem = proofnet_problem_from_row(ROW_GROUP, "test")
        self.assertEqual(problem.key, "test/Artin|exercise_2_3_2")
        self.assertEqual(problem.theorem_name, "exercise_2_3_2")
        self.assertEqual(problem.category, "Artin")
        self.assertTrue(problem.own_preamble)
        self.assertTrue(problem.formal_source.startswith(HEADER))
        self.assertTrue(problem.formal_source.rstrip().endswith(":= by"))
        self.assertNotIn("sorry", problem.formal_source)
        self.assertNotIn("SECRET", problem.formal_source)
        self.assertNotIn(":=", problem.raw_declaration)

    def test_helper_definitions_stay_in_the_preamble(self):
        problem = proofnet_problem_from_row(ROW_DEF, "valid")
        self.assertEqual(problem.split, "valid")
        self.assertEqual(problem.theorem_name, "exercise_16_6")
        before_theorem = problem.formal_source.split(problem.raw_declaration)[0]
        self.assertIn("def rational", before_theorem)
        self.assertTrue(problem.raw_declaration.startswith("theorem exercise_16_6"))

    def test_legacy_big_operator_syntax_is_ported_and_recorded(self):
        row = {
            **ROW_GROUP,
            "lean4_formalization": (
                "theorem exercise_3_7 (a : ℕ → ℝ) (n : ℕ) :\n"
                "  ∑ i in Finset.range n, a i = ∑ i in Finset.range n, a i :="
            ),
        }
        problem = proofnet_problem_from_row(row, "test")
        self.assertEqual(problem.compatibility_transforms, ("legacy_big_operator_in_to_membership",))
        self.assertIn("∑ i ∈ Finset.range n", problem.raw_declaration)
        self.assertNotIn(" in Finset", problem.formal_source)
        self.assertEqual(proofnet_problem_from_row(ROW_GROUP, "test").compatibility_transforms, ())

    def test_rejects_unknown_split_and_empty_rows(self):
        with self.assertRaises(DatasetValidationError):
            proofnet_problem_from_row(ROW_GROUP, "train")
        with self.assertRaises(DatasetValidationError):
            proofnet_problem_from_row({**ROW_GROUP, "nl_statement": " "}, "test")
        with self.assertRaises(DatasetValidationError):
            proofnet_problem_from_row({**ROW_GROUP, "lean4_formalization": ""}, "test")

    def test_dataset_pins_and_sizes(self):
        self.assertEqual(expected_split_size(PROOFNET_DATASET_ID, "test"), 186)
        self.assertEqual(expected_split_size(PROOFNET_DATASET_ID, "valid"), 185)
        self.assertEqual(expected_split_size(DATASET_ID, "test"), 244)
        self.assertEqual(default_revision(PROOFNET_DATASET_ID), PROOFNET_DATASET_REVISION)
        self.assertEqual(default_revision(DATASET_ID), DATASET_REVISION)
        self.assertTrue(is_pinned_dataset(PROOFNET_DATASET_ID, PROOFNET_DATASET_REVISION))
        self.assertFalse(is_pinned_dataset(PROOFNET_DATASET_ID, DATASET_REVISION))

    def test_runner_resolves_the_dataset_revision_per_dataset(self):
        args = build_parser().parse_args(["--dataset-id", PROOFNET_DATASET_ID, "--split", "valid"])
        self.assertIsNone(args.dataset_revision)  # resolved in main()
        self.assertEqual(args.split, "valid")


class ErrorAttributionTests(unittest.TestCase):
    def test_errors_map_to_the_declaration_that_contains_them(self):
        output = "f.lean:20:1: error: x\nf.lean:21:3: error: y\nf.lean:30:0: warning: z"
        self.assertEqual(attribute_lean_errors(output, [10, 18, 25]), ({1}, False))

    def test_error_before_the_first_declaration_is_a_prefix_error(self):
        self.assertEqual(attribute_lean_errors("f.lean:3:0: error: h", [10]), (set(), True))

    def test_warnings_alone_fail_nothing(self):
        self.assertEqual(
            attribute_lean_errors("f.lean:12:0: warning: declaration uses 'sorry'", [10]),
            (set(), False),
        )


def _fake_lean(args, **kwargs):
    """Fake `lake env lean FILE`: every theorem named `bad` gets an error."""

    path = Path(args[-1])
    lines = path.read_text(encoding="utf-8").splitlines()
    errors = [
        f"{path}:{number}:2: error: boom"
        for number, line in enumerate(lines, start=1)
        if line.startswith("theorem bad")
    ]
    code = 1 if errors else 0
    return SimpleNamespace(returncode=code, stdout=b"", stderr="\n".join(errors).encode())


class PerHeaderValidationTests(unittest.TestCase):
    def _problems(self):
        rows = []
        for name, header in (("good1", "import Mathlib\nopen Set"), ("bad", "import Mathlib\nopen Set"),
                             ("good2", "import Mathlib\nopen Nat")):
            rows.append({
                "id": f"Book|{name}",
                "nl_statement": "x",
                "lean4_src_header": header,
                "lean4_formalization": f"theorem {name} : 1 = 1 :=",
            })
        return [proofnet_problem_from_row(row, "test") for row in rows]

    def test_failures_are_listed_not_fatal(self):
        with tempfile.TemporaryDirectory() as workspace, mock.patch.object(
            dataset.subprocess, "run", side_effect=_fake_lean
        ) as run:
            result = validate_reference_signatures(self._problems(), workspace=workspace)
        self.assertTrue(result.success)
        self.assertEqual(result.failed_ids, ("Book|bad",))
        self.assertEqual(result.declarations, 3)
        self.assertEqual(run.call_count, 2)  # two distinct headers, two files

    def test_a_broken_header_fails_the_whole_group(self):
        def broken(args, **kwargs):
            path = Path(args[-1])
            return SimpleNamespace(
                returncode=1, stdout=b"", stderr=f"{path}:1:0: error: unknown package".encode()
            )

        with tempfile.TemporaryDirectory() as workspace, mock.patch.object(
            dataset.subprocess, "run", side_effect=broken
        ):
            result = validate_reference_signatures(self._problems(), workspace=workspace)
        self.assertEqual(len(result.failed_ids), 3)


class ExclusionTests(unittest.TestCase):
    def test_excluded_ids_leave_the_selection_and_comments_are_ignored(self):
        problems = [
            proofnet_problem_from_row(ROW_GROUP, "test"),
            proofnet_problem_from_row(ROW_DEF, "test"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "uncompilable_ids.txt"
            path.write_text("# comment\nMunkres|exercise_16_6\n\n", encoding="utf-8")
            self.assertEqual(_read_excluded(str(path)), {"Munkres|exercise_16_6"})
            args = argparse.Namespace(
                exclude_file=str(path), ids="", shuffle=False, seed=0, offset=0, limit=0,
                num_shards=1, shard_index=0,
            )
            selected = _select_problems(problems, args)
        self.assertEqual([item.dataset_id for item in selected], ["Artin|exercise_2_3_2"])

    def test_no_file_excludes_nothing(self):
        self.assertEqual(_read_excluded(""), set())


if __name__ == "__main__":
    unittest.main()
