from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CORPUS = _load("qedai_lean_corpus_under_test", "backend/src/vector_db/lean_corpus.py")
DPPS = _load("qedai_dpps_for_corpus_test", "backend/src/steps/dpps.py")
PGTM = _load("qedai_pgtm_for_corpus_test", "backend/src/steps/pgtm.py")


SAMPLE = '''/-
Copyright header with a nested /- comment -/ inside.
-/
module

public import Mathlib.Algebra.Group.Defs

/-!
# Module doc mentioning theorem fake_in_module_doc : False
-/

@[expose] public section

open Function

namespace Foo

/-- The first lemma. -/
@[simp]
theorem bar (n : Nat) : n + 0 = n := by
  simp -- theorem fake_in_line_comment : False

@[to_additive (attr := simp) add_baz]
lemma baz {a b : Nat}
    (h : a = b) :
    b = a := h.symm

private theorem hidden : True := trivial

@[deprecated (since := "2026-01-01")]
theorem old : True := trivial

protected theorem guarded : 1 = 1 := rfl

theorem _root_.top_level : True := trivial

theorem abs_like (a : Int) :
    |a| = |a| := rfl

theorem by_cases : ∀ n : Nat, n = n
  | 0 => rfl
  | n + 1 => rfl

def notATheorem : Nat := "-- theorem fake_in_string".length

section Inner
variable (x : Nat)
theorem inner_thm : x = x := rfl
end Inner

namespace Deep.Deeper
theorem deep : True := trivial
end Deep.Deeper

end Foo

theorem after_namespace : True := trivial
'''


class TestLeanSourceExtraction(unittest.TestCase):
    def setUp(self):
        self.declarations = CORPUS.extract_declarations(SAMPLE, "Mathlib.Test.Sample", "Mathlib/Test/Sample.lean")
        self.by_name = {item.name: item for item in self.declarations}

    def test_names_follow_namespaces_sections_and_root(self):
        self.assertEqual(
            sorted(self.by_name),
            sorted([
                "Foo.bar",
                "Foo.baz",
                "Foo.hidden",
                "Foo.old",
                "Foo.guarded",
                "top_level",
                "Foo.abs_like",
                "Foo.by_cases",
                "Foo.inner_thm",
                "Foo.Deep.Deeper.deep",
                "after_namespace",
            ]),
        )

    def test_comments_and_strings_do_not_create_declarations(self):
        for fake in ("fake_in_module_doc", "fake_in_line_comment", "fake_in_string"):
            self.assertFalse(any(fake in name for name in self.by_name), fake)

    def test_docstring_attributes_and_modifiers(self):
        bar = self.by_name["Foo.bar"]
        self.assertEqual(bar.docstring, "The first lemma.")
        self.assertEqual(bar.attributes, ("@[simp]",))
        self.assertEqual(self.by_name["Foo.baz"].docstring, "")
        self.assertTrue(self.by_name["Foo.hidden"].private)
        self.assertTrue(self.by_name["Foo.old"].deprecated)
        self.assertFalse(self.by_name["Foo.guarded"].private)

    def test_signatures_stop_at_the_proof(self):
        self.assertEqual(self.by_name["Foo.bar"].signature, "(n : Nat) : n + 0 = n")
        self.assertEqual(self.by_name["Foo.baz"].signature, "{a b : Nat} (h : a = b) : b = a")
        self.assertEqual(self.by_name["Foo.abs_like"].signature, "(a : Int) : |a| = |a|")
        self.assertEqual(self.by_name["Foo.by_cases"].signature, ": ∀ n : Nat, n = n")
        self.assertEqual(
            self.by_name["Foo.bar"].statement,
            "theorem Foo.bar (n : Nat) : n + 0 = n",
        )

    def test_module_names(self):
        self.assertEqual(
            CORPUS.module_name_for("Mathlib/Algebra/Group/Basic.lean"),
            "Mathlib.Algebra.Group.Basic",
        )
        self.assertEqual(CORPUS.module_name_for("ProofBench\\Mathlib\\X.lean"), "ProofBench.Mathlib.X")

    def test_extract_tree_skips_lake_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Mathlib").mkdir()
            (root / "Mathlib" / "A.lean").write_text("theorem a : True := trivial\n", encoding="utf-8")
            (root / "Mathlib" / ".lake").mkdir()
            (root / "Mathlib" / ".lake" / "B.lean").write_text("theorem b : True := trivial\n", encoding="utf-8")
            names = [item.name for item in CORPUS.extract_tree(root, ["Mathlib"])]
        self.assertEqual(names, ["a"])


def _environment(*entries):
    return {
        name: CORPUS.EnvironmentTheorem(name=name, module=module, type=type_)
        for name, module, type_ in entries
    }


class TestCorpusAssembly(unittest.TestCase):
    def setUp(self):
        self.declarations = CORPUS.extract_declarations(SAMPLE, "Mathlib.Test.Sample")
        self.environment = _environment(
            ("Foo.bar", "Mathlib.Test.Sample", "∀ (n : ℕ), n + 0 = n"),
            ("Foo.baz", "Mathlib.Test.Moved", "∀ {a b : ℕ}, a = b → b = a"),
            ("Foo.add_baz", "Mathlib.Test.Sample", "∀ {a b : ℕ}, a = b → b = a"),
            ("Other.unrelated", "Mathlib.Elsewhere", "True"),
            ("Foo.mk.injEq", "Mathlib.Test.Sample", "True"),
            ("Foo.bar.congr_simp", "Mathlib.Test.Sample", "True"),
            ("Foo.bar.hcongr_3", "Mathlib.Test.Sample", "True"),
            ("Foo.bar_apply", "Mathlib.Test.Sample", "True"),
        )

    def _records(self, **kwargs):
        stats = CORPUS.CorpusStatistics()
        records = CORPUS.build_mathlib_records(
            self.declarations,
            origin="mathlib@test",
            environment=self.environment,
            environment_source_names={"Foo.bar", "Foo.baz"},
            statistics=stats,
            **kwargs,
        )
        return {record.id: record for record in records}, stats

    def test_pinned_names_are_premises_with_pinned_modules(self):
        records, _ = self._records()
        self.assertTrue(records["Foo.bar"].premise_usable)
        self.assertEqual(records["Foo.bar"].source, "Mathlib.Test.Sample")
        # The pinned environment moved the lemma: the import must follow the pin.
        self.assertEqual(records["Foo.baz"].source, "Mathlib.Test.Moved")

    def test_names_missing_at_pin_become_context_only(self):
        records, stats = self._records()
        context = records["context:Foo.guarded"]
        self.assertFalse(context.premise_usable)
        self.assertEqual(context.lean_name, "Foo.guarded")
        self.assertFalse(context.source.startswith("Mathlib"))
        self.assertGreater(stats.counts["context_only_missing_at_pin"], 0)

    def test_private_and_deprecated_are_skipped(self):
        records, stats = self._records()
        names = {record.lean_name for record in records.values()}
        self.assertNotIn("Foo.hidden", names)
        self.assertNotIn("Foo.old", names)
        self.assertEqual(stats.counts["skipped_private"], 1)
        self.assertEqual(stats.counts["skipped_deprecated"], 1)

    def test_generated_twins_only_for_indexed_modules(self):
        records, _ = self._records()
        twin = records["Foo.add_baz"]
        self.assertTrue(twin.premise_usable)
        self.assertEqual(twin.kind, CORPUS.KIND_GENERATED)
        self.assertEqual(twin.statement, "theorem Foo.add_baz : ∀ {a b : ℕ}, a = b → b = a")
        self.assertNotIn("Other.unrelated", records)
        self.assertNotIn("Foo.mk.injEq", records)
        self.assertNotIn("Foo.bar.congr_simp", records)
        self.assertNotIn("Foo.bar.hcongr_3", records)
        # @[simps]-style lemmas are real premises and stay.
        self.assertTrue(records["Foo.bar_apply"].premise_usable)
        without, _ = self._records(include_generated=False)
        self.assertNotIn("Foo.add_baz", without)

    def test_source_only_mode_is_context_unless_compatible(self):
        unverified = CORPUS.build_mathlib_records(self.declarations, origin="mathlib@x")
        self.assertFalse(any(record.premise_usable for record in unverified))
        trusted = CORPUS.build_mathlib_records(self.declarations, origin="mathlib@x", assume_compatible=True)
        self.assertTrue(all(record.premise_usable for record in trusted))

    def test_project_and_informal_records_are_context_only(self):
        project = CORPUS.build_project_records(
            CORPUS.extract_declarations("theorem SimpleGraph.cool : True := trivial\n", "ProofBench.Mathlib.Cool"),
            origin="proofbench@abc",
        )
        self.assertEqual(project[0].id, "context:proofbench@abc:SimpleGraph.cool")
        self.assertEqual(project[0].source, "proofbench@abc:ProofBench.Mathlib.Cool")
        lemma = SimpleNamespace(
            id="group_identity",
            statement="In any group G, the identity element is unique",
            proof="e = e * e' = e'",
            tags=["group_theory"],
            complexity=2,
            source="Abstract Algebra",
            dependencies=["other"],
        )
        informal = CORPUS.informal_records([lemma])[0]
        self.assertEqual(informal.id, "informal:group_identity")
        self.assertEqual(informal.dependencies, ["informal:other"])
        CORPUS.validate_records(project + [informal])

    def test_validation_rejects_contract_violations(self):
        good = self._records()[0]["Foo.bar"]
        bare_context = CORPUS.CorpusRecord(**{**good.__dict__, "premise_usable": False, "source": "x"})
        with self.assertRaises(ValueError):
            CORPUS.validate_records([bare_context])
        context_import = CORPUS.CorpusRecord(
            **{**good.__dict__, "id": "context:Foo.bar", "premise_usable": False}
        )
        with self.assertRaises(ValueError):
            CORPUS.validate_records([context_import])
        with self.assertRaises(ValueError):
            CORPUS.validate_records([good, good])

    def test_jsonl_round_trip_and_ingest(self):
        records = list(self._records()[0].values())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            self.assertEqual(CORPUS.write_jsonl(records, path), len(records))
            restored = CORPUS.read_jsonl(path)
            first = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual([item.id for item in restored], [item.id for item in records])
        self.assertIsInstance(first["premise_usable"], bool)

        class FakeCollection:
            def __init__(self):
                self.calls = []

            def upsert(self, **kwargs):
                self.calls.append(kwargs)

        collection = FakeCollection()
        total = CORPUS.ingest_records(collection, lambda texts: [[0.0, 1.0]] * len(texts), restored, batch_size=2)
        self.assertEqual(total, len(restored))
        self.assertEqual(sum(len(call["ids"]) for call in collection.calls), len(restored))
        metadata = collection.calls[0]["metadatas"][0]
        for key in ("statement", "tags", "complexity", "source", "dependencies", "lean_name", "premise_usable"):
            self.assertIn(key, metadata)
        self.assertTrue(all(isinstance(value, (str, int, float, bool)) for value in metadata.values()))


class TestCorpusContractsWithDPPSAndPGTM(unittest.TestCase):
    def _lemmas(self):
        stats = CORPUS.CorpusStatistics()
        records = CORPUS.build_mathlib_records(
            CORPUS.extract_declarations(SAMPLE, "Mathlib.Test.Sample"),
            origin="mathlib@test",
            environment=_environment(("Foo.bar", "Mathlib.Test.Sample", "∀ (n : ℕ), n + 0 = n")),
            statistics=stats,
        )
        records += CORPUS.informal_records([
            SimpleNamespace(id="group_identity", statement="identity is unique", proof="", tags=[], complexity=2, source="Abstract Algebra", dependencies=[])
        ])
        return records

    def test_dpps_only_turns_premise_records_into_tactics(self):
        lemmas = [
            {"id": record.id, "statement": record.statement, "relevance_score": 0.9, "source": record.source}
            for record in self._lemmas()
        ]
        package = DPPS.SubgoalPackage.from_mapping(
            {
                "subgoal_id": 0,
                "natural_language_statement": "n plus zero is n",
                "formal_statement": "∀ n : Nat, n + 0 = n",
                "hypotheses": [],
                "dependencies": [],
                "imports": [],
                "lemmas": lemmas,
                "tactics": [],
                "compute_budget": 10.0,
                "priority_score": 0.5,
                "gap_flag": False,
            },
            0,
        )
        search = DPPS.DistributedParallelProofSearch(None, lean_executor=SimpleNamespace())
        actions = asyncio.run(search._ground_actions(package, None, [], [], False, None))
        premise_actions = [action for action in actions if action.split()[0] in {"exact", "apply", "rw", "simpa"}]
        self.assertIn("exact Foo.bar", premise_actions)
        self.assertTrue(all("Foo.bar" in action for action in premise_actions), premise_actions)
        self.assertFalse(any("context:" in action or "informal:" in action or "group_identity" in action for action in actions))

    def test_pgtm_only_promotes_pinned_mathlib_modules_to_imports(self):
        candidates = [
            PGTM.RelevantCandidate(
                id=record.id,
                statement=record.statement,
                type="lemma",
                relevance_score=0.9,
                rank=index,
                source=record.source,
            )
            for index, record in enumerate(self._lemmas())
        ]
        imports = PGTM.ParallelGlobalTacticsManager._import_evidence({"imports": []}, candidates)
        self.assertEqual(imports, ["Mathlib.Test.Sample"])



class TestPremiseSimilarityThreshold(unittest.TestCase):
    """Premise retrieval must not inherit the 0.7 exemplar threshold."""

    @classmethod
    def setUpClass(cls):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from backend.src.vector_db.lemma_retrieval import LemmaRetriever

        cls.LemmaRetriever = LemmaRetriever

    def _retriever(self, premise_threshold):
        class FakeModel:
            def encode(self, texts, **kwargs):
                import numpy as np

                return np.zeros((len(texts), 4))

        class FakeCollection:
            def query(self, **kwargs):
                # similarity = 1 / (1 + distance): 0.8, 0.5, 0.4167, 0.3
                return {
                    "ids": [["Close.lemma", "Medium.lemma", "Weak.lemma", "Noise.lemma"]],
                    "documents": [["theorem a : True"] * 4],
                    "metadatas": [[{"source": "Mathlib.A"}] * 4],
                    "distances": [[0.25, 1.0, 1.4, 2.3333]],
                }

        retriever = self.LemmaRetriever.__new__(self.LemmaRetriever)
        retriever.embedding_model = FakeModel()
        retriever.collection = FakeCollection()
        retriever.logger = SimpleNamespace(info=lambda *args, **kwargs: None)
        retriever.similarity_threshold = 0.7
        retriever.premise_similarity_threshold = premise_threshold
        return retriever

    def test_exemplar_retrieval_keeps_strict_threshold(self):
        result = self._retriever(0.4).retrieve_lemmas("query", top_k=4)
        self.assertEqual([lemma.id for lemma in result.lemmas], ["Close.lemma"])

    def test_batch_retrieval_uses_premise_floor(self):
        results = self._retriever(0.4).batch_retrieve(["q1", "q2"], top_k=4)
        self.assertEqual(len(results), 2)
        self.assertEqual(
            [lemma.id for lemma in results[0].lemmas],
            ["Close.lemma", "Medium.lemma", "Weak.lemma"],
        )

    def test_per_call_override(self):
        result = self._retriever(0.4).retrieve_lemmas("query", top_k=4, min_similarity=0.0)
        self.assertEqual(len(result.lemmas), 4)

    def test_config_default_and_environment_override(self):
        from unittest import mock

        from backend.src.utils.config import AIConfig

        base = {"QEDAI_MODEL_NAME": "test-model", "OPENAI_API_KEY": "test-key"}
        with mock.patch.dict("os.environ", base, clear=False):
            import os

            os.environ.pop("QEDAI_PREMISE_SIMILARITY_THRESHOLD", None)
            self.assertEqual(AIConfig().premise_similarity_threshold, 0.4)
            self.assertEqual(AIConfig().similarity_threshold, 0.7)
        with mock.patch.dict("os.environ", {**base, "QEDAI_PREMISE_SIMILARITY_THRESHOLD": "0.33"}, clear=False):
            self.assertEqual(AIConfig().premise_similarity_threshold, 0.33)
            self.assertEqual(AIConfig.from_env().premise_similarity_threshold, 0.33)


if __name__ == "__main__":
    unittest.main()
