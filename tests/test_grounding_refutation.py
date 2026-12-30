"""Grounded sketching, a separate sketch model and refutation of false gaps (branch research-v2)."""

import asyncio
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend.src.steps.grounding import NameIndex, library_context, name_hints, unknown_identifiers
from backend.src.steps.sketch_prove import (
    REFUTATION_NAME,
    read_refutation,
    refutation_source,
    statement_closure,
)
from backend.src.utils.config import AIConfig
from scripts.build_name_index import excluded, keep
from tests.test_sketch_prove import LEAN_OUTPUT, ROOT, SKETCH_BODY, Harness, reply

NAMES = [
    "Finset.card_le_card", "Multiset.card_le_card", "Finset.card_le_univ", "Nat.pos_of_ne_zero",
    "Nat.succ_le_iff", "Nat.succ_le_succ_iff", "Real.sqrt_lt_sqrt", "Finset.sum_range_succ",
]

# What Lean 4.30 + Mathlib printed for `plausible` on `∀ n : ℕ, n < 5 → n * n < 10`
# (scratch probe of 2026-11-20, path shortened).
PLAUSIBLE_FOUND = """T.lean:5:2: error:
===================
Found a counter-example!
n := 4
guard: 4 < 5
issue: 16 < 10 does not hold
(0 shrinks)
-------------------
"""
PLAUSIBLE_NONE = "Unable to find a counter-example\nT.lean:8:0: warning: declaration uses `sorry`\n"


class TestNameIndex(unittest.TestCase):
    def setUp(self):
        self.index = NameIndex(NAMES)

    def test_existing_names_get_no_suggestion(self):
        self.assertIn("Finset.card_le_card", self.index)
        self.assertEqual(self.index.suggest("Finset.card_le_card"), [])

    def test_primes_namespaces_and_close_spellings(self):
        self.assertEqual(self.index.suggest("Nat.pos_of_ne_zero'")[0], "Nat.pos_of_ne_zero")
        self.assertEqual(self.index.suggest("card_le_card")[:2], ["Finset.card_le_card", "Multiset.card_le_card"])
        self.assertIn("Nat.succ_le_iff", self.index.suggest("Nat.succ_le_iff'"))
        self.assertIn("Finset.sum_range_succ", self.index.suggest("Finset.sum_range_succ'"))
        self.assertEqual(self.index.suggest("Completely.unrelated_thing"), [])

    def test_load_reads_one_name_per_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "names.txt"
            path.write_text("\n".join(NAMES) + "\n", encoding="utf-8")
            self.assertEqual(len(NameIndex.load(path)), len(NAMES))

    def test_unknown_identifiers_in_old_and_new_lean_messages(self):
        output = (
            "T.lean:3:9: error: unknown identifier 'Finset.card_le_of_subset'\n"
            "T.lean:4:9: error: Unknown identifier `Nat.pos_of_ne_zero'`\n"
            "T.lean:5:2: error: unknown constant 'Real.sqrt_foo'\n"
            "T.lean:6:9: error: unknown identifier 'Finset.card_le_of_subset'\n"
        )
        self.assertEqual(
            unknown_identifiers(output),
            ["Finset.card_le_of_subset", "Nat.pos_of_ne_zero'", "Real.sqrt_foo"],
        )
        # Lean 4.34 on ProofBench (job 12959): field notation on the wrong type, and
        # the 4.34 spelling of an unknown constant, in the order Lean printed them
        output = (
            "P.lean:9:4: error: Invalid field `filter`: The environment does not contain `Function.filter`, so it is not possible\n"
            "P.lean:12:8: error: Unknown constant `Nat.strongInductionOn`\n"
            "P.lean:14:2: error: invalid field 'countP', the environment does not contain 'Function.countP'\n"
        )
        self.assertEqual(unknown_identifiers(output), ["Function.filter", "Nat.strongInductionOn", "Function.countP"])

    def test_hints_name_alternatives_and_skip_local_names(self):
        output = "error: unknown identifier 'h₃'\nerror: unknown identifier 'Nat.pos_of_ne_zero''\n"
        hints = name_hints(output, self.index)
        self.assertIn("`Nat.pos_of_ne_zero'` does not exist. Closest existing names: `Nat.pos_of_ne_zero`", hints)
        self.assertNotIn("h₃", hints)
        self.assertEqual(name_hints("error: unknown identifier 'x'\n", self.index), "")
        self.assertEqual(name_hints(output, None), "")
        self.assertIn("nothing with a similar name", name_hints("unknown identifier 'Qq.zzz_www'", self.index))


class TestLibraryContext(unittest.TestCase):
    def test_lists_project_declarations_the_problem_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            (project / "Proj").mkdir()
            (project / "Proj" / "Base.lean").write_text(
                "import Mathlib\n\nnamespace Proj\n\ndef weight (n : ℕ) : ℕ := n + 1\n\nend Proj\n",
                encoding="utf-8",
            )
            (project / "Proj" / "Graph.lean").write_text(
                "import Proj.Base\nimport Mathlib.Combinatorics.SimpleGraph.Basic\n\nnamespace Proj\n\n"
                "/-- A minor. -/\ndef IsMinor (G H : ℕ) : Prop :=\n  G ≤ H\n\n"
                "theorem isMinor_refl (G : ℕ) : IsMinor G G := le_refl G\n\n"
                "private theorem hidden : True := trivial\n\nend Proj\n",
                encoding="utf-8",
            )
            source = "import Proj.Graph\nimport Mathlib\n\ntheorem t (G : ℕ) : Proj.IsMinor G G := by\n  sorry\n"
            context = library_context(source, project)
        self.assertTrue(context.startswith("Declarations from the project files this theorem imports"))
        self.assertIn("- `Proj.IsMinor` (def): def IsMinor (G H : ℕ) : Prop", context)
        self.assertIn("`Proj.isMinor_refl` (theorem)", context)
        self.assertIn("`Proj.weight` (def)", context)      # imported by the imported module
        self.assertNotIn("hidden", context)
        # the theorem's own vocabulary comes first
        self.assertLess(context.index("Proj.IsMinor"), context.index("Proj.weight"))

    def test_nothing_when_only_mathlib_is_imported(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(library_context("import Mathlib\n\ntheorem t : True := by\n  sorry\n", tmp), "")


class TestRefutationText(unittest.TestCase):
    def test_statement_closure(self):
        self.assertEqual(
            statement_closure("theorem qedai_hole_2 (n : ℕ) (hn : 2 ≤ n)\n  (h₁ : n * n ≥ 4) : 0 < n"),
            "∀ (n : ℕ) (hn : 2 ≤ n)\n  (h₁ : n * n ≥ 4), 0 < n",
        )
        self.assertEqual(statement_closure("theorem qedai_hole_4 : (2 : ℕ) ^ 10 < 1000"), "(2 : ℕ) ^ 10 < 1000")
        self.assertEqual(
            statement_closure("theorem h {α : Type} [Fintype α] (f : α → ℕ) : ∀ x, f x ≤ f x"),
            "∀ {α : Type} [Fintype α] (f : α → ℕ), ∀ x, f x ≤ f x",
        )

    def test_source_tests_then_tries_to_prove_the_negation(self):
        source = refutation_source("import Mathlib\n\nopen Finset\n", "theorem qedai_hole_1 (n : ℕ) : n < 3")
        self.assertIn(
            "open Finset\n\nset_option maxHeartbeats 100000 in\nexample : ∀ (n : ℕ), n < 3 := by\n  plausible\n", source
        )
        self.assertIn(
            f"set_option maxHeartbeats 100000 in\ntheorem {REFUTATION_NAME} : ¬ (∀ (n : ℕ), n < 3) := by\n"
            "  first | decide | norm_num\n",
            source,
        )
        self.assertTrue(source.rstrip().endswith(f"#print axioms {REFUTATION_NAME}"))

    def test_reading_lean_verdicts(self):
        refuted, certified, counterexample = read_refutation(PLAUSIBLE_FOUND)
        self.assertEqual((refuted, certified), (True, False))
        self.assertEqual(counterexample.splitlines()[0], "n := 4")
        self.assertIn("issue: 16 < 10 does not hold", counterexample)
        self.assertEqual(read_refutation(PLAUSIBLE_NONE)[:2], (False, False))
        proved = PLAUSIBLE_FOUND + f"T.lean:12:0: info: '{REFUTATION_NAME}' depends on axioms: [propext]\n"
        self.assertEqual(read_refutation(proved)[:2], (True, True))
        clean = f"info: 'Case1.{REFUTATION_NAME}' does not depend on any axioms\n"
        refuted, certified, text = read_refutation(clean)
        self.assertEqual((refuted, certified), (True, True))
        self.assertIn("proved the negation", text)
        # an elaboration failure leaves `sorryAx`: that is no refutation
        failed = PLAUSIBLE_NONE + f"info: '{REFUTATION_NAME}' depends on axioms: [propext, sorryAx]\n"
        self.assertEqual(read_refutation(failed)[:2], (False, False))


class RefutingHarness(Harness):
    """Like Harness, with a counterexample checker that refutes gaps ending in ``false_goal``."""

    def __init__(self, *args, false_goal=", 0 < n", **settings):
        self.refuted_sources = []
        self.false_goal = false_goal
        super().__init__(*args, refute=self.refute, **settings)

    async def refute(self, source):
        self.refuted_sources.append(source)
        closure = source.split("example : ", 1)[1].split(" := by", 1)[0]
        if closure.endswith(self.false_goal):
            return 1, PLAUSIBLE_FOUND.replace("n := 4", "n := 0"), False
        return 1, PLAUSIBLE_NONE, False


SECOND_SKETCH = SKETCH_BODY.replace("have h₂ : 0 < n := sorry", "have h₂ : 1 ≤ n := sorry")
SECOND_OUTPUT = (
    "theorem qedai_hole_3 (n : ℕ) (hn : 2 ≤ n) : n * n ≥ 4 := sorry\n"
    "theorem qedai_hole_4 (n : ℕ) (hn : 2 ≤ n)\n  (h₁ : n * n ≥ 4) : 1 ≤ n := sorry\n"
)


class TestRefutationInTheSearch(unittest.TestCase):
    def test_a_refuted_gap_gets_no_prover_samples_and_its_sketch_is_redone(self):
        harness = RefutingHarness(
            [reply(SKETCH_BODY), reply(SECOND_SKETCH)],
            [(0, LEAN_OUTPUT, False), (0, SECOND_OUTPUT, False)],
            hole_parallelism=1,
        )
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual((result.holes_refuted, result.holes_refuted_certified, result.resketches), (1, 0, 1))
        self.assertFalse(any(lemma.rstrip().endswith(": 0 < n := by") for lemma in harness.lemmas))
        revision = harness.prompts[1]
        self.assertIn("has a counterexample that Lean found", revision)
        self.assertIn("n := 0", revision)
        self.assertIn("(h₁ : n * n ≥ 4) : 0 < n", revision)
        self.assertIn("have h₂ : 1 ≤ n", result.proof_source)
        self.assertGreaterEqual(result.refutation_checks, 3)

    def test_without_a_checker_nothing_changes(self):
        harness = Harness([reply(SKETCH_BODY)], [(0, LEAN_OUTPUT, False)])
        result = harness.run()
        self.assertTrue(result.success)
        self.assertEqual((result.refutation_checks, result.holes_refuted, result.resketches), (0, 0, 0))

    def test_a_checker_failure_is_no_verdict(self):
        async def broken(source):
            raise RuntimeError("REPL died")

        harness = Harness([reply(SKETCH_BODY)], [(0, LEAN_OUTPUT, False)], refute=broken)
        result = harness.run()
        self.assertTrue(result.success)
        self.assertEqual(result.holes_refuted, 0)
        self.assertTrue(any("REPL died" in item for item in result.failure_evidence))

    def test_rejected_sketches_get_name_hints(self):
        broken = "T.lean:8:2: error: unknown identifier 'Nat.pos_of_ne_zero''\n"
        harness = Harness(
            [reply(SKETCH_BODY), reply(SKETCH_BODY.replace("⟨h₁, h₂⟩", "⟨h₁,  h₂⟩"))],
            [(1, broken, False), (0, LEAN_OUTPUT.replace("hole_1", "hole_3").replace("hole_2", "hole_4"), False)],
            name_index=NameIndex(NAMES),
        )
        result = harness.run()
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(result.name_hints_given, 1)
        self.assertIn("Closest existing names: `Nat.pos_of_ne_zero`", harness.prompts[1])

    def test_the_library_is_part_of_the_first_prompt(self):
        harness = Harness([reply(SKETCH_BODY)], [(0, LEAN_OUTPUT, False)])
        asyncio.run(harness.step.solve(ROOT, "A demo.", library="Declarations from the project files ...:\n- `P.f` (def): def f"))
        self.assertIn("- `P.f` (def): def f", harness.prompts[0])
        self.assertLess(harness.prompts[0].index("Informal statement"), harness.prompts[0].index("`P.f`"))


class TestSettings(unittest.TestCase):
    def test_the_sketch_role_falls_back_to_dpps_then_to_the_main_model(self):
        clean = {key: "" for key in os.environ if key.startswith(("QEDAI_SKETCH_", "QEDAI_DPPS_"))}
        with mock.patch.dict(os.environ, {**clean, "QEDAI_MODEL_NAME": "glm-4.6", "QEDAI_MODEL_TEMPERATURE": "0.1"}):
            config = AIConfig()
            self.assertEqual(config.for_role("sketch"), config)
            with mock.patch.dict(os.environ, {"QEDAI_DPPS_MODEL_NAME": "dpps-model"}):
                self.assertEqual(config.for_role("sketch").model_name, "dpps-model")
            with mock.patch.dict(os.environ, {
                "QEDAI_SKETCH_MODEL_NAME": "claude-openmathos-k3-1-pro",
                "QEDAI_SKETCH_MODEL_ENDPOINT": "https://os.openmathmodel.org/v1",
                "QEDAI_SKETCH_TEMPERATURE": "1.0",
                "QEDAI_SKETCH_EXTRA_BODY": "{}",
                "QEDAI_MODEL_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}',
            }):
                config = AIConfig()
                sketch = config.for_role("sketch")
                self.assertEqual(sketch.model_name, "claude-openmathos-k3-1-pro")
                self.assertEqual(sketch.model_temperature, 1.0)
                self.assertEqual(sketch.extra_body(), {})            # none of GLM's request fields
                self.assertEqual(config.for_role("dpps").model_temperature, 0.1)
                self.assertNotEqual(sketch, config.for_role("dpps"))

    def test_switches(self):
        with mock.patch.dict(os.environ, {"QEDAI_SKETCH_REFUTE": "0", "QEDAI_SKETCH_LIBRARY": "off",
                                          "QEDAI_NAME_INDEX": " /x/names.txt ", "QEDAI_SKETCH_REFUTE_TIMEOUT": "30"}):
            config = AIConfig()
        self.assertEqual((config.sketch_refute, config.sketch_library), (False, False))
        self.assertEqual((config.name_index_path, config.sketch_refute_timeout), ("/x/names.txt", 30.0))
        with mock.patch.dict(os.environ, {"QEDAI_SKETCH_REFUTE": "1", "QEDAI_SKETCH_LIBRARY": "1"}):
            config = AIConfig()
        self.assertEqual((config.sketch_refute, config.sketch_library), (True, True))

    def test_name_index_filters(self):
        self.assertTrue(excluded("ProofBench.Mathlib.Combinatorics.X", ["ProofBench.Mathlib"]))
        self.assertFalse(excluded("ProofBench.Mathlib_Problems.Combinatorics.X", ["ProofBench.Mathlib"]))
        self.assertFalse(excluded("Mathlib.Order.Basic", ["ProofBench.Mathlib"]))
        self.assertTrue(keep("Finset.card_le_card"))
        for generated in ("Foo.proof_1", "Foo.match_2", "Nat.instAddNat", "_private.X.y", "Foo._aux"):
            self.assertFalse(keep(generated), generated)


class TestOrchestratorWiring(unittest.TestCase):
    """``_run_sketch_prove`` uses the sketch model, the name index and the refutation checker."""

    def test_sketch_stage_wiring(self):
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        lean_outputs = [(0, LEAN_OUTPUT, False)]
        calls = {"dpps": 0, "sketch": [], "refute": 0}

        class Formalizer:
            def __init__(self, name):
                self.name = name

            async def complete(self, prompt, system_prompt=None, model_name=None, max_tokens=None):
                if self.name == "dpps":
                    calls["dpps"] += 1
                    return ""
                calls["sketch"].append((model_name, max_tokens, system_prompt.split(".")[0]))
                if "not in Lean" in prompt:
                    return "Step 1: square the hypothesis. Step 2: n is positive."
                return reply(SKETCH_BODY)

        class Prover:
            async def prove(self, source, verifier, time_budget=0.0, samples=1):
                from backend.src.steps.whole_proof import assemble_candidate, split_root
                root = split_root(source)
                proof = assemble_candidate(root, f"{root.declaration} := by\n  omega\n")
                return SimpleNamespace(success=True, proof_source=proof, samples_generated=1,
                                       verification_calls=1, failure_evidence=[])

        async def run_lean(code):
            return lean_outputs.pop(0)

        async def refute(code):
            calls["refute"] += 1
            return 1, PLAUSIBLE_NONE, False

        async def verify(proof_id, proof_code, original_code):
            return SimpleNamespace(is_valid="sorry" not in proof_code, lean_output="")

        with tempfile.TemporaryDirectory() as tmp:
            names = Path(tmp) / "names.txt"
            names.write_text("\n".join(NAMES), encoding="utf-8")
            orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
            orchestrator.logger = logging.getLogger("test-sketch-wiring")
            orchestrator.config = SimpleNamespace(
                sketch_library=True, sketch_library_limit=40, name_index_path=str(names),
                sketch_refute=True, sketch_max_tokens=32768, sketch_samples=1, sketch_revisions=0,
                sketch_max_sketches=1, sketch_max_holes=8, sketch_depth=0, sketch_time_budget=600.0,
                sketch_hole_samples=1, sketch_hole_time_budget=60.0, sketch_hole_parallelism=1,
                sketch_informal_proof=True, sketch_informal_max_tokens=16384,
            )
            orchestrator.whole_proof_steps = [Prover()]
            orchestrator.dpps_formalizer = Formalizer("dpps")
            orchestrator.sketch_formalizer = Formalizer("sketch")
            orchestrator.lean_executor = SimpleNamespace(_run_lean=run_lean)
            orchestrator.refute_executor = SimpleNamespace(_run_lean=refute)
            orchestrator.lean_verification_step = SimpleNamespace(_verify_single_proof=verify)
            metrics = {}
            result = asyncio.run(orchestrator._run_sketch_prove(
                SimpleNamespace(formal_statement=ROOT, required_imports=["Mathlib"]), "A demo.", "glm-4.6", metrics,
            ))
            self.assertEqual(len(orchestrator._name_index()), len(NAMES))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(calls["dpps"], 0)
        # Its own model, not the request's: first the proof in words, then the sketch.
        self.assertEqual(calls["sketch"], [
            (None, 16384, "You are a research mathematician"),
            (None, 32768, "You are an expert in mathematics and in Lean 4 with Mathlib"),
        ])
        self.assertEqual(calls["refute"], 2)
        self.assertEqual(metrics["sketch"]["refutation_checks"], 2)
        self.assertEqual(metrics["sketch"]["holes_refuted"], 0)
        self.assertEqual(metrics["sketch"]["verified"], 1)
        self.assertEqual(metrics["sketch"]["informal_proofs"], 1)
        self.assertEqual(len(result.subgoals), 2)

    def test_a_missing_name_index_means_no_hints(self):
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        orchestrator = QEDAIOrchestrator.__new__(QEDAIOrchestrator)
        orchestrator.logger = logging.getLogger("test-sketch-wiring")
        orchestrator.config = SimpleNamespace(name_index_path="/does/not/exist/names.txt")
        with self.assertLogs("test-sketch-wiring", level="WARNING"):
            self.assertIsNone(orchestrator._name_index())
        self.assertIsNone(orchestrator._name_index())          # cached, warned once
        orchestrator.config = SimpleNamespace(name_index_path="")
        self.assertIsNone(orchestrator._name_index())


if __name__ == "__main__":
    unittest.main()
