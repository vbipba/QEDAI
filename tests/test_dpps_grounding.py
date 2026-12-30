"""DPPS grounds complete tactics, labels Lean failures honestly and reports per-tactic outcomes."""

import asyncio
import unittest
from types import SimpleNamespace

from backend.src.steps import dpps as DPPS


def package(tactics=(), lemmas=(), imports=("Mathlib",)):
    return DPPS.SubgoalPackage(
        subgoal_id=0,
        natural_language_statement="probe",
        formal_statement="a + 0 ≤ b",
        hypotheses=["a b : ℕ", "h : a ≤ b"],
        dependencies=[],
        imports=list(imports),
        lemmas=[dict(item) for item in lemmas],
        tactics=list(tactics),
        compute_budget=16.0,
        priority_score=1.0,
        gap_flag=False,
    )


class FakeFormalizer:
    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    async def complete(self, prompt, system_prompt=None, model_name=None):
        self.calls += 1
        return self.reply


class TestClassifier(unittest.TestCase):
    def categories(self, text):
        return [error.category for error in DPPS._parse_lean_errors(text, "tac")]

    def test_tactic_failures_are_failed_tactic_not_infrastructure(self):
        # These are the real messages the REPL returned for the default closers.
        for message in (
            "qedai_repl.lean:4:2: error: Tactic `rfl` failed: The left-hand side",
            "qedai_repl.lean:4:2: error: omega could not prove the goal:",
            "qedai_repl.lean:4:2: error: linarith failed to find a contradiction",
            "qedai_repl.lean:4:2: error: `simp` made no progress",
            "qedai_repl.lean:4:2: error: not a positivity goal",
            "qedai_repl.lean:4:2: error: tactic 'aesop' failed, made no progress",
            "qedai_repl.lean:4:2: error: Expected type must not contain free variables",
        ):
            errors = DPPS._parse_lean_errors(message, "tac")
            self.assertEqual([e.category for e in errors], ["failed_tactic"], message)
            self.assertTrue(errors[0].recoverable)

    def test_checker_problems_stay_infrastructure_errors(self):
        errors = DPPS._parse_lean_errors(
            "qedai_repl.lean:1:0: error: Lean REPL process exited unexpectedly\nfake panic"
        )
        self.assertEqual([e.category for e in errors], ["infrastructure_error"])
        self.assertFalse(errors[0].recoverable)
        self.assertEqual(
            self.categories("qedai_repl.lean:1:0: error: Lean REPL check timed out after 60s"),
            ["infrastructure_error"],
        )

    def test_heartbeat_timeouts_and_unknown_messages(self):
        self.assertEqual(
            self.categories("x.lean:3:2: error: (deterministic) timeout at whnf, maximum number of heartbeats (200000)"),
            ["timeout"],
        )
        self.assertEqual(self.categories("x.lean:3:2: error: something new from Lean"), ["lean_error"])
        self.assertEqual(
            self.categories("x.lean:4:7: error: unexpected end of input; expected '['"),
            ["syntax_error"],
        )


class TestIncompleteTactics(unittest.TestCase):
    def test_bare_keywords_and_library_search_are_rejected(self):
        for action in ("exact", "apply", "rw", "induction", "simp only", "exact?", "apply?", "rw [h] at", "nlinarith [sq_nonneg (a - b),"):
            self.assertTrue(DPPS._is_incomplete_tactic(action), action)
        for action in ("exact h", "rw [Nat.add_zero]", "intro", "simp", "nlinarith [sq_nonneg (a - b)]", "norm_num at *", "field_simp; ring"):
            self.assertFalse(DPPS._is_incomplete_tactic(action), action)

    def test_terms_and_lean3_names_are_not_tactics(self):
        # Run 11881 spent 38 Lean checks on these; none is a Lean 4 tactic.
        for action in ("Nat.succ", "Fin.succ n", "Int.succ", "refl", "Real.log_pos", "existsi 2"):
            self.assertTrue(DPPS._is_incomplete_tactic(action), action)
        self.assertFalse(DPPS._is_incomplete_tactic("exact Nat.succ_le_of_lt h"))
        # Lean 3 `with` name lists versus Lean 4 alternatives and patterns.
        for action in ("cases h with x hx", "induction n with n ih"):
            self.assertTrue(DPPS._is_incomplete_tactic(action), action)
        for action in ("induction n with | zero => simp | succ k ih => simp", "rcases h with ⟨x, hx⟩", "cases h with | inl h => simp | inr h => simp", "induction n"):
            self.assertFalse(DPPS._is_incomplete_tactic(action), action)

    def test_goal_shape_gate_drops_closers_that_cannot_apply(self):
        goals = ("a b : ℕ\nh : a ≤ b", "⊢ a + 0 ≤ b")
        for action in ("omega", "linarith", "nlinarith [h]", "rfl", "simp", "aesop", "norm_num"):
            self.assertTrue(DPPS._closer_applicable(action, goals), action)
        for action in ("positivity", "field_simp", "ring_nf", "ring", "tauto", "assumption"):
            self.assertFalse(DPPS._closer_applicable(action, goals), action)
        self.assertTrue(DPPS._closer_applicable("assumption", ("a b : ℕ\nh : a ≤ b", "⊢ a ≤ b")))
        self.assertFalse(DPPS._closer_applicable("assumption", ("x : ℕ\nhx : 1 < x", "⊢ 0 < x")))
        self.assertTrue(DPPS._closer_applicable("positivity", ("x : ℕ", "⊢ 0 < Real.log ↑x")))
        self.assertTrue(DPPS._closer_applicable("positivity", ("x : ℕ", "⊢ Real.log ↑x ≠ 0")))
        self.assertTrue(DPPS._closer_applicable("field_simp", ("x : ℝ\nhx : x ≠ 0", "⊢ x / x = 1")))
        self.assertFalse(DPPS._closer_applicable("rfl", ("x : ℕ", "⊢ 0 < x")))
        self.assertFalse(DPPS._closer_applicable("omega", ("n : ℕ", "⊢ ∃ k, n = 2 * k")))
        self.assertTrue(DPPS._closer_applicable("tauto", ("p q : Prop\nhp : p", "⊢ p ∧ (q → p)")))
        # No goal text (e.g. the bare "unsolved goal" placeholder): nothing is dropped.
        self.assertTrue(DPPS._closer_applicable("positivity", ("unsolved goal",)))

    def test_lean3_surface_syntax_is_modernised(self):
        self.assertEqual(
            DPPS.modernize_lean_syntax("(h₁ : (∑ k in Finset.range 98, u k.succ) = 137) ∧ ∏ i in s, f i = 1"),
            "(h₁ : (∑ k ∈ Finset.range 98, u k.succ) = 137) ∧ ∏ i ∈ s, f i = 1",
        )
        self.assertEqual(DPPS.modernize_lean_syntax("∑ k ∈ s, f k"), "∑ k ∈ s, f k")  # already modern
        self.assertIn("∑ k ∈ Finset.range 98", DPPS.subgoal_proposition("∑ k in Finset.range 98, u k = 1"))
        declaration = DPPS._normalize_declaration(
            "∑ k in Finset.range 3, k = 3", 0, hypotheses=["(h : ∑ i in Finset.range 3, i = 3)"], context_binders="(n : ℕ)"
        )
        self.assertNotIn(" in ", declaration)
        # Lean 3 rewrites become Lean 4 rewrites; bracketed ones are untouched.
        self.assertEqual(DPPS._clean_action("rw ← h₀ at h₁"), "rw [← h₀] at h₁")
        self.assertEqual(DPPS._clean_action("rw h"), "rw [h]")
        self.assertEqual(DPPS._clean_action("rw [h] at h2"), "rw [h] at h2")
        self.assertEqual(DPPS._clean_action("nth_rewrite 2 [h]"), "nth_rewrite 2 [h]")
        self.assertEqual(DPPS._clean_action("rwa Nat.add_comm"), "rwa [Nat.add_comm]")
        # `have h : P := by` with nothing after it is cut off.
        self.assertTrue(DPPS._is_incomplete_tactic("have h : 0 < x := by"))
        self.assertFalse(DPPS._is_incomplete_tactic("exact Nat.lt_by"))

    def test_subgoal_checks_carry_the_problem_preamble(self):
        pkg = package(imports=("ProofBench.Mathlib_Problems.Combinatorics.Thing",))
        pkg.prelude = "open Finset\n\nnamespace Demo\ndef IsSigning (n : ℕ) : Prop := n = n\nend Demo"
        pkg.context_binders = "(n : ℕ)"
        code = DPPS.SubprocessLeanExecutor(workspace_dir=".")._build_code(pkg, ("simp",))
        self.assertLess(code.index("import ProofBench"), code.index("namespace Demo"))
        self.assertLess(code.index("end Demo"), code.index("theorem qedai_dpps_subgoal_0"))
        self.assertIn("set_option autoImplicit false in\ntheorem qedai_dpps_subgoal_0", code)
        self.assertTrue(code.rstrip().endswith(":= by\n  simp"))
        # Project modules pull Mathlib in transitively, so the closers still apply.
        search = DPPS.DistributedParallelProofSearch(None, lean_executor=SimpleNamespace())
        state = SimpleNamespace(goals=("a b : ℕ\nh : a ≤ b", "⊢ a + 0 ≤ b"))
        actions = asyncio.run(search._ground_actions(pkg, state, [], [], False, None))
        self.assertIn("omega", actions)
        bare = package(imports=("Init",))
        actions = asyncio.run(search._ground_actions(bare, state, [], [], False, None))
        self.assertNotIn("omega", actions)

    def test_try_this_parsing(self):
        # The real REPL output (Lean 4.30 / Mathlib, probed locally): the term is on
        # the next line and tagged with its origin.
        real = "qedai_repl.lean:4:2: info: Try this:\n  [apply] exact Nat.le_add_right_of_le h\nqedai_repl.lean:3:44: warning: unused variable `ht`"
        self.assertEqual(DPPS._parse_try_this(real), "exact Nat.le_add_right_of_le h")
        self.assertEqual(
            DPPS._parse_try_this("x.lean:4:2: info: Try this:\n  [apply] exact Nat.add_comm a b\n"),
            "exact Nat.add_comm a b",
        )
        self.assertIsNone(DPPS._parse_try_this("x.lean:4:2: info: Try this:\n\nx.lean:9:0: error: other"))
        output = "qedai_repl.lean:4:2: info: Try this: exact Real.log_pos (by exact_mod_cast hx)\nqedai_repl.lean:3:44: warning: unused variable `ht`"
        self.assertEqual(DPPS._parse_try_this(output), "exact Real.log_pos (by exact_mod_cast hx)")
        multi = "x.lean:4:2: info: Try this: exact le_trans\n    (Nat.le_add_right a 0)\n    h\n\nx.lean:9:0: error: other"
        self.assertEqual(DPPS._parse_try_this(multi), "exact le_trans (Nat.le_add_right a 0) h")
        self.assertIsNone(DPPS._parse_try_this("x.lean:4:2: error: `exact?` could not close the goal."))

    def test_grounding_puts_model_proposals_first_and_drops_bare_keywords(self):
        formalizer = FakeFormalizer("nlinarith [sq_nonneg (a - b)]\nnorm_num\nexact?\nrw")
        search = DPPS.DistributedParallelProofSearch(formalizer, lean_executor=SimpleNamespace())
        pkg = package(tactics=["exact", "apply", "rw", "induction", "ring", "linarith"], lemmas=[{"id": "Nat.add_zero", "statement": "n + 0 = n"}])
        state = SimpleNamespace(goals=("a b : ℕ\nh : a ≤ b", "⊢ a + 0 ≤ b"))
        actions = asyncio.run(search._ground_actions(pkg, state, [], [], False, None))
        self.assertEqual(actions[:2], ["nlinarith [sq_nonneg (a - b)]", "norm_num"])
        for bare in ("exact", "apply", "rw", "induction", "exact?"):
            self.assertNotIn(bare, actions)
        for closer in ("omega", "linarith", "simp_all"):
            self.assertIn(closer, actions)
        for gated in ("field_simp", "ring", "positivity", "tauto"):  # no `/`, no `=`, not `0 < _`, no connective
            self.assertNotIn(gated, actions)
        self.assertIn("exact Nat.add_zero", actions)
        self.assertIn("rw [Nat.add_zero]", actions)
        self.assertNotIn("simpa using Nat.add_zero", actions)  # 0 of 448 in run 11881
        self.assertLessEqual(len(actions), 32)

    def test_grounding_can_skip_the_model_for_low_ranked_states(self):
        formalizer = FakeFormalizer("omega")
        search = DPPS.DistributedParallelProofSearch(formalizer, lean_executor=SimpleNamespace())
        state = SimpleNamespace(goals=("⊢ True",))
        asyncio.run(search._ground_actions(package(), state, [], [], False, None, ask_llm=False))
        self.assertEqual(formalizer.calls, 0)


class ScriptedExecutor:
    """Closes on `omega`; `norm_num` and `push_cast` succeed without changing the goal."""

    def __init__(self):
        self.calls = []

    async def preflight(self, package):
        return await self.execute(package, ())

    async def execute(self, package, actions):
        actions = tuple(actions)
        self.calls.append(actions)
        root = DPPS.LeanExecutionResult(True, False, ("⊢ a + 0 ≤ b",), "root", [], "unsolved goals", 0.01)
        if not actions:
            return root
        last = actions[-1]
        if last == "omega":
            return DPPS.LeanExecutionResult(True, True, (), "closed", [], "", 0.01)
        if last in ("norm_num", "push_cast"):
            return root
        if last == "simp":
            return DPPS.LeanExecutionResult(True, False, ("⊢ a ≤ b",), "simplified", [], "unsolved goals", 0.01)
        error = DPPS.StructuredLeanError("failed_tactic", f"Tactic `{last}` failed", last)
        return DPPS.LeanExecutionResult(False, False, (), "rejected", [error], "error: tactic failed", 0.01)


class TestOutcomeTelemetry(unittest.TestCase):
    def test_search_reports_closed_progress_unchanged_and_failures_per_tactic(self):
        executor = ScriptedExecutor()
        search = DPPS.DistributedParallelProofSearch(None, lean_executor=executor, num_candidates=1, beam_size=4, iteration_limit=4)
        result = asyncio.run(search.search_proofs([package()]))
        self.assertTrue(result.success)
        outcomes = result.action_outcomes
        self.assertEqual(outcomes.get("omega|closed"), 1)
        self.assertGreaterEqual(outcomes.get("norm_num|unchanged", 0) + outcomes.get("simp|progress", 0), 1)
        self.assertTrue(any(key.endswith("|failed_tactic") for key in outcomes), outcomes)
        tried = sum(outcomes.values())
        # one note per Lean check, except the preflight and the clean reconstruction
        self.assertLessEqual(tried, result.total_verification_calls - 2)  # results after the closing one are not processed
        self.assertGreaterEqual(tried, 3)

    def test_exact_oracle_suggestion_is_verified_as_a_plain_action(self):
        suggestion = "exact le_of_eq_of_le (Nat.add_zero a) h"

        class OracleExecutor(ScriptedExecutor):
            async def execute(self, package, actions):
                actions = tuple(actions)
                if actions and actions[-1] == "exact?":
                    self.calls.append(actions)
                    return DPPS.LeanExecutionResult(
                        True, True, (), "closed", [],
                        f"qedai_repl.lean:4:2: info: Try this: {suggestion}", 0.01,
                    )
                if actions and actions[-1] == suggestion:
                    self.calls.append(actions)
                    return DPPS.LeanExecutionResult(True, True, (), "closed", [], "", 0.01)
                if actions and actions[-1] == "omega":  # only the oracle's term closes this goal
                    self.calls.append(actions)
                    error = DPPS.StructuredLeanError("failed_tactic", "omega could not prove the goal", "omega")
                    return DPPS.LeanExecutionResult(False, False, (), "rejected", [error], "error: omega", 0.01)
                return await super().execute(package, actions)

        executor = OracleExecutor()
        search = DPPS.DistributedParallelProofSearch(None, lean_executor=executor, num_candidates=1, beam_size=4, iteration_limit=4)
        result = asyncio.run(search.search_proofs([package()]))
        self.assertTrue(result.success)
        self.assertEqual(result.action_outcomes.get("exact?|hit"), 1)
        proofs = result.subgoal_proofs[0]
        self.assertEqual(proofs[0].tactics, [suggestion])
        self.assertFalse(any("exact?" in tactic for proof in proofs for tactic in proof.tactics))

    def test_oracle_is_skipped_without_mathlib_and_counts_as_a_miss_otherwise(self):
        executor = ScriptedExecutor()  # `exact?` fails like any unknown tactic
        search = DPPS.DistributedParallelProofSearch(None, lean_executor=executor, num_candidates=1, beam_size=4, iteration_limit=4)
        result = asyncio.run(search.search_proofs([package()]))
        self.assertEqual(result.action_outcomes.get("exact?|miss"), 1)
        executor = ScriptedExecutor()
        search = DPPS.DistributedParallelProofSearch(None, lean_executor=executor, num_candidates=1, beam_size=4, iteration_limit=4)
        result = asyncio.run(search.search_proofs([package(imports=())]))
        self.assertFalse(any(key.startswith("exact?|") for key in result.action_outcomes))

    def test_oracle_timeout_is_labelled_and_disables_further_probes(self):
        class TimingOutOracle(ScriptedExecutor):
            async def execute(self, package, actions):
                actions = tuple(actions)
                self.calls.append(actions)
                if actions and actions[-1] == "exact?":
                    error = DPPS.StructuredLeanError("timeout", "Lean REPL check timed out after 300s", "exact?")
                    return DPPS.LeanExecutionResult(False, False, (), "", [error], "timed out", 0.01, timed_out=True)
                depth = len(actions)
                return DPPS.LeanExecutionResult(True, False, (f"⊢ a + {depth} ≤ b",), f"state{depth}", [], "unsolved goals", 0.01)

        executor = TimingOutOracle()
        search = DPPS.DistributedParallelProofSearch(None, lean_executor=executor, num_candidates=1, beam_size=4, iteration_limit=6)
        pkg = package()
        pkg.compute_budget = 40.0
        result = asyncio.run(search.search_proofs([pkg]))
        probes = [call for call in executor.calls if call and call[-1] == "exact?"]
        self.assertEqual(len(probes), 1)  # the search went on for several rounds without probing again
        self.assertEqual(result.action_outcomes.get("exact?|timeout"), 1)
        self.assertFalse(any(key in ("exact?|hit", "exact?|miss") for key in result.action_outcomes))
        self.assertGreater(max(len(call) for call in executor.calls), 2)

    def test_preflight_rejections_carry_message_and_theorem_line(self):
        class RejectingExecutor(ScriptedExecutor):
            async def preflight(self, package):
                error = DPPS.StructuredLeanError(
                    "unknown_identifier",
                    "qedai_repl.lean:3:10: error: unknown identifier 'foo'\nmore",
                    "",
                )
                return DPPS.LeanExecutionResult(False, False, (), "", [error], "error", 0.01)

        search = DPPS.DistributedParallelProofSearch(None, lean_executor=RejectingExecutor(), num_candidates=1)
        result = asyncio.run(search.search_proofs([package()]))
        message, header = result.preflight_rejections[0]
        self.assertEqual(message, "unknown identifier 'foo'")
        self.assertTrue(header.startswith("theorem qedai_dpps_subgoal_0"), header)
        self.assertIn("a + 0 ≤ b", header)
        self.assertEqual(result.action_outcomes.get("<preflight>|formalization_error"), 1)

    def test_budget_is_spread_over_rounds(self):
        class NeverCloses(ScriptedExecutor):
            async def execute(self, package, actions):
                actions = tuple(actions)
                self.calls.append(actions)
                depth = len(actions)
                return DPPS.LeanExecutionResult(True, False, (f"⊢ goal {depth}",), f"state{depth}", [], "unsolved goals", 0.01)

        executor = NeverCloses()
        search = DPPS.DistributedParallelProofSearch(None, lean_executor=executor, num_candidates=1, beam_size=4, iteration_limit=12)
        pkg = package()
        pkg.compute_budget = 24.0
        asyncio.run(search.search_proofs([pkg]))
        depths = {len(call) for call in executor.calls}
        self.assertGreaterEqual(max(depths), 3, depths)  # not one wide round
        self.assertLessEqual(len(executor.calls), 24)


if __name__ == "__main__":
    unittest.main()
