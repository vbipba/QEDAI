"""Tests for the persistent Lean REPL checker used by DPPS and convergence."""

import asyncio
import os
import shutil
import sys
import time
import unittest
from pathlib import Path

from backend.src.steps import convergence_matcher as CONVERGENCE
from backend.src.steps import dpps as DPPS
from backend.src.verifier.lean_repl import LeanReplPool, render_messages, split_header


ROOT = Path(__file__).resolve().parents[1]
FAKE_REPL = [sys.executable, "-u", str(ROOT / "tests" / "fake_lean_repl.py")]

HEADER = "import Mathlib\nimport Aesop\n"
THEOREM = "theorem demo (a b : Nat) : a + b = b + a := by\n"


def run(coro):
    return asyncio.run(coro)


async def with_pool(fn, **kwargs):
    pool = LeanReplPool(FAKE_REPL, workspace_dir=str(ROOT), **kwargs)
    try:
        return await fn(pool)
    finally:
        await pool.close()


def package(statement="a + b = b + a"):
    return DPPS.SubgoalPackage(
        subgoal_id=0,
        natural_language_statement="commutativity",
        formal_statement=f"theorem demo (a b : Nat) : {statement}",
        hypotheses=[],
        dependencies=[],
        imports=["Mathlib", "Aesop"],
        lemmas=[],
        tactics=[],
        compute_budget=10.0,
        priority_score=1.0,
        gap_flag=False,
    )


class TestHelpers(unittest.TestCase):
    def test_split_header_keeps_only_imports_and_reports_offset(self):
        header, body, offset = split_header("import Mathlib\n\nimport Aesop\n\nopen Nat\n\ntheorem t : True := by\n  trivial\n")
        self.assertEqual(header, "import Aesop\nimport Mathlib")
        self.assertEqual(body, "open Nat\n\ntheorem t : True := by\n  trivial")
        self.assertEqual(offset, 4)

    def test_header_is_canonical_across_subgoals(self):
        # PGTM adds Mathlib submodules per subgoal; they must not create new
        # cache keys when `import Mathlib` already loads them.
        a, _, _ = split_header("import Mathlib\nimport Mathlib.Data.Nat.Basic\nimport Aesop\nexample : True := trivial")
        b, _, _ = split_header("import Aesop\nimport Mathlib\nimport Mathlib.Algebra.Group.Basic\nimport Mathlib\nexample : True := trivial")
        self.assertEqual(a, b)
        self.assertEqual(a, "import Aesop\nimport Mathlib")
        c, _, _ = split_header("import Mathlib.Data.Nat.Basic\nimport Mathlib.Tactic\nexample : True := trivial")
        self.assertEqual(c, "import Mathlib.Data.Nat.Basic\nimport Mathlib.Tactic")
        header, body, offset = split_header("example : True := by trivial")
        self.assertEqual((header, offset), ("", 0))
        self.assertEqual(body, "example : True := by trivial")

    def test_messages_render_like_the_lean_cli(self):
        returncode, text = render_messages(
            [
                {"severity": "warning", "pos": {"line": 1, "column": 0}, "data": "unused variable"},
                {"severity": "error", "pos": {"line": 2, "column": 4}, "data": "unsolved goals\n⊢ True"},
            ],
            line_offset=3,
        )
        self.assertEqual(returncode, 1)
        self.assertEqual(
            text,
            "qedai_repl.lean:4:0: warning: unused variable\n"
            "qedai_repl.lean:5:4: error: unsolved goals\n⊢ True",
        )
        self.assertEqual(render_messages([])[0], 0)


class TestPoolWithFakeRepl(unittest.TestCase):
    def test_header_is_imported_once_per_process(self):
        async def scenario(pool):
            first = await pool.check(HEADER + THEOREM + "  omega", timeout=5)
            second = await pool.check(HEADER + THEOREM + "  simp", timeout=5)
            return first, second, dict(pool.stats)

        first, second, stats = run(with_pool(scenario, size=1))
        self.assertEqual((first.returncode, first.output, first.timed_out), (0, "", False))
        self.assertEqual(second.returncode, 0)
        self.assertEqual(stats["header_commands"], 1)
        self.assertEqual(stats["checks"], 2)

    def test_processes_keep_their_header_environment(self):
        other = "import Mathlib.Data.Nat.Basic\n"

        async def scenario(pool):
            for _ in range(2):
                await pool.check(HEADER + THEOREM + "  omega", timeout=5)
                await pool.check(other + THEOREM + "  omega", timeout=5)
            return dict(pool.stats), len(pool._all)

        stats, processes = run(with_pool(scenario, size=2))
        self.assertLessEqual(processes, 2)
        self.assertEqual(stats["header_commands"], 2)  # one import per header, not per check

    def test_unsolved_goals_are_parsed_by_dpps_and_convergence(self):
        async def scenario(pool):
            return await pool.check(HEADER + THEOREM + "  skip", timeout=5)

        check = run(with_pool(scenario))
        self.assertEqual(check.returncode, 1)
        self.assertTrue(check.output.startswith("qedai_repl.lean:3:50: error: unsolved goals"))
        errors = DPPS._parse_lean_errors(check.output, "skip")
        self.assertEqual([error.category for error in errors], ["unsolved_goals"])
        self.assertEqual(DPPS._extract_goals(check.output), ("a b : ℕ", "⊢ a + b = b + a"))
        self.assertEqual(CONVERGENCE._classify_lean_output(check.output), ["unsolved_goals"])
        self.assertEqual(CONVERGENCE._count_unsolved_goals(check.output), 1)
        self.assertNotIn("unsolved goals", CONVERGENCE._canonical_state_material(check.output))

    def test_errors_and_warnings_keep_lean_cli_semantics(self):
        async def scenario(pool):
            failed = await pool.check(HEADER + THEOREM + "  rfl", timeout=5)
            noisy = await pool.check(HEADER + THEOREM + "  noisy", timeout=5)
            return failed, noisy

        failed, noisy = run(with_pool(scenario))
        self.assertEqual(failed.returncode, 1)
        self.assertIn("failed_tactic", CONVERGENCE._classify_lean_output(failed.output))
        self.assertEqual(noisy.returncode, 0)  # warnings do not fail a check
        self.assertIn("warning:", noisy.output)
        self.assertEqual(DPPS._parse_lean_errors(noisy.output), [])

    def test_timeout_discards_the_process_and_recovers(self):
        async def scenario(pool):
            slow = await pool.check(HEADER + THEOREM + "  sleep_forever", timeout=0.5)
            started = time.perf_counter()
            after = await pool.check(HEADER + THEOREM + "  omega", timeout=5)
            return slow, after, time.perf_counter() - started, dict(pool.stats)

        slow, after, elapsed, stats = run(with_pool(scenario, size=1))
        self.assertTrue(slow.timed_out)
        self.assertEqual(slow.returncode, -1)
        self.assertIn("timed out", slow.output)
        self.assertEqual(after.returncode, 0)
        self.assertLess(elapsed, 5)  # the hung process was killed, not awaited
        self.assertEqual(stats["timeouts"], 1)
        self.assertEqual(stats["header_commands"], 2)  # re-imported in the replacement

    def test_crash_is_retried_once_then_reported(self):
        async def scenario(pool):
            crashed = await pool.check(HEADER + THEOREM + "  crash_now", timeout=5)
            after = await pool.check(HEADER + THEOREM + "  omega", timeout=5)
            return crashed, after, dict(pool.stats)

        crashed, after, stats = run(with_pool(scenario, size=1))
        self.assertEqual(crashed.returncode, 1)
        self.assertIn("exited unexpectedly", crashed.output)
        self.assertIn("fake panic", crashed.output)
        self.assertEqual(stats["crashes"], 2)
        self.assertEqual(after.returncode, 0)
        errors = DPPS._parse_lean_errors(crashed.output)
        self.assertEqual([error.category for error in errors], ["infrastructure_error"])

    def test_reply_lines_longer_than_64_kib_are_read(self):
        async def scenario(pool):
            return await pool.check(HEADER + THEOREM + "  huge_output", timeout=5), dict(pool.stats)

        check, stats = run(with_pool(scenario, size=1))
        self.assertEqual(check.returncode, 0)
        self.assertGreater(len(check.output), 200_000)
        self.assertEqual(stats["crashes"], 0)

    def test_reply_over_the_line_limit_is_an_error_not_an_exception(self):
        from backend.src.verifier import lean_repl

        async def scenario(pool):
            long = await pool.check(HEADER + THEOREM + "  huge_output", timeout=5)
            after = await pool.check(HEADER + THEOREM + "  omega", timeout=5)
            return long, after, dict(pool.stats)

        saved = lean_repl.REPL_LINE_LIMIT
        lean_repl.REPL_LINE_LIMIT = 4096
        try:
            long, after, stats = run(with_pool(scenario, size=1))
        finally:
            lean_repl.REPL_LINE_LIMIT = saved
        self.assertEqual(long.returncode, 1)
        self.assertIn("longer than 4096 bytes", long.output)
        self.assertEqual(stats["crashes"], 1)  # not retried: a fresh process prints the same line
        self.assertEqual(after.returncode, 0)  # the out-of-step process was replaced
        errors = DPPS._parse_lean_errors(long.output)
        self.assertEqual([error.category for error in errors], ["infrastructure_error"])

    def test_process_is_recycled_after_max_commands(self):
        async def scenario(pool):
            for _ in range(5):
                await pool.check(HEADER + THEOREM + "  omega", timeout=5)
            return dict(pool.stats), len(pool._all)

        stats, alive = run(with_pool(scenario, size=1, max_commands=2))
        self.assertGreaterEqual(stats["restarts"], 1)
        self.assertLessEqual(alive, 1)

    def test_dpps_executor_and_assembly_verifier_use_the_pool(self):
        async def scenario(pool):
            executor = DPPS.ReplLeanExecutor(pool, timeout_seconds=5, workspace_dir=str(ROOT))
            closed = await executor.execute(package(), ["omega"])
            open_state = await executor.preflight(package())
            rejected = await executor.execute(package(), ["exact unknown_lemma"])
            verifier = CONVERGENCE.ReplAssemblyVerifier(pool, timeout_seconds=5, workspace_dir=str(ROOT))
            prefix = await verifier.verify(HEADER + THEOREM + "  skip", require_closed=False)
            strict = await verifier.verify(HEADER + THEOREM + "  skip", require_closed=True)
            full = await verifier.verify(HEADER + THEOREM + "  omega", require_closed=True)
            return closed, open_state, rejected, prefix, strict, full, dict(pool.stats)

        closed, open_state, rejected, prefix, strict, full, stats = run(with_pool(scenario))
        self.assertTrue(closed.accepted and closed.closed)
        self.assertTrue(open_state.accepted and not open_state.closed)
        self.assertEqual(open_state.goals, ("a b : ℕ", "⊢ a + b = b + a"))
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.errors[0].category, "unknown_identifier")
        self.assertTrue(prefix.accepted and not prefix.closed)
        self.assertEqual(prefix.unresolved_goals, 1)
        self.assertFalse(strict.accepted)
        self.assertTrue(full.accepted and full.closed)
        self.assertEqual(stats["header_commands"], 1)
        self.assertFalse(list((ROOT / ".dpps_tmp").glob("qedai_dpps_*.lean")) if (ROOT / ".dpps_tmp").exists() else [])


@unittest.skipUnless(
    os.getenv("QEDAI_LEAN_REPL_BIN") and shutil.which("lake"),
    "Set QEDAI_LEAN_REPL_BIN to a built leanprover-community/repl binary to run against real Lean",
)
class TestRealRepl(unittest.TestCase):
    def test_mathlib_is_imported_once_and_checks_are_fast(self):
        async def scenario():
            pool = LeanReplPool.from_binary(os.environ["QEDAI_LEAN_REPL_BIN"], workspace_dir=str(ROOT), size=1)
            try:
                first = await pool.check("import Mathlib\n\n" + THEOREM + "  omega", timeout=600)
                started = time.perf_counter()
                second = await pool.check("import Mathlib\n\n" + THEOREM + "  skip", timeout=120)
                third = await pool.check("import Mathlib\n\n" + THEOREM + "  rfl", timeout=120)
                return first, second, third, time.perf_counter() - started, dict(pool.stats)
            finally:
                await pool.close()

        first, second, third, elapsed, stats = run(scenario())
        self.assertEqual((first.returncode, first.output), (0, ""), first.output)
        self.assertEqual(DPPS._extract_goals(second.output), ("a b : ℕ", "⊢ a + b = b + a"), second.output)
        self.assertEqual(CONVERGENCE._classify_lean_output(third.output), ["failed_tactic"], third.output)
        self.assertEqual(stats["header_commands"], 1)
        self.assertLess(elapsed, 60, f"two REPL checks took {elapsed:.1f}s")


if __name__ == "__main__":
    unittest.main()
