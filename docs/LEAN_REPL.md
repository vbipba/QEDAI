# Persistent Lean checker (REPL)

## Why

Every miniF2F statement starts with `import Mathlib`. A fresh
`lake env lean file.lean` re-imports Mathlib on each call, which was measured
at 18 s warm (2 min 47 s cold) per check on the HPC and 77 s warm on a
Windows laptop. The whole-proof prover tolerates that (2 to 12 checks per
problem). The search pipeline does not: the standard budget allows 96 DPPS
checks per subgoal, 128 convergence checks and 20 SERA checks, and DPPS runs
up to 8 of them concurrently. In the Qwen3-only run every problem hit its
30-minute limit without a verdict, while the model server answered only about
7 requests per problem: the pipeline was waiting on Lean.

## What changes

With `QEDAI_LEAN_REPL_BIN` set, DPPS and convergence matching send their
checks to a small pool of persistent `repl` processes
(`backend/src/verifier/lean_repl.py`, from leanprover-community/repl):

1. A candidate's `import` lines are sent once per process and the returned
   environment id is cached.
2. The rest of the candidate is checked against that environment, which
   takes about a second instead of tens of seconds.
3. The REPL's JSON messages are rendered back into Lean command-line text
   (`qedai_repl.lean:LINE:COL: error: ...`), so the existing parsers and
   acceptance rules in `SubprocessLeanExecutor` and
   `SubprocessAssemblyVerifier` are reused unchanged. `ReplLeanExecutor` and
   `ReplAssemblyVerifier` only replace the transport.

A check that exceeds its timeout kills that REPL process (a running Lean
command cannot be cancelled) and the pool starts a replacement on the next
check. A process that exits is retried once with a fresh process, then the
failure is reported as an `infrastructure_error`. Processes are recycled after
`QEDAI_LEAN_REPL_MAX_COMMANDS` checks to bound memory growth (each process
holds about 6 GB after importing Mathlib).

Final verification is unchanged: `LeanVerifier` still compiles the complete,
unmodified source in a fresh process, and the benchmark re-verifies every
pass independently. The REPL only speeds up the search.

## Building the REPL

The REPL release tag must match the project's `lean-toolchain`
(`leanprover/lean4:v4.30.0-rc2`):

```bash
git clone --branch v4.30.0-rc2 --depth 1 https://github.com/leanprover-community/repl.git lean-repl
cd lean-repl && lake build
# binary: lean-repl/.lake/build/bin/repl
```

Check it from the QEDAI project directory (so `lake env` resolves Mathlib):

```bash
printf '{"cmd": "import Mathlib"}\n\n{"cmd": "example (a b : Nat) : a + b = b + a := by omega", "env": 0}\n\n' \
  | lake env /path/to/lean-repl/.lake/build/bin/repl
```

The first reply is `{"env": 0}` after Mathlib loads; the second is
`{"env": 1}` with no messages, within seconds.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `QEDAI_LEAN_REPL_BIN` | empty (fresh process per check) | Path to the built `repl` binary |
| `QEDAI_LEAN_REPL_POOL` | 2 | REPL processes per QEDAI instance (per benchmark worker) |
| `QEDAI_LEAN_REPL_MAX_COMMANDS` | 200 | Checks before a process is recycled |
| `QEDAI_DPPS_COMPUTE_BUDGET` | 600 | Lean checks DPPS may spend per problem, split by PGTM over the subgoals. Raise to ~3000 with the REPL: at about a second per check that is still well inside a one-hour problem budget |
| `QEDAI_LEAN_TIMEOUT` | 300 | Per-check timeout, as before |

Memory: budget about 6 GB per process, so `workers x pool` processes.

## Tests

`tests/test_lean_repl.py` exercises the pool, the executor and the verifier
against `tests/fake_lean_repl.py`, a stand-in that speaks the REPL protocol.
With `QEDAI_LEAN_REPL_BIN` set and `lake` on `PATH`, `TestRealRepl` also runs
three checks through the real REPL and asserts that Mathlib is imported once
and the later checks are fast.
