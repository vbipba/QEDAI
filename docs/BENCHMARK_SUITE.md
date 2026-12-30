# Lean benchmark suite

QEDAI runs five families of Lean 4 benchmarks with one runner
(`python -m benchmarks.proofbench --benchmark ...`).  Every target is a theorem
whose proof is `sorry`; the model sees the trusted source up to the target's
`:= by` plus an informal statement, never a solution field, proof sketch or
another target's proof.  A pass needs the exact statement, an unchanged
preamble (definitions, instances, variables, notation, imports), a clean Lean
check inside the benchmark's own project and `#print axioms` within the
problem's permitted axioms.

| Benchmark | Source (pinned) | Targets | Lean project / toolchain |
|---|---|---|---|
| ProofBench (`proofbench`) | the user's fork, `~/ProofBench` | 116 (P070 has sorry'd auxiliary theorems in its preamble) | ProofBench, 4.34.1 |
| ArXivLean (`arxivlean`) | `MathArena/arxivlean-{0326,0626,0926}` at the revisions in `benchmarks/proofbench/adapters.py` | 41 + 46 theorems; 53 conjectures × {prove, disprove} = 106 | ProofBench's Mathlib, 4.34.1 (the 09/2026 release targets 4.34.1) |
| Lean Eval (`lean-eval`) | `leanprover/lean-eval` @ `8955681` | v1 set: 107 single-theorem problems (21 multi-hole problems skipped) | lean-eval, 4.36.0-rc2 |
| Formal Conjectures (`formal-conjectures`) | `google-deepmind/formal-conjectures` @ `e028240` | FC100SolvedSet1 93, SolvedSet2 86, OpenSet1 81, OpenSet2 100 (answer-value problems skipped) | formal-conjectures, 4.33.1 |

Not runnable: **FormalProofBench** keeps its problems private (arXiv
2603.26996; evaluation only through its authors' leaderboard).  No benchmark
named **LeanOpenProblems** could be found; Formal Conjectures is the public
collection of open problems in Lean.

## How each benchmark becomes targets

- **Lean Eval.** `manifests/problems/<id>.toml` names the module and the holes;
  the frozen `manifests/sets/v1.toml` selects the problems.  Only problems with
  one theorem hole are targets (definition and multi-hole problems need a
  construction).  Axioms come from `generated/<id>/config.json`.  The official
  leaderboard scores with Lean's comparator in a sandbox; QEDAI checks the same
  statement with the kernel and `#print axioms`, which accepts the same proofs
  but is not the official harness.  The title and the statement's docstring are
  the informal statement; `informal_solution` is never shown.
- **ArXivLean.** 03/2026 and 06/2026 rows are one theorem each (Mathlib is
  imported).  09/2026 rows define `arxivleanConjecture : Prop`; each becomes
  `theorem arxivlean_conjecture_holds : arxivleanConjecture` and
  `theorem arxivlean_conjecture_fails : ¬ arxivleanConjecture`, sharing a group
  key, and the report also counts problems solved by either.  The preamble
  guard stops a proof from redefining the conjecture.
- **Formal Conjectures.** The subset files list declaration names; the
  declaration's file is converted for plain Lean (module header and
  `public import` dropped, `@[expose] public section` kept), and every other
  theorem proved with `sorry`, `admit` or `native_decide` leaves the preamble
  with its docstring and attributes.  Problems asking for a value
  (`def foo.answer := sorry`) are skipped.  The category attribute
  (`research open`, `research solved`, `textbook`, `test`, `API`) is the
  problem's group in the report.

Removing declarations can only make a statement fail to elaborate, never let an
invalid proof pass: the result is still checked by Lean, the forbidden-token
guard and `#print axioms`.

## On the cluster

```bash
cd ~/QEDAI && git pull
nohup bash scripts/hpc/prepare_benchmarks.sh > /scratch/$USER/prepare-benchmarks.log 2>&1 &   # once
tail -5 /scratch/$USER/prepare-benchmarks.log
```

Check the statements before spending GPU time (here ten per benchmark):

```bash
for b in "formal-conjectures FC100SolvedSet1 $HOME/formal-conjectures" "lean-eval v1 $HOME/lean-eval" "arxivlean all $HOME/ProofBench"; do
  set -- $b; v=$(sed -E 's/.*:v?//' $3/lean-toolchain)
  QEDAI_LEAN_REPL_BIN=/scratch/$USER/lean-repl-$v/.lake/build/bin/repl PATH="$HOME/.elan/bin:$PATH" \
    /scratch/$USER/envs/qedai/bin/python -m benchmarks.proofbench --benchmark $1 --subset $2 --root $3 \
    --dry-run --validate-lean --validate-statements --limit 10 --output-dir /scratch/$USER/dryrun-$1
done
```

Run one benchmark, or queue the whole suite one run after another:

```bash
BENCHMARK=lean-eval sbatch scripts/hpc/run_portfolio.sbatch
DRY=1 bash scripts/hpc/submit_suite.sh          # plan and worst-case hours
AFTER=11889 bash scripts/hpc/submit_suite.sh    # start when job 11889 has finished
bash scripts/hpc/status.sh                      # progress of every run
```

`submit_suite.sh` runs every benchmark with the Goedel + Kimina + Qwen
portfolio (four GPUs) and then with GLM + Goedel + Kimina (whole node), 30
minutes per problem.  Lower `PROBLEM_TIMEOUT`, raise `WORKERS`, or narrow
`RUNS` / `CONFIGS` to shorten it.

## Caveats

- Statement conversion for Formal Conjectures and Lean Eval was checked
  against the repositories' text and the loaders' own guards; whether every
  statement elaborates is only known after `--validate-statements` on the
  cluster, where the projects are built.
- Lean Eval problems that import Tau Ceti need its cache
  (`scripts/fetch_dependency_caches.sh` in lean-eval); the preparation script
  restores it but does not export its environment to the job.
- ArXivLean 03/2026 and 06/2026 were written for earlier Lean versions;
  statements that no longer elaborate under 4.34.1 fail validation and should
  be reported separately rather than counted as unsolved.
