# Running QEDAI on ProofBench

ProofBench (published as LPBench) is a Lean 4 project of research-level
combinatorics problems: `ProofBench/PROBLEMS/Pxxx/Pxxx.lean` holds the target
theorem `Pxxx` ending in `sorry`, preceded by the definitions it needs; open
problems also carry `_LB`, `_UB` and `_DISPROVE` companion files; metadata is
in `ProofBench/DATABASE/Database.json`.  The runner lives in
`benchmarks/proofbench/`.

## Why it runs inside the ProofBench project

ProofBench pins its own toolchain (`lean-toolchain`, currently v4.34.1), its
own Mathlib commit and the Matroid fork.  QEDAI's Lean checks (`lake env lean`,
the REPL pool, the final verifier) all run in the current working directory, so
the runner changes into the ProofBench checkout before it builds the
orchestrator.  Three things must agree, and the runner refuses to start until
they do:

1. the project's `lean-toolchain`;
2. the Lean that `lake env lean --version` reports there (run `lake build`
   once; `lake exe cache get` first to download Mathlib's oleans);
3. the toolchain of the REPL binary in `QEDAI_LEAN_REPL_BIN`, read from the
   `lean-toolchain` file of the repository it was built in.

QEDAI's own project is a different toolchain (v4.30.0-rc2), so a ProofBench
run needs a second REPL build: clone `leanprover-community/repl` at the
ProofBench tag and `lake build` it.

## What a pass requires

- the pipeline reports success and the proof's root declaration matches the
  reference exactly (statement guard, as for miniF2F);
- the preamble's non-theorem commands (definitions, structures, instances,
  `variable`s, notation, imports) are unchanged; helper lemmas may be added
  (preamble guard).  `--extra-imports Mathlib` adds `import Mathlib` to every
  target's trusted header first, as ProofBench's rules allow (Mathlib proper
  and `ProofBench.Mathlib_Problems.*`; `ProofBench.Mathlib` is refused).  The
  files' own narrow imports lack `linarith`, `norm_num`, `positivity`, ...;
  the setting is part of the manifest and cannot change on `--resume`;
- the proof compiles under the strict verifier inside the project;
- `#print axioms Pxxx` lists only the problem's permitted axioms (by default
  `propext`, `Classical.choice`, `Quot.sound`; `Database.json` can restrict
  this further).  `sorryAx` or any custom axiom fails the attempt.

What the benchmark process sees: the problem file cut at the target's proof
entry (imports, definitions, root declaration, `:= by`) plus the database's
informal statement summary.  It never sees the informal proof, the companion
files' proofs or the hidden `ProofBench/Mathlib` sources.  Files whose
preamble itself contains `sorry` (auxiliary targets, e.g. P070) are skipped
and listed in the manifest.

## Commands

Dry run (loads every problem, checks the toolchain, writes the manifest):

```bash
python -m benchmarks.proofbench --root ~/ProofBench --dry-run --validate-lean
```

Calibration set only, one worker, one hour per problem:

```bash
python -m benchmarks.proofbench --root ~/ProofBench --difficulty calibration \
    --workers 1 --problem-timeout 3600 --output-dir benchmark_results/proofbench/calibration-1
```

Resume after an interruption: add `--resume` with the same `--output-dir`.
Summaries: `scripts/component_report.py <output-dir>` works on these runs too.

Selection flags: `--ids P013,P014`, `--difficulty calibration,undergraduate`,
`--limit`, `--offset`, `--shuffle --seed`, `--num-shards/--shard-index`.

## HPC jobs

Job scripts live in `scripts/hpc/` and derive every path from `$USER`
(`/scratch/$USER/models`, `/scratch/$USER/envs`, `~/ProofBench`); override any
of them with an environment variable at submission.

| Script | GPUs | Models |
|---|---|---|
| `run_portfolio.sbatch` | 4 | Goedel-Prover-V2-32B and Kimina-Prover-72B as a prover portfolio, Qwen3-30B for planning and search |
| `run_glm.sbatch` | 6, whole node | GLM-4.6-FP8 for planning and search, Goedel and Kimina (FP8 at load) as provers |

```bash
cd ~/QEDAI && git pull
sbatch scripts/hpc/run_portfolio.sbatch                      # calibration problems
DIFFICULTY=research sbatch scripts/hpc/run_portfolio.sbatch  # another group
IDS=P013,P014 OUT=benchmark_results/proofbench/p013-p014 sbatch scripts/hpc/run_portfolio.sbatch
bash scripts/hpc/status.sh                                          # progress of every run
```

Before the first run, the problem modules must be built; the project's default
target builds only the library root:

```bash
cd ~/ProofBench && lake build $(for d in ProofBench/PROBLEMS/P*/; do p=$(basename $d); echo ProofBench.PROBLEMS.$p.$p; done)
```

The REPL must match the project toolchain.  `leanprover-community/repl` has no
tag for every Lean release; build the newest tag at or below the project's
version with the project's `lean-toolchain` copied in.

## Known limits of the first version

- Only the main `Pxxx.lean` targets are evaluated; `_LB`/`_UB`/`_DISPROVE`
  files are recorded as available variants but not yet attempted.
- Each distinct import set costs the REPL pool a cold load of the problem's
  modules; ProofBench problems import many different modules, so expect
  several minutes of Lean start-up per problem on top of the search.
- PGTM retrieval still indexes QEDAI's Mathlib lemma corpus, not the
  `ProofBench/Mathlib_Problems` statement library.

The other Lean benchmarks (Lean Eval, ArXivLean, Formal Conjectures) run through the same runner: see [BENCHMARK_SUITE.md](BENCHMARK_SUITE.md).

To measure what QEDAI adds over a model filling the `sorry` on its own (GLM, Goedel, Kimina), see [MODEL_VS_QEDAI.md](MODEL_VS_QEDAI.md).  Runs made before that change rejected every proof of a namespaced target in the axiom check; `scripts/recheck_axioms.py <run>` re-checks their saved proofs.
