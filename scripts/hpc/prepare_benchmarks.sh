#!/bin/bash
# One-time preparation of the Lean benchmarks besides ProofBench.
#   cd ~/QEDAI && nohup bash scripts/hpc/prepare_benchmarks.sh > /scratch/$USER/prepare-benchmarks.log 2>&1 &
#   tail -5 /scratch/$USER/prepare-benchmarks.log
# Idempotent: rerun it after a failure and it continues.
#
# - Formal Conjectures (Lean 4.33.1) and Lean Eval (Lean 4.36.0-rc2) are cloned
#   into ~ at the commits QEDAI's adapters were written against, their Mathlib
#   build caches are downloaded, and the modules the benchmark sets use are
#   built (the four FC100 subset modules; Lean Eval's v1 problem modules).
# - A REPL is built for each project's toolchain (scripts/hpc/build_repl.sh).
# - ArXivLean has no Lean project of its own: it runs in ~/ProofBench, which
#   has the same Lean 4.34.1 and Mathlib.  Its pinned dataset files are
#   downloaded by a dry run.

set -uo pipefail
SCRATCH=${SCRATCH_DIR:-/scratch/$USER}
QEDAI=${QEDAI_DIR:-$HOME/QEDAI}
PY=${PY:-$SCRATCH/envs/qedai/bin/python}
export PATH="$HOME/.elan/bin:$PATH"
FC_COMMIT=e028240a61822d970c933f4656f51da025cf200b
LEAN_EVAL_COMMIT=8955681b9914d7ebc7d286414843021b7d6c9de1

checkout() {  # url dir commit
  if [ ! -d "$2/.git" ]; then git clone -q "$1" "$2" || return 1; fi
  git -C "$2" fetch -q origin "$3" 2>/dev/null || git -C "$2" fetch -q origin
  git -C "$2" checkout -q "$3" && echo "$2 at $(git -C "$2" log -1 --format='%h %cs')"
}

step() { echo; echo "=== $(date '+%H:%M') $*"; }

step "Formal Conjectures"
checkout https://github.com/google-deepmind/formal-conjectures.git "$HOME/formal-conjectures" $FC_COMMIT || exit 1
(cd "$HOME/formal-conjectures" && lake exe cache get && lake build \
  FormalConjectures.Subsets.FC100SolvedSet1 FormalConjectures.Subsets.FC100SolvedSet2 \
  FormalConjectures.Subsets.FC100OpenSet1 FormalConjectures.Subsets.FC100OpenSet2) \
  || { echo "Formal Conjectures build FAILED"; exit 1; }
bash "$QEDAI/scripts/hpc/build_repl.sh" "$HOME/formal-conjectures" || exit 1

step "Lean Eval"
checkout https://github.com/leanprover/lean-eval.git "$HOME/lean-eval" $LEAN_EVAL_COMMIT || exit 1
cd "$HOME/lean-eval" || exit 1
lake exe cache get || { echo "Lean Eval cache FAILED"; exit 1; }
cache_env="$(bash scripts/fetch_dependency_caches.sh --restore .)" && eval "$cache_env" \
  || echo "warning: Tau Ceti cache not restored; the one problem importing it may fail"
MODULES=$(cd "$QEDAI" && "$PY" -m benchmarks.proofbench --benchmark lean-eval --root "$HOME/lean-eval" --subset v1 --list-modules 2>/dev/null)
[ -n "$MODULES" ] || { echo "could not list Lean Eval modules"; exit 1; }
lake build EvalTools $MODULES || { echo "Lean Eval build FAILED"; exit 1; }
bash "$QEDAI/scripts/hpc/build_repl.sh" "$HOME/lean-eval" || exit 1

step "ArXivLean data (pinned MathArena datasets)"
cd "$QEDAI" && "$PY" -m benchmarks.proofbench --benchmark arxivlean --root "$HOME/ProofBench" \
  --dry-run --skip-toolchain-check --output-dir "$SCRATCH/dryrun-arxivlean" 2>&1 | tail -1

step "done"
ls -d "$SCRATCH"/lean-repl-*/.lake/build/bin/repl
