#!/bin/bash
#SBATCH --job-name=qedai-compare
#SBATCH --partition=gpu64long
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --time=3-00:00:00
#SBATCH --output=/scratch/%u/qedai-compare-%j.log
#
# Model alone vs QEDAI + model on ProofBench or miniF2F (docs/MODEL_VS_QEDAI.md), one whole node:
#   GPU 0-3  GLM-4.6-FP8           (tensor parallel)
#   GPU 4    Goedel-Prover-V2-32B
#   GPU 5    Kimina-Prover-72B     (FP8 at load, as in run_glm.sbatch)
# Six arms run at the same time against these three servers:
#   alone-glm  alone-goedel  alone-kimina   QEDAI_PIPELINE_MODE=prover-only: the model alone
#                                           fills the `sorry`; Lean checks every candidate
#   qedai-glm  qedai-goedel  qedai-kimina   the full QEDAI pipeline with that model as its
#                                           prover; GLM is the planner / DPPS model in all three
# Both arms of a model draw the same SAMPLES first-round proofs with the same prompt,
# sampling settings and prover time budget.  Only the QEDAI arm then revises with Lean's
# errors (QEDAI_REVISIONS rounds) and runs the FALLBACK below.  The optional classic-glm
# arm has no prover at all: planner, PGTM, DPPS, completion, convergence, Pareto, SERA.
#
# Kimi K3.1 Pro (hosted API, no GPU): arms alone-kimi and qedai-kimi.  The key is read
# from a private file (KIMI_ENV_FILE, default ~/.qedai/kimi.env; see check_kimi.sh) and
# checked from the compute node before anything starts.  Only the servers the selected
# arms need are started, on GPUs 0, 1, ... in the order GLM, Goedel, Kimina, so
#   ARMS="alone-kimi qedai-kimi" sbatch --gres=gpu:4 scripts/hpc/run_compare.sbatch
# needs just GLM (the planner of every QEDAI arm) on four GPUs.
#
#   sbatch scripts/hpc/run_compare.sbatch                                   # calibration + undergraduate
#   STAGE=research DIFFICULTY=research sbatch scripts/hpc/run_compare.sbatch
#   ARMS="alone-goedel qedai-goedel" sbatch scripts/hpc/run_compare.sbatch  # some arms only
#   BENCHMARK=minif2f sbatch scripts/hpc/run_compare.sbatch                 # miniF2F test, 244 problems
#   BENCHMARK=minif2f ARMS="classic-glm" sbatch scripts/hpc/run_compare.sbatch  # classic loop, 40 problems
#   BENCHMARK=proofnet sbatch scripts/hpc/run_compare.sbatch                # ProofNet# test, 186 problems
# Results: benchmark_results/<benchmark>/compare-$STAGE/<arm>/   (resubmit to resume)
# Report:  python scripts/compare_runs.py benchmark_results/<benchmark>/compare-$STAGE
# This job takes the whole node.
#
# Without the H200 node: PLANNER=qwen replaces GLM-4.6 as the planner / sketch / DPPS
# model by Qwen3.6-35B-A3B, and the GPU counts per server fit 48 GB cards, e.g. the
# eight RTX PRO 5000 of the RTX PRO 5000 node (no *-glm arms then):
#   PLANNER=qwen PLANNER_GPUS=2 GOEDEL_GPUS=2 KIMINA_GPUS=4 ARMS="qedai-goedel qedai-kimina" \
#     sbatch -p gpu32long -w <node> --gres=gpu:8 scripts/hpc/run_compare.sbatch
#
# Planner-strength study (E1): the same v2 arm with Claude writing the sketches, and
# Claude alone as the control, on the problems the self-correction baseline missed:
#   IDS=$(python3 scripts/analysis/case_dump.py --baseline <alone-kimina run> --ids hard)
#   IDS=$IDS PLANNER=qwen SKETCHER=claude ARMS="qedai-kimina" ... sbatch --gres=gpu:6 scripts/hpc/run_compare.sbatch
#   IDS=$IDS ARMS="alone-claude" ALONE_REVISIONS=4 ...         sbatch --gres=gpu:1 scripts/hpc/run_compare.sbatch
#
# ArXivLean (MathArena, theorems from recent arXiv papers) inside the ProofBench Lake
# project (ROOT, Lean 4.34.1).  SUBSET picks releases (0326, 0626, 0926 or all; default
# 0926, whose conjectures each become a prove and a disprove target); the pinned dataset
# files must be cached in ARXIVLEAN_DATA first, because compute nodes cannot reach the
# Hugging Face Hub.  Always set QEDAI_DIR for a checkout other than ~/QEDAI:
#   QEDAI_DIR=$HOME/QEDAI-v2 BENCHMARK=arxivlean SUBSET=0926 IDS=<ids> ARMS="alone-claude" ... sbatch ...

set -uo pipefail
SCRATCH=${SCRATCH_DIR:-/scratch/$USER}
MODELS=${MODELS_DIR:-$SCRATCH/models}
GLM=${GLM:-$MODELS/GLM-4.6-FP8}
GOEDEL=${GOEDEL:-$MODELS/Goedel-Prover-V2-32B}
KIMINA=${KIMINA:-$MODELS/Kimina-Prover-72B}
# Kimi K3.1 Pro through its API.  It always thinks; its reasoning counts toward
# KIMI_MAX_TOKENS.  Temperature and top-p are fixed by the API (1.0 / 0.95).
KIMI_ENV_FILE=${KIMI_ENV_FILE:-$HOME/.qedai/kimi.env}
# low | high | max; empty (default) sends nothing, so the service's default applies
# (Moonshot's is max).  Unknown whether the OpenMathOS gateway forwards it.
KIMI_REASONING_EFFORT=${KIMI_REASONING_EFFORT:-}
KIMI_MAX_TOKENS=${KIMI_MAX_TOKENS:-32768}
KIMI_RETRIES=${KIMI_RETRIES:-4}
# Claude through the Anthropic API (no GPU): arm alone-claude, and SKETCHER=claude for the
# sketch role of the qedai-* arms (docs/MODEL_VS_QEDAI.md).  The key is read from a private
# file (CLAUDE_ENV_FILE, mode 600; see check_claude.sh): ANTHROPIC_API_KEY=...  Opus 5.5
# rejects temperature and top-p, always thinks (depth CLAUDE_EFFORT: low, medium, high,
# xhigh, max) and counts its thinking toward CLAUDE_MAX_TOKENS.
CLAUDE_ENV_FILE=${CLAUDE_ENV_FILE:-$HOME/.qedai/anthropic.env}
CLAUDE_MODEL=${CLAUDE_MODEL:-claude-opus-5-5}
CLAUDE_BASE_URL=${CLAUDE_BASE_URL:-https://api.anthropic.com/v1}
CLAUDE_EFFORT=${CLAUDE_EFFORT:-high}
CLAUDE_MAX_TOKENS=${CLAUDE_MAX_TOKENS:-32768}
CLAUDE_RETRIES=${CLAUDE_RETRIES:-6}
BENCHMARK=${BENCHMARK:-proofbench}   # proofbench | minif2f | proofnet | arxivlean
ROOT=${ROOT:-$HOME/ProofBench}
# minif2f and proofnet share one harness (python -m benchmarks.minif2f), the QEDAI Lake
# project and its REPL; proofnet only changes the dataset (ProofNet#, Lean 4).
FAMILY=$BENCHMARK
DATASET_ARGS=()
case "$BENCHMARK" in
  proofbench) STAGE=${STAGE:-calibration} ;;
  arxivlean)  FAMILY=proofbench
              STAGE=${STAGE:-arxivlean}
              SUBSET=${SUBSET:-0926}
              ARXIVLEAN_DATA=${ARXIVLEAN_DATA:-${SCRATCH_DIR:-/scratch/$USER}/benchmark_cache/arxivlean}
              for release in ${SUBSET//,/ }; do
                [ "$release" = all ] && release="0326 0626 0926"
                for r in $release; do
                  [ -s "$ARXIVLEAN_DATA/arxivlean-$r.parquet" ] || { echo "ArXivLean $r is not cached in $ARXIVLEAN_DATA (fetch it on the login node first)"; exit 1; }
                done
              done ;;
  minif2f)    STAGE=${STAGE:-test} ;;
  proofnet)   FAMILY=minif2f
              PN_SPLIT=${PN_SPLIT:-test}
              STAGE=${STAGE:-$PN_SPLIT}
              DATASET_ARGS=(--dataset-id PAug/ProofNetSharp --split "$PN_SPLIT") ;;
  *) echo "BENCHMARK must be proofbench, minif2f, proofnet or arxivlean, not $BENCHMARK"; exit 1 ;;
esac
DIFFICULTY=${DIFFICULTY:-calibration,undergraduate}
IDS=${IDS:-}
ARMS=${ARMS:-alone-glm alone-goedel alone-kimina qedai-glm qedai-goedel qedai-kimina}
SAMPLES=${SAMPLES:-8}                 # first-round whole proofs per problem, both arms
ALONE_REVISIONS=${ALONE_REVISIONS:-0} # model alone: plain sampling, no Lean feedback
QEDAI_REVISIONS=${QEDAI_REVISIONS:-2} # QEDAI: Lean-error revision rounds of the prover
PROVER_TIME_BUDGET=${PROVER_TIME_BUDGET:-1500}
PROBLEM_TIMEOUT=${PROBLEM_TIMEOUT:-3600}
# problems in parallel per arm (miniF2F: 244 problems, mostly short)
if [ "$FAMILY" = minif2f ]; then WORKERS=${WORKERS:-2}; else WORKERS=${WORKERS:-1}; fi
# ProofBench lets a solution import Mathlib proper; the problem files import narrow
# modules in which linarith, norm_num, positivity, ... do not exist.  Empty: as written.
EXTRA_IMPORTS=${EXTRA_IMPORTS-Mathlib}
# GLM as prover: with thinking on it ran out of tokens or time before answering in
# 3 of 4 samples (job 11901); "on" restores it (raise PROVER_TIME_BUDGET with it).
GLM_THINKING=${GLM_THINKING:-off}
# The planner model of every QEDAI arm (planning, sketches unless SKETCHER=kimi, DPPS,
# completion, the refinement loop's notes):
#   PLANNER=glm   GLM-4.6-FP8, tensor parallel on PLANNER_GPUS (default 4 H200)
#   PLANNER=qwen  Qwen3.6-35B-A3B (PLANNER_MODEL: its folder), default 2 GPUs; thinking
#                 off as for GLM.  The *-glm arms need PLANNER=glm.
# PLANNER_SERVER_FLAGS: extra vLLM flags for the planner server.
# GOEDEL_GPUS / KIMINA_GPUS: tensor parallel size of the prover servers (default 1 H200
# each; on 48 GB cards Goedel needs 2, Kimina 2 or better 4).
PLANNER=${PLANNER:-glm}
case "$PLANNER" in
  glm)  PLANNER_MODEL=${PLANNER_MODEL:-$GLM}; PLANNER_NAME=glm-4.6
        PLANNER_GPUS=${PLANNER_GPUS:-4}; PLANNER_PARSER=${PLANNER_PARSER:-glm45} ;;
  qwen) PLANNER_MODEL=${PLANNER_MODEL:-$MODELS/Qwen3.6-35B-A3B}; PLANNER_NAME=qwen3.6-35b-a3b
        PLANNER_GPUS=${PLANNER_GPUS:-2}; PLANNER_PARSER=${PLANNER_PARSER:-qwen3} ;;
  *) echo "PLANNER must be glm or qwen, not $PLANNER"; exit 1 ;;
esac
PLANNER_SERVER_FLAGS=${PLANNER_SERVER_FLAGS:-}
GOEDEL_GPUS=${GOEDEL_GPUS:-1}
KIMINA_GPUS=${KIMINA_GPUS:-1}
# Who repairs at the refinement loop's level 2 (REFINE=1): sketch (the sketch model,
# with notes on what failed) or prover (the arm's prover, one self-correction turn in
# the format it was trained on).
REFINE_MODEL=${REFINE_MODEL:-sketch}
# What the QEDAI arms run after the prover stage (docs/SKETCH_AND_PROVE.md):
#   sketch          Lean-checked proof sketch, the prover fills the gaps (default)
#   classic         planner -> PGTM -> DPPS -> convergence -> SERA (the earlier loop)
#   sketch+classic  both, in that order
FALLBACK=${FALLBACK:-sketch}
# The sketch stage (branch research-v2, docs/SKETCH_AND_PROVE.md):
#   SKETCHER=glm|kimi|claude  the model that writes sketches: glm (or planner) = the
#                      PLANNER model, which stays the planner / DPPS model either way.
#                      kimi needs the key file of the Kimi arms (KIMI_ENV_FILE), claude
#                      the Anthropic key file (CLAUDE_ENV_FILE).
#   GROUND=1|0         the sketch prompt lists the project declarations the problem
#                      imports, and a sketch with an unknown name is revised with the
#                      closest existing names from NAME_INDEX (built at the start of
#                      the job when missing: about 5 minutes, 3 GB).
#   REFUTE=1|0         every gap is checked for a counterexample (REFUTE_TIMEOUT
#                      seconds) before the prover spends samples on it; a refuted gap
#                      sends its sketch back once, with the counterexample.
SKETCHER=${SKETCHER:-glm}
GROUND=${GROUND:-1}
REFUTE=${REFUTE:-1}
REFUTE_TIMEOUT=${REFUTE_TIMEOUT:-60}
# V2 stages (docs/ARCHITECTURE_V2.md), all on by default on research-v2:
#   INFORMAL=1|0  the sketch model writes the proof in words first (stage 2)
#   SEARCH=1|0    gaps the prover leaves open go to PGTM + DPPS (stage 5)
#   GAP_PROOFS=n  verified proofs kept per gap; stages 6 and 7 choose among their combinations
#   SELECT=1|0    Convergence Matcher + Pareto selector on the gap proofs (0: the first proof is pasted in)
#   REFINE=1|0    the refinement loop after prover and sketch fail (stage 9)
#   REPLAN=1|0    its third level: one more sketch pass with the failure notes
#   MIN_GAPS=n    fewest `sorry` steps a sketch needs (a reply without any is checked
#                 as a complete proof; a bare `sorry` is refused); fixed at 2 until 2026-12-06
# A problem that fails everything then takes up to 1500 + 1500 + 600 + 600 s:
# raise PROBLEM_TIMEOUT (default 3600) to 4500 or more for QEDAI arms.
INFORMAL=${INFORMAL:-1}
SEARCH=${SEARCH:-1}
GAP_PROOFS=${GAP_PROOFS:-2}
SELECT=${SELECT:-1}
REFINE=${REFINE:-1}
REPLAN=${REPLAN:-1}
MIN_GAPS=${MIN_GAPS:-1}
# loop-<model> arms (glm or kimi): the plain edit-and-recompile baseline, this many
# repair rounds within this many seconds per problem (give it the QEDAI arm's budget).
LOOP_ROUNDS=${LOOP_ROUNDS:-30}
LOOP_TIME_BUDGET=${LOOP_TIME_BUDGET:-3000}
# QED_LEAF as the final gate (docs/QED_LEAF_GATE.md): off, record (verdict in
# every record) or require (a solve needs `passed`).  Needs the policy pinned
# by scripts/hpc/prepare_qed_leaf.sh for this job's Lake project.
QED_LEAF=${QED_LEAF:-off}
# QED_LEAF_DIR: the checkout.  Default: the submodule external/QED_LEAF of this QEDAI
# tree (the commit it is pinned to; `git submodule update --init external/QED_LEAF`),
# or a standalone ~/QED_LEAF while the submodule is not initialised.
QED_LEAF_SUBMODULE=${QEDAI_DIR:-$HOME/QEDAI}/external/QED_LEAF
if [ -z "${QED_LEAF_DIR:-}" ]; then
  if [ -f "$QED_LEAF_SUBMODULE/qed_leaf/__init__.py" ]; then QED_LEAF_DIR=$QED_LEAF_SUBMODULE; else QED_LEAF_DIR=$HOME/QED_LEAF; fi
fi
QED_LEAF_OUT=${QED_LEAF_OUT:-$SCRATCH/qed-leaf}
NAME_INDEX_DIR=${NAME_INDEX_DIR:-$SCRATCH/name-index}
# classic-glm arm: no whole-proof prover, so every problem goes through planner ->
# PGTM -> DPPS -> completion -> convergence -> Pareto -> SERA.  It runs on a fixed
# random sample (seed CLASSIC_SEED) of CLASSIC_LIMIT miniF2F problems unless IDS is set.
CLASSIC_LIMIT=${CLASSIC_LIMIT:-40}
CLASSIC_SEED=${CLASSIC_SEED:-0}
CLASSIC_WORKERS=${CLASSIC_WORKERS:-4}
# Lean processes and memory.  Every worker of every arm has its own pool of
# LEAN_REPL_POOL REPLs, each holding Mathlib plus the result of every check until
# it is restarted after LEAN_REPL_MAX_COMMANDS checks; each worker also runs up to
# VERIFY_PARALLELISM fresh Lean processes for final checks.  Jobs 12556 and 12671
# (six arms, two workers each: 24 REPLs) peaked at 717 of 755 GB and ended
# OUT_OF_MEMORY.  Defaults are those runs' settings; lower them for six-arm runs.
LEAN_REPL_POOL=${LEAN_REPL_POOL:-2}
LEAN_REPL_MAX_COMMANDS=${LEAN_REPL_MAX_COMMANDS:-200}
VERIFY_PARALLELISM=${VERIFY_PARALLELISM:-2}
OUTROOT=${OUTROOT:-benchmark_results/$BENCHMARK/compare-$STAGE}
if [ "$FAMILY" = minif2f ]; then
  # miniF2F runs in the QEDAI Lake project itself, with its own toolchain and REPL.
  VERSION=$(sed -E 's/.*:v?//' "${QEDAI_DIR:-$HOME/QEDAI}/lean-toolchain" | tr -d '[:space:]')
  REPL=${REPL:-$SCRATCH/lean-repl/.lake/build/bin/repl}
  NAME_INDEX=${NAME_INDEX:-$NAME_INDEX_DIR/qedai-$VERSION.txt}
  NAME_INDEX_ARGS=(--project "${QEDAI_DIR:-$HOME/QEDAI}")
else
  VERSION=$(sed -E 's/.*:v?//' "$ROOT/lean-toolchain" | tr -d '[:space:]')
  REPL=${REPL:-$SCRATCH/lean-repl-$VERSION/.lake/build/bin/repl}
  NAME_INDEX=${NAME_INDEX:-$NAME_INDEX_DIR/proofbench-$VERSION.txt}
  # Mathlib plus the visible statement library; never the hidden ProofBench/Mathlib.
  NAME_INDEX_ARGS=(--project "$ROOT" --library ProofBench/Mathlib_Problems --exclude-module ProofBench.Mathlib)
fi
PY=${PY:-$SCRATCH/envs/qedai/bin/python}
# PGTM's lemma index is a Chroma (SQLite) database.  Six processes opening one copy
# in the NFS home fail with "disk I/O error (code: 3850)" (SQLITE_IOERR_LOCK), so
# every arm gets its own copy on the node's local disk.
if [ -z "${VDB_SRC:-}" ]; then
  VDB_SRC=${QEDAI_DIR:-$HOME/QEDAI}/data/vector_db
  # A worktree checkout (~/QEDAI-v2) has no copy of the lemma index: use the main clone's.
  [ -d "$VDB_SRC" ] || VDB_SRC=$HOME/QEDAI/data/vector_db
fi
VDB_DIR=${VDB_DIR:-${TMPDIR:-/tmp}/qedai-vdb-$SLURM_JOB_ID}

# Which model servers do the selected arms need?  GLM plans and searches in every
# QEDAI arm; each arm's own model needs its server, except Kimi (hosted API).
NEED_GLM=0; NEED_GOEDEL=0; NEED_KIMINA=0; NEED_KIMI=0; NEED_CLAUDE=0
for arm in $ARMS; do
  case "$arm" in qedai-*|classic-*) NEED_GLM=1 ;; esac
  case "${arm#*-}" in
    glm) NEED_GLM=1 ;;
    goedel) NEED_GOEDEL=1 ;;
    kimina) NEED_KIMINA=1 ;;
    kimi) NEED_KIMI=1 ;;
    claude) NEED_CLAUDE=1 ;;
    *) echo "unknown model in arm $arm (glm, goedel, kimina, kimi or claude)"; exit 1 ;;
  esac
  case "$arm" in qedai-*) [ "$SKETCHER" = kimi ] && NEED_KIMI=1; [ "$SKETCHER" = claude ] && NEED_CLAUDE=1 ;; esac
  # loop-<model>: the plain edit-and-recompile baseline with that model alone (glm, kimi or claude).
  case "$arm" in loop-*) case "${arm#*-}" in glm|kimi|claude) ;; *) echo "loop arm runs with glm, kimi or claude, not $arm"; exit 1 ;; esac ;; esac
  if [ "${arm#*-}" = glm ] && [ "$PLANNER" != glm ]; then
    echo "arm $arm needs the GLM-4.6 server, but PLANNER=$PLANNER: leave the *-glm arms out"; exit 1
  fi
done
case "$SKETCHER" in glm|planner) SKETCHER=$PLANNER ;; kimi|claude) ;; *) echo "SKETCHER must be glm (the planner), kimi or claude, not $SKETCHER"; exit 1 ;; esac
case "$REFINE_MODEL" in sketch|prover) ;; *) echo "REFINE_MODEL must be sketch or prover, not $REFINE_MODEL"; exit 1 ;; esac

BASE=$((10000 + SLURM_JOB_ID % 20000))
GLM_PORT=$BASE
GOEDEL_PORT=$((BASE + 1))
KIMINA_PORT=$((BASE + 2))

export PATH="$SCRATCH/envs/vllm/bin:$HOME/.elan/bin:$PATH"
cd "${QEDAI_DIR:-$HOME/QEDAI}" || exit 1
if [ "$FAMILY" = minif2f ] && [ ! -e .lake/packages/mathlib ]; then
  # miniF2F and ProofNet# are checked inside this checkout's Lake project.  A worktree
  # (~/QEDAI-v2) has no Lake packages of its own: use the main clone's built Mathlib,
  # read-only, when both pin the same Mathlib and toolchain.
  MAIN_CLONE=${MAIN_CLONE:-$HOME/QEDAI}
  if [ "$(pwd -P)" != "$(cd "$MAIN_CLONE" 2>/dev/null && pwd -P)" ] && [ ! -e .lake/packages ] \
     && [ -d "$MAIN_CLONE/.lake/packages/mathlib" ] \
     && cmp -s lake-manifest.json "$MAIN_CLONE/lake-manifest.json" \
     && cmp -s lean-toolchain "$MAIN_CLONE/lean-toolchain"; then
    mkdir -p .lake && ln -s "$MAIN_CLONE/.lake/packages" .lake/packages \
      && echo "Lake packages: linked .lake/packages to $MAIN_CLONE/.lake/packages (same manifest and toolchain)"
  fi
  [ -e .lake/packages/mathlib ] || { echo "no built Mathlib in $(pwd)/.lake/packages: run 'lake exe cache get' there"; exit 1; }
fi
if [ "$FAMILY" = minif2f ] && [ ! -d data/benchmark_cache ] && [ -d "${MAIN_CLONE:-$HOME/QEDAI}/data/benchmark_cache" ]; then
  # The datasets (miniF2F, ProofNet#) are cached in data/benchmark_cache of the checkout,
  # and the compute node cannot reach the Hugging Face Hub.  A worktree has no cache of
  # its own: copy the main clone's (a few MB) instead of downloading.
  mkdir -p data && cp -r "${MAIN_CLONE:-$HOME/QEDAI}/data/benchmark_cache" data/ \
    && echo "dataset cache: copied from ${MAIN_CLONE:-$HOME/QEDAI}/data/benchmark_cache"
fi
if [ "$BENCHMARK" = minif2f ]; then
  echo "QEDAI $(git rev-parse --short HEAD), miniF2F test in the QEDAI project (Lean $VERSION), selection ${IDS:-all 244}"
elif [ "$BENCHMARK" = proofnet ]; then
  echo "QEDAI $(git rev-parse --short HEAD), ProofNet# $PN_SPLIT in the QEDAI project (Lean $VERSION), selection ${IDS:-all}"
elif [ "$BENCHMARK" = arxivlean ]; then
  echo "QEDAI $(git rev-parse --short HEAD), ArXivLean $SUBSET in $ROOT (Lean $VERSION), data $ARXIVLEAN_DATA, selection ${IDS:-all}"
else
  echo "QEDAI $(git rev-parse --short HEAD), ProofBench $ROOT (Lean $VERSION), selection ${IDS:-$DIFFICULTY}"
fi
echo "arms: $ARMS; samples $SAMPLES, revisions alone $ALONE_REVISIONS / QEDAI $QEDAI_REVISIONS; output $OUTROOT"
[ "$FAMILY" = proofbench ] && echo "extra imports: ${EXTRA_IMPORTS:-none}"
echo "GLM thinking as prover: $GLM_THINKING; QEDAI fallback: $FALLBACK; workers per arm: $WORKERS"
echo "sketch stage: sketches by $SKETCHER, grounding $GROUND (names $NAME_INDEX), refutation $REFUTE (${REFUTE_TIMEOUT} s per gap)"
echo "Lean per worker: $LEAN_REPL_POOL REPLs restarted every $LEAN_REPL_MAX_COMMANDS checks, $VERIFY_PARALLELISM parallel final checks"
echo "V2 stages: informal proof $INFORMAL, sketches need $MIN_GAPS+ gaps, gap search $SEARCH, gap proofs $GAP_PROOFS (convergence + Pareto $SELECT), refinement $REFINE (repair by $REFINE_MODEL, replan $REPLAN); QED_LEAF gate $QED_LEAF; problem timeout $PROBLEM_TIMEOUT s"
echo "planner: $PLANNER_NAME ($PLANNER_MODEL) on $PLANNER_GPUS GPU(s); Goedel on $GOEDEL_GPUS, Kimina on $KIMINA_GPUS (when their arms run)"
case " $ARMS " in
  *" classic-"*)
    if [ -n "$IDS" ] || [ "$FAMILY" != minif2f ]; then CLASSIC_SET="the selection above"
    else CLASSIC_SET="$CLASSIC_LIMIT random problems (seed $CLASSIC_SEED)"; fi
    echo "classic arm: no prover, classic loop only, $CLASSIC_SET, $CLASSIC_WORKERS workers" ;;
esac
nvidia-smi -L

for entry in "$NEED_GLM:$PLANNER_MODEL" "$NEED_GOEDEL:$GOEDEL" "$NEED_KIMINA:$KIMINA"; do
  [ "${entry%%:*}" = 1 ] || continue
  model=${entry#*:}
  [ -f "$model/config.json" ] || { echo "model folder missing or incomplete: $model"; exit 1; }
done
[ -x "$REPL" ] || { echo "Lean REPL not built: $REPL"; exit 1; }
[ -d "$VDB_SRC" ] || { echo "lemma index missing: $VDB_SRC"; exit 1; }
echo "lemma index $VDB_SRC ($(du -sh "$VDB_SRC" | cut -f1)), per-arm copies in $VDB_DIR"
if [ "$NEED_KIMI" = 1 ]; then
  # Fails in seconds if this node cannot reach the API or the key is refused; the
  # key is never printed.  check_kimi.sh exports KIMI_* only to its own process.
  KIMI_ENV_FILE=$KIMI_ENV_FILE PY=$PY bash scripts/hpc/check_kimi.sh --no-chat || exit 1
  set -a; . "$KIMI_ENV_FILE"; set +a
  KIMI_BASE_URL=${KIMI_BASE_URL:-https://os.openmathmodel.org/v1}
  KIMI_MODEL=${KIMI_MODEL:-claude-openmathos-k3-1-pro}
  # The OpenMathOS gateway serves Kimi only in Anthropic format (/v1/messages; its
  # /v1/chat/completions answered 404 on 2026-11-22).  KIMI_API_FORMAT=openai in the
  # key file switches back, e.g. for Moonshot's own API.
  KIMI_API_FORMAT=${KIMI_API_FORMAT:-anthropic}
  echo "Kimi: $KIMI_MODEL at $KIMI_BASE_URL ($KIMI_API_FORMAT format), reasoning effort ${KIMI_REASONING_EFFORT:-service default}, $KIMI_MAX_TOKENS tokens per reply"
fi
CLAUDE_EXTRA_BODY=
if [ "$NEED_CLAUDE" = 1 ]; then
  # Key and model id checked from the compute node first; the key is never printed.
  CLAUDE_ENV_FILE=$CLAUDE_ENV_FILE PY=$PY bash scripts/hpc/check_claude.sh --no-chat || exit 1
  set -a; . "$CLAUDE_ENV_FILE"; set +a
  CLAUDE_BASE_URL=${CLAUDE_BASE_URL:-https://api.anthropic.com/v1}
  CLAUDE_MODEL=${CLAUDE_MODEL:-claude-opus-5-5}
  CLAUDE_EXTRA_BODY="{\"output_config\": {\"effort\": \"$CLAUDE_EFFORT\"}}"
  echo "Claude: $CLAUDE_MODEL at $CLAUDE_BASE_URL, effort $CLAUDE_EFFORT, $CLAUDE_MAX_TOKENS tokens per reply, $CLAUDE_RETRIES retries"
fi

PIDS=()
NAMES=()
PORTS=()
NEXT_GPU=0
GPU_COUNT=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU")
start_server() {  # name gpu-count port model [vllm flags...]
  local name=$1 count=$2 port=$3 model=$4 gpus
  shift 4
  if [ $((NEXT_GPU + count)) -gt "$GPU_COUNT" ]; then
    echo "not enough GPUs for $name: needs $count more, job has $GPU_COUNT (use a larger --gres=gpu:N)"
    kill ${PIDS[@]+"${PIDS[@]}"} 2>/dev/null
    exit 1
  fi
  gpus=$(seq -s, "$NEXT_GPU" $((NEXT_GPU + count - 1)))
  NEXT_GPU=$((NEXT_GPU + count))
  echo "starting $name on GPU $gpus, port $port"
  CUDA_VISIBLE_DEVICES=$gpus vllm serve "$model" --port "$port" "$@" \
    > "$SCRATCH/vllm-$name-$SLURM_JOB_ID.log" 2>&1 &
  PIDS+=($!)
  NAMES+=("$name")
  PORTS+=("$port")
}
wait_ready() {  # port index
  local i
  for i in $(seq 1 360); do
    curl -sf "http://localhost:$1/v1/models" > /dev/null && return 0
    kill -0 "${PIDS[$2]}" 2>/dev/null || {
      echo "${NAMES[$2]} vLLM exited early"
      grep -E "ERROR|Error" "$SCRATCH/vllm-${NAMES[$2]}-$SLURM_JOB_ID.log" | tail -8
      return 1
    }
    sleep 10
  done
  echo "${NAMES[$2]} vLLM not ready after 60 minutes"
  return 1
}

# Job 12556: the GLM engine (TP4) died after 6.5 h with "TimeoutError" waiting for a
# worker (VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS, default 300), no OOM and no worker error;
# the log had said "FlashInfer all-reduce unavailable (no NVSwitch)", so the custom
# all-reduce is the suspect.  Use NCCL only and wait much longer before giving up.
# GLM_SERVER_FLAGS="" restores the old launch.
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}
GLM_SERVER_FLAGS=${GLM_SERVER_FLAGS---disable-custom-all-reduce}
# The planner server takes GLM's port whichever model it serves; its log is
# vllm-$PLANNER-<job>.log.
[ "$NEED_GLM" = 1 ] && start_server "$PLANNER" "$PLANNER_GPUS" $GLM_PORT "$PLANNER_MODEL" --served-model-name "$PLANNER_NAME" \
  --tensor-parallel-size "$PLANNER_GPUS" --max-model-len 65536 --reasoning-parser "$PLANNER_PARSER" \
  $GLM_SERVER_FLAGS $PLANNER_SERVER_FLAGS
[ "$NEED_GOEDEL" = 1 ] && start_server goedel "$GOEDEL_GPUS" $GOEDEL_PORT "$GOEDEL" --served-model-name Goedel-LM/Goedel-Prover-V2-32B \
  --tensor-parallel-size "$GOEDEL_GPUS" --max-model-len 40960 --dtype bfloat16
[ "$NEED_KIMINA" = 1 ] && start_server kimina "$KIMINA_GPUS" $KIMINA_PORT "$KIMINA" --served-model-name AI-MO/Kimina-Prover-72B \
  --tensor-parallel-size "$KIMINA_GPUS" --quantization fp8 --max-model-len 40960
# Memory log (every minute; per-program totals every 30 minutes and above 85 %), and
# the kernel's out-of-memory killer pointed at Lean REPLs first: the pool restarts a
# killed REPL and retries the check, a killed model server ends the run (job 12556).
# Raising a process's oom_score_adj needs no privileges.
MEMLOG=$SCRATCH/qedai-compare-$SLURM_JOB_ID-memory.log
(
  while sleep 60; do
    for pid in $(pgrep -u "$USER" -x repl); do echo 1000 > "/proc/$pid/oom_score_adj" 2>/dev/null; done
    read -r total avail < <(awk '/^MemTotal:/{t=$2} /^MemFree:/{f=$2} /^MemAvailable:/{a=$2} END{print t, (a != "" ? a : f)}' /proc/meminfo)
    [ -n "$total" ] && [ "$total" -gt 0 ] || continue
    line="$(date '+%m-%d %H:%M') used $(( (total - avail) / 1048576 )) GB, available $(( avail / 1048576 )) GB"
    if [ $(( (total - avail) * 100 / total )) -ge 85 ] || [ $(( $(date +%s) / 60 % 30 )) -eq 0 ]; then
      line="$line | $(ps -u "$USER" -o rss=,comm= | awk '{m[$2]+=$1; c[$2]++} END {for (k in m) if (m[k] > 1048576) printf "%s x%d %.0fG; ", k, c[k], m[k]/1048576}')"
    fi
    echo "$line" >> "$MEMLOG"
  done
) &
MEM_PID=$!
echo "memory log: $MEMLOG"
trap 'kill ${PIDS[@]+"${PIDS[@]}"} "$MEM_PID" 2>/dev/null; rm -rf "$VDB_DIR"' EXIT

PROBLEMS=()  # which problems; SELECT (above) is the Convergence + Pareto switch
STATEMENTS_LOG=$SCRATCH/qedai-compare-$SLURM_JOB_ID-statements.log
STATEMENTS_DIR=benchmark_results/$BENCHMARK/statements-$STAGE
if [ "$FAMILY" = minif2f ]; then
  [ -n "$IDS" ] && PROBLEMS=(--ids "$IDS")
  # While the servers load: fetch the dataset once (the arms then read it offline,
  # so six processes never lock the same cache) and compile every reference
  # statement in one Lean file.
  # The cached copy is tried first; the download only if there is none.
  # ProofNet#: every problem has its own header, so the statements are compiled one file
  # per header; those that do not elaborate are listed in $STATEMENTS_DIR/uncompilable_ids.txt
  # and left out of every arm.
  ( "$PY" -m benchmarks.minif2f ${DATASET_ARGS[@]+"${DATASET_ARGS[@]}"} ${PROBLEMS[@]+"${PROBLEMS[@]}"} \
      --dry-run --validate-lean --offline --output-dir "$STATEMENTS_DIR" \
    || "$PY" -m benchmarks.minif2f ${DATASET_ARGS[@]+"${DATASET_ARGS[@]}"} ${PROBLEMS[@]+"${PROBLEMS[@]}"} \
      --dry-run --validate-lean --output-dir "$STATEMENTS_DIR" ) > "$STATEMENTS_LOG" 2>&1 &
  VALIDATE_PID=$!
else
  if [ "$BENCHMARK" = arxivlean ]; then
    # ArXivLean targets carry no ProofBench difficulty: select by release (and ids).
    PROBLEMS=(--benchmark arxivlean --subset "$SUBSET" --data-dir "$ARXIVLEAN_DATA" --difficulty all)
    [ -n "$IDS" ] && PROBLEMS+=(--ids "$IDS")
  elif [ -n "$IDS" ]; then PROBLEMS=(--ids "$IDS"); else PROBLEMS=(--difficulty "$DIFFICULTY"); fi
  EXTRA=(--extra-imports "$EXTRA_IMPORTS")
  # While the servers load: does every selected statement elaborate with the extra
  # imports?  (A name clash with full Mathlib would fail every attempt in both arms.)
  QEDAI_LEAN_REPL_BIN=$REPL "$PY" -m benchmarks.proofbench --root "$ROOT" "${PROBLEMS[@]}" "${EXTRA[@]}" \
    --dry-run --validate-statements --workers 4 --output-dir "benchmark_results/$BENCHMARK/statements-$STAGE" \
    > "$STATEMENTS_LOG" 2>&1 &
  VALIDATE_PID=$!
fi

# The name index of this Lean project, if grounding is on and it is not built yet.
NAME_INDEX_PID=""
if [ "$GROUND" = 1 ] && [ ! -s "$NAME_INDEX" ]; then
  "$PY" scripts/build_name_index.py "${NAME_INDEX_ARGS[@]}" --output "$NAME_INDEX" \
    > "$SCRATCH/qedai-compare-$SLURM_JOB_ID-names.log" 2>&1 &
  NAME_INDEX_PID=$!
fi

for index in ${PIDS[@]+"${!PIDS[@]}"}; do
  wait_ready "${PORTS[$index]}" "$index" || exit 1
done
if [ -n "$NAME_INDEX_PID" ]; then
  wait "$NAME_INDEX_PID" || true
  if [ -s "$NAME_INDEX" ]; then
    tail -2 "$SCRATCH/qedai-compare-$SLURM_JOB_ID-names.log"
  else
    echo "---- name index build failed; last lines of its log:"
    tail -25 "$SCRATCH/qedai-compare-$SLURM_JOB_ID-names.log"
    echo "----"
  fi
fi
if [ "$GROUND" = 1 ] && [ ! -s "$NAME_INDEX" ]; then
  echo "no name index ($NAME_INDEX; log $SCRATCH/qedai-compare-$SLURM_JOB_ID-names.log): sketches get no name hints"
  NAME_INDEX=""
fi
echo "model servers up: ${NAMES[*]:-none (API models only)}"
wait $VALIDATE_PID
VALIDATE_STATUS=$?
EXCLUDE_ARGS=()
if [ "$FAMILY" = minif2f ]; then
  tail -3 "$STATEMENTS_LOG"
  [ "$VALIDATE_STATUS" -eq 0 ] || { echo "$BENCHMARK dataset or statement check failed (log $STATEMENTS_LOG)"; exit 1; }
  if [ -s "$STATEMENTS_DIR/uncompilable_ids.txt" ]; then
    EXCLUDE_ARGS=(--exclude-file "$STATEMENTS_DIR/uncompilable_ids.txt")
    echo "left out of every arm: $(grep -c . "$STATEMENTS_DIR/uncompilable_ids.txt") statements that do not elaborate"
  fi
else
  grep -E "^Statements that elaborate|^  P[0-9]|^  AL[0-9]|Toolchain:|Refusing" "$STATEMENTS_LOG" || tail -5 "$STATEMENTS_LOG"
fi

# Shared by every arm: the PLANNER model (GLM-4.6 or Qwen3.6) is the main (planner /
# DPPS) model, thinking off for its short schema answers (both read enable_thinking
# from chat_template_kwargs); Lean checks through the REPL; same search budget.
export QEDAI_MODEL_NAME=$PLANNER_NAME
export QEDAI_MODEL_ENDPOINT=http://localhost:$GLM_PORT/v1
export OPENAI_API_KEY=EMPTY
export QEDAI_MODEL_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
export QEDAI_PROVER_API_KEY=EMPTY
export QEDAI_PROVER_SAMPLES=$SAMPLES
export QEDAI_PROVER_TIME_BUDGET=$PROVER_TIME_BUDGET
export QEDAI_LEAN_REPL_BIN=$REPL
export QEDAI_LEAN_REPL_POOL=$LEAN_REPL_POOL
export QEDAI_LEAN_REPL_MAX_COMMANDS=$LEAN_REPL_MAX_COMMANDS
export QEDAI_PROVER_VERIFY_PARALLELISM=$VERIFY_PARALLELISM
export QEDAI_LEAN_TIMEOUT=600
export QEDAI_DPPS_COMPUTE_BUDGET=3000
export QEDAI_MAX_SUBGOALS=6
export QEDAI_GIT_COMMIT=$(git rev-parse HEAD)
unset QEDAI_PROVER2_MODEL_NAME QEDAI_PROVER3_MODEL_NAME QEDAI_PROVER4_MODEL_NAME QEDAI_PROVER_EXTRA_BODY QEDAI_FALLBACK QEDAI_PROVER_API_FORMAT QEDAI_MODEL_API_FORMAT
unset QEDAI_SKETCH_MODEL_NAME QEDAI_SKETCH_MODEL_ENDPOINT QEDAI_SKETCH_API_KEY QEDAI_SKETCH_EXTRA_BODY QEDAI_SKETCH_TEMPERATURE \
      QEDAI_SKETCH_TIMEOUT QEDAI_SKETCH_API_FORMAT
# The sketch stage of the QEDAI arms.
export QEDAI_SKETCH_LIBRARY=$GROUND QEDAI_SKETCH_REFUTE=$REFUTE QEDAI_SKETCH_REFUTE_TIMEOUT=$REFUTE_TIMEOUT
export QEDAI_SKETCH_INFORMAL_PROOF=$INFORMAL QEDAI_SKETCH_SEARCH=$SEARCH QEDAI_REFINE=$REFINE QEDAI_REFINE_REPLAN=$REPLAN
export QEDAI_REFINE_MODEL=$REFINE_MODEL
export QEDAI_SKETCH_GAP_PROOFS=$GAP_PROOFS QEDAI_SKETCH_SELECT=$SELECT QEDAI_SKETCH_MIN_HOLES=$MIN_GAPS
if [ "$QED_LEAF" != off ]; then
  if [ "$FAMILY" = proofbench ]; then QED_LEAF_PROJECT=$ROOT; else QED_LEAF_PROJECT=${QEDAI_DIR:-$HOME/QEDAI}; fi
  QED_LEAF_POLICY=${QED_LEAF_POLICY:-$QED_LEAF_OUT/$(basename "$QED_LEAF_PROJECT").policy.json}
  [ -f "$QED_LEAF_POLICY" ] || { echo "QED_LEAF=$QED_LEAF but no policy at $QED_LEAF_POLICY; run: bash scripts/hpc/prepare_qed_leaf.sh $QED_LEAF_PROJECT"; exit 1; }
  [ -d "$QED_LEAF_DIR" ] || { echo "QED_LEAF checkout missing: $QED_LEAF_DIR"; exit 1; }
  export QEDAI_QED_LEAF_POLICY=$QED_LEAF_POLICY QEDAI_QED_LEAF_DIR=$QED_LEAF_DIR QEDAI_QED_LEAF_OUTPUT=$QED_LEAF_OUT
  echo "QED_LEAF gate: $QED_LEAF, policy $QED_LEAF_POLICY, checkout $(git -C "$QED_LEAF_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
fi
if [ "$GROUND" = 1 ]; then export QEDAI_NAME_INDEX=$NAME_INDEX; else export QEDAI_NAME_INDEX=; fi
if [ "$SKETCHER" = kimi ]; then
  # Kimi K3.1 Pro writes the sketches: its fixed temperature, a reply budget that
  # holds its reasoning, and none of GLM's request fields (QEDAI_MODEL_EXTRA_BODY).
  export QEDAI_SKETCH_MODEL_NAME=$KIMI_MODEL QEDAI_SKETCH_MODEL_ENDPOINT=$KIMI_BASE_URL \
         QEDAI_SKETCH_API_KEY=$KIMI_API_KEY QEDAI_SKETCH_TEMPERATURE=1.0 \
         QEDAI_SKETCH_MAX_TOKENS=$KIMI_MAX_TOKENS QEDAI_SKETCH_EXTRA_BODY='{}' QEDAI_SKETCH_TIMEOUT=1800 QEDAI_SKETCH_API_FORMAT=$KIMI_API_FORMAT
  if [ -n "$KIMI_REASONING_EFFORT" ]; then
    export QEDAI_SKETCH_EXTRA_BODY="{\"reasoning_effort\": \"$KIMI_REASONING_EFFORT\"}"
  fi
fi
if [ "$SKETCHER" = claude ]; then
  # Claude writes the sketches: no sampling fields (the API rejects them), thinking
  # at CLAUDE_EFFORT, more retries for rate limits.
  export QEDAI_SKETCH_MODEL_NAME=$CLAUDE_MODEL QEDAI_SKETCH_MODEL_ENDPOINT=$CLAUDE_BASE_URL \
         QEDAI_SKETCH_API_KEY=$ANTHROPIC_API_KEY QEDAI_SKETCH_TEMPERATURE=none \
         QEDAI_SKETCH_MAX_TOKENS=$CLAUDE_MAX_TOKENS QEDAI_SKETCH_EXTRA_BODY="$CLAUDE_EXTRA_BODY" \
         QEDAI_SKETCH_TIMEOUT=1800 QEDAI_SKETCH_API_FORMAT=anthropic QEDAI_SKETCH_MAX_RETRIES=$CLAUDE_RETRIES
fi

run_arm() {  # alone-<model> | qedai-<model> | loop-<model> | classic-glm
  local arm=$1 mode=${1%%-*} model=${1#*-}
  local select=(${PROBLEMS[@]+"${PROBLEMS[@]}"}) workers=$WORKERS
  if [ "$mode" = classic ]; then
    workers=$CLASSIC_WORKERS
    if [ "$FAMILY" = minif2f ] && [ -z "$IDS" ]; then
      select=(--shuffle --seed "$CLASSIC_SEED" --limit "$CLASSIC_LIMIT")
    fi
  fi
  (
    case "$model" in
      glm)    export QEDAI_PROVER_MODEL_NAME=glm-4.6 QEDAI_PROVER_ENDPOINT=http://localhost:$GLM_PORT/v1 \
                     QEDAI_PROVER_PROMPT_PROFILE=generic QEDAI_PROVER_TEMPERATURE=1.0 \
                     QEDAI_PROVER_MAX_TOKENS=32768 QEDAI_PROVER_CONTEXT_TOKENS=65536
              if [ "$GLM_THINKING" = off ]; then
                export QEDAI_PROVER_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}' \
                       QEDAI_PROVER_MAX_TOKENS=16384
              fi ;;
      goedel) export QEDAI_PROVER_MODEL_NAME=Goedel-LM/Goedel-Prover-V2-32B QEDAI_PROVER_ENDPOINT=http://localhost:$GOEDEL_PORT/v1 \
                     QEDAI_PROVER_PROMPT_PROFILE=goedel QEDAI_PROVER_TEMPERATURE=1.0 \
                     QEDAI_PROVER_MAX_TOKENS=32768 QEDAI_PROVER_CONTEXT_TOKENS=40960 ;;
      kimina) export QEDAI_PROVER_MODEL_NAME=AI-MO/Kimina-Prover-72B QEDAI_PROVER_ENDPOINT=http://localhost:$KIMINA_PORT/v1 \
                     QEDAI_PROVER_PROMPT_PROFILE=kimina QEDAI_PROVER_TEMPERATURE=0.6 \
                     QEDAI_PROVER_MAX_TOKENS=16384 QEDAI_PROVER_CONTEXT_TOKENS=40960 ;;
      # Kimi K3.1 Pro: generic prompt; temperature 1.0 is the API's fixed value
      # (any other value is an error); thinking cannot be switched off, only its effort.
      kimi)   export QEDAI_PROVER_MODEL_NAME=$KIMI_MODEL QEDAI_PROVER_ENDPOINT=$KIMI_BASE_URL \
                     QEDAI_PROVER_API_KEY=$KIMI_API_KEY \
                     QEDAI_PROVER_PROMPT_PROFILE=generic QEDAI_PROVER_TEMPERATURE=1.0 \
                     QEDAI_PROVER_MAX_TOKENS=$KIMI_MAX_TOKENS QEDAI_PROVER_CONTEXT_TOKENS=262144 \
                     QEDAI_PROVER_MAX_RETRIES=$KIMI_RETRIES QEDAI_PROVER_API_FORMAT=$KIMI_API_FORMAT
              if [ -n "$KIMI_REASONING_EFFORT" ]; then
                export QEDAI_PROVER_EXTRA_BODY="{\"reasoning_effort\": \"$KIMI_REASONING_EFFORT\"}"
              fi ;;
      # Claude through the Anthropic API: generic prompt, no temperature or top-p (the
      # API rejects them), thinking on at CLAUDE_EFFORT and counted toward max_tokens.
      claude) export QEDAI_PROVER_MODEL_NAME=$CLAUDE_MODEL QEDAI_PROVER_ENDPOINT=$CLAUDE_BASE_URL \
                     QEDAI_PROVER_API_KEY=$ANTHROPIC_API_KEY \
                     QEDAI_PROVER_PROMPT_PROFILE=generic QEDAI_PROVER_TEMPERATURE=none \
                     QEDAI_PROVER_MAX_TOKENS=$CLAUDE_MAX_TOKENS QEDAI_PROVER_CONTEXT_TOKENS=200000 \
                     QEDAI_PROVER_MAX_RETRIES=$CLAUDE_RETRIES QEDAI_PROVER_API_FORMAT=anthropic \
                     QEDAI_PROVER_EXTRA_BODY="$CLAUDE_EXTRA_BODY" ;;
      *) echo "unknown model in arm $arm"; exit 2 ;;
    esac
    case "$mode" in
      alone) export QEDAI_PIPELINE_MODE=prover-only QEDAI_PROVER_REVISIONS=$ALONE_REVISIONS ;;
      qedai) export QEDAI_PIPELINE_MODE=full QEDAI_PROVER_REVISIONS=$QEDAI_REVISIONS QEDAI_FALLBACK=$FALLBACK ;;
      classic)
        # GLM is the planner / DPPS model of every arm; with the prover name empty
        # (exported, so .env cannot set it) STEP 1b is skipped.
        [ "$model" = glm ] || { echo "classic arm runs with GLM only: classic-glm, not $arm"; exit 2; }
        export QEDAI_PIPELINE_MODE=full QEDAI_FALLBACK=classic QEDAI_PROVER_MODEL_NAME= QEDAI_PROVER_ENDPOINT= ;;
      loop)
        # The plain loop (docs/ARCHITECTURE_V2.md): the model named in the arm, as the
        # sketch role, writes and repairs one proof; no prover, no QEDAI stage.
        export QEDAI_PIPELINE_MODE=loop QEDAI_PROVER_MODEL_NAME= QEDAI_PROVER_ENDPOINT= \
               QEDAI_LOOP_ROUNDS=$LOOP_ROUNDS QEDAI_LOOP_TIME_BUDGET=$LOOP_TIME_BUDGET
        case "$model" in
          kimi)
            export QEDAI_SKETCH_MODEL_NAME=$KIMI_MODEL QEDAI_SKETCH_MODEL_ENDPOINT=$KIMI_BASE_URL \
                   QEDAI_SKETCH_API_KEY=$KIMI_API_KEY QEDAI_SKETCH_TEMPERATURE=1.0 \
                   QEDAI_SKETCH_MAX_TOKENS=$KIMI_MAX_TOKENS QEDAI_SKETCH_EXTRA_BODY='{}' \
                   QEDAI_SKETCH_TIMEOUT=1800 QEDAI_SKETCH_API_FORMAT=$KIMI_API_FORMAT ;;
          claude)
            export QEDAI_SKETCH_MODEL_NAME=$CLAUDE_MODEL QEDAI_SKETCH_MODEL_ENDPOINT=$CLAUDE_BASE_URL \
                   QEDAI_SKETCH_API_KEY=$ANTHROPIC_API_KEY QEDAI_SKETCH_TEMPERATURE=none \
                   QEDAI_SKETCH_MAX_TOKENS=$CLAUDE_MAX_TOKENS QEDAI_SKETCH_EXTRA_BODY="$CLAUDE_EXTRA_BODY" \
                   QEDAI_SKETCH_TIMEOUT=1800 QEDAI_SKETCH_API_FORMAT=anthropic QEDAI_SKETCH_MAX_RETRIES=$CLAUDE_RETRIES ;;
          *)
            unset QEDAI_SKETCH_MODEL_NAME QEDAI_SKETCH_MODEL_ENDPOINT QEDAI_SKETCH_API_KEY QEDAI_SKETCH_EXTRA_BODY \
                  QEDAI_SKETCH_TEMPERATURE QEDAI_SKETCH_TIMEOUT QEDAI_SKETCH_API_FORMAT QEDAI_SKETCH_MAX_RETRIES ;;
        esac ;;
      *) echo "unknown arm $arm (alone-<model>, qedai-<model>, loop-<model> or classic-glm)"; exit 2 ;;
    esac
    mkdir -p "$VDB_DIR/$arm" && cp -a "$VDB_SRC/." "$VDB_DIR/$arm/" \
      || { echo "could not copy the lemma index to $VDB_DIR/$arm"; exit 2; }
    export QEDAI_VECTOR_DB_PATH="$VDB_DIR/$arm"
    if [ "$FAMILY" = minif2f ]; then
      exec "$PY" -m benchmarks.minif2f ${DATASET_ARGS[@]+"${DATASET_ARGS[@]}"} \
        ${EXCLUDE_ARGS[@]+"${EXCLUDE_ARGS[@]}"} ${select[@]+"${select[@]}"} --offline \
        --attempts 1 --budget-profile economy --max-iterations 2 \
        --problem-timeout "$PROBLEM_TIMEOUT" --final-verification-timeout 900 --workers "$workers" \
        --qed-leaf "$QED_LEAF" --output-dir "$OUTROOT/$arm" --resume
    fi
    exec "$PY" -m benchmarks.proofbench --root "$ROOT" "${select[@]}" "${EXTRA[@]}" \
      --attempts 1 --budget-profile economy --max-iterations 2 \
      --problem-timeout "$PROBLEM_TIMEOUT" --final-verification-timeout 900 --workers "$workers" \
      --qed-leaf "$QED_LEAF" --validate-lean --output-dir "$OUTROOT/$arm" --resume
  ) > "$SCRATCH/qedai-compare-$SLURM_JOB_ID-$arm.log" 2>&1 &
  ARM_PIDS+=($!)
  ARM_NAMES+=("$arm")
}

ARM_PIDS=()
ARM_NAMES=()
for arm in $ARMS; do
  run_arm "$arm"
  echo "started $arm (log $SCRATCH/qedai-compare-$SLURM_JOB_ID-$arm.log)"
done
# Watchdog: a model server that stops answering used to leave the arms running and
# recording instant failures for hours (job 12556).  Three failed health checks in a
# row (about two minutes) stop the arms; the job then exits with an error.
DOWN_FLAG=$SCRATCH/qedai-compare-$SLURM_JOB_ID.serverdown
rm -f "$DOWN_FLAG"
(
  fails=0
  while sleep 30; do
    bad=""
    for index in ${PORTS[@]+"${!PORTS[@]}"}; do
      curl -sf -m 20 "http://localhost:${PORTS[$index]}/health" > /dev/null || bad="$bad ${NAMES[$index]}"
    done
    if [ -n "$bad" ]; then fails=$((fails + 1)); else fails=0; fi
    if [ "$fails" -ge 3 ]; then
      echo "SERVER DOWN:$bad at $(date '+%m-%d %H:%M'); stopping the arms" | tee "$DOWN_FLAG"
      kill "${ARM_PIDS[@]}" 2>/dev/null
      exit 0
    fi
  done
) &
WATCHDOG_PID=$!
for index in "${!ARM_PIDS[@]}"; do
  wait "${ARM_PIDS[$index]}"
  echo "${ARM_NAMES[$index]} exit code: $?"
done
kill "$WATCHDOG_PID" 2>/dev/null
if [ -f "$DOWN_FLAG" ]; then
  echo "benchmark stopped: $(cat "$DOWN_FLAG")"
  echo "Remove the zero-token failed records of the affected arms, then resubmit to resume."
  exit 1
fi
"$PY" scripts/compare_runs.py "$OUTROOT" --markdown "$OUTROOT/comparison.md" || true
echo "benchmark exit code: 0"
