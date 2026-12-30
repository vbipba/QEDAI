#!/bin/bash
#SBATCH --job-name=qedai-glm
#SBATCH --partition=gpu64short
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/%u/qedai-glm-%j.log
#
# A Lean benchmark with all three model families on one whole node (six GPUs):
#   GPU 0-3  GLM-4.6-FP8           planner, DPPS proposals, plan repair (tensor parallel)
#   GPU 4    Goedel-Prover-V2-32B  whole-proof prover 1 (and partial completion)
#   GPU 5    Kimina-Prover-72B     whole-proof prover 2, weights quantised to FP8 at load
# Kimina in BF16 needs two GPUs, which would make seven; vLLM's on-the-fly FP8
# quantisation fits it on one H200 at a small, unmeasured accuracy cost.
#
# Run any QEDAI benchmark from the checkout:
#   sbatch scripts/hpc/run_glm.sbatch                                        # ProofBench, all problems
#   BENCHMARK=lean-eval sbatch scripts/hpc/run_glm.sbatch                    # Lean Eval v1
#   BENCHMARK=arxivlean SUBSET=0926 sbatch scripts/hpc/run_glm.sbatch        # one ArXivLean release
#   BENCHMARK=formal-conjectures SUBSET=FC100OpenSet1 sbatch scripts/hpc/run_glm.sbatch
#   DIFFICULTY=calibration sbatch scripts/hpc/run_glm.sbatch                 # ProofBench group
#   IDS=P013,P014 OUT=benchmark_results/proofbench/p013-p014 sbatch scripts/hpc/run_glm.sbatch
# Every benchmark runs inside its own Lean project (ROOT) with the REPL built
# for that project's toolchain (scripts/hpc/prepare_benchmarks.sh).
# Resubmitting with the same OUT resumes where the previous job stopped.
# This job takes the whole node, so nothing else of yours runs beside it.

set -uo pipefail
SCRATCH=${SCRATCH_DIR:-/scratch/$USER}
MODELS=${MODELS_DIR:-$SCRATCH/models}
GLM=${GLM:-$MODELS/GLM-4.6-FP8}
GOEDEL=${GOEDEL:-$MODELS/Goedel-Prover-V2-32B}
KIMINA=${KIMINA:-$MODELS/Kimina-Prover-72B}
BENCHMARK=${BENCHMARK:-proofbench}
SUBSET=${SUBSET:-}
IDS=${IDS:-}
DIFFICULTY=${DIFFICULTY:-all}          # ProofBench only: calibration, research, open, ...
case "$BENCHMARK" in
  proofbench|arxivlean) ROOT=${ROOT:-$HOME/ProofBench} ;;   # ArXivLean uses ProofBench's Lean 4.34.1 + Mathlib
  formal-conjectures)   ROOT=${ROOT:-$HOME/formal-conjectures} ;;
  lean-eval)            ROOT=${ROOT:-$HOME/lean-eval} ;;
  *) echo "unknown BENCHMARK=$BENCHMARK (proofbench, arxivlean, formal-conjectures, lean-eval)"; exit 1 ;;
esac
VERSION=$(sed -E 's/.*:v?//' "$ROOT/lean-toolchain" | tr -d '[:space:]')
REPL=${REPL:-$SCRATCH/lean-repl-$VERSION/.lake/build/bin/repl}
LABEL=${SUBSET:-${IDS:+ids}}
LABEL=${LABEL:-$DIFFICULTY}
PROBLEM_TIMEOUT=${PROBLEM_TIMEOUT:-3600}
PROVER_TIME_BUDGET=${PROVER_TIME_BUDGET:-1500}
WORKERS=${WORKERS:-2}
OUT=${OUT:-benchmark_results/$BENCHMARK/glm-portfolio-$LABEL}

BASE=$((10000 + SLURM_JOB_ID % 20000))
GLM_PORT=$BASE
GOEDEL_PORT=$((BASE + 1))
KIMINA_PORT=$((BASE + 2))

export PATH="$SCRATCH/envs/vllm/bin:$HOME/.elan/bin:$PATH"
cd "${QEDAI_DIR:-$HOME/QEDAI}" || exit 1
echo "QEDAI $(git rev-parse --short HEAD), $BENCHMARK in $ROOT (Lean $VERSION), selection ${IDS:-${SUBSET:-$DIFFICULTY}}, output $OUT"
nvidia-smi -L

for model in "$GLM" "$GOEDEL" "$KIMINA"; do
  [ -f "$model/config.json" ] || { echo "model folder missing or incomplete: $model"; exit 1; }
done
[ -x "$REPL" ] || { echo "Lean REPL not built: $REPL"; exit 1; }

PIDS=()
NAMES=()
start_server() {  # name gpus port model [vllm flags...]
  local name=$1 gpus=$2 port=$3 model=$4
  shift 4
  CUDA_VISIBLE_DEVICES=$gpus vllm serve "$model" --port "$port" "$@" \
    > "$SCRATCH/vllm-$name-$SLURM_JOB_ID.log" 2>&1 &
  PIDS+=($!)
  NAMES+=("$name")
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

start_server glm 0,1,2,3 $GLM_PORT "$GLM" --served-model-name glm-4.6 \
  --tensor-parallel-size 4 --max-model-len 65536 --reasoning-parser glm45
start_server goedel 4 $GOEDEL_PORT "$GOEDEL" --served-model-name Goedel-LM/Goedel-Prover-V2-32B \
  --max-model-len 40960 --dtype bfloat16
start_server kimina 5 $KIMINA_PORT "$KIMINA" --served-model-name AI-MO/Kimina-Prover-72B \
  --quantization fp8 --max-model-len 40960
trap 'kill "${PIDS[@]}" 2>/dev/null' EXIT

wait_ready $GLM_PORT 0 && wait_ready $GOEDEL_PORT 1 && wait_ready $KIMINA_PORT 2 || exit 1
echo "all vLLM servers are up"

export QEDAI_MODEL_NAME=glm-4.6
export QEDAI_MODEL_ENDPOINT=http://localhost:$GLM_PORT/v1
export OPENAI_API_KEY=EMPTY
# GLM-4.6 thinks by default (GLM-4.5 README); schema answers need the budget.
export QEDAI_MODEL_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
export QEDAI_PROVER_MODEL_NAME=Goedel-LM/Goedel-Prover-V2-32B
export QEDAI_PROVER_ENDPOINT=http://localhost:$GOEDEL_PORT/v1
export QEDAI_PROVER_API_KEY=EMPTY
export QEDAI_PROVER_CONTEXT_TOKENS=40960
export QEDAI_PROVER_TIME_BUDGET=$PROVER_TIME_BUDGET
export QEDAI_PROVER2_MODEL_NAME=AI-MO/Kimina-Prover-72B
export QEDAI_PROVER2_ENDPOINT=http://localhost:$KIMINA_PORT/v1
export QEDAI_PROVER2_TEMPERATURE=0.6
export QEDAI_PROVER2_MAX_TOKENS=16384
export QEDAI_PROVER2_CONTEXT_TOKENS=40960
export QEDAI_LEAN_REPL_BIN=$REPL
export QEDAI_LEAN_REPL_POOL=4
export QEDAI_LEAN_TIMEOUT=600
export QEDAI_DPPS_COMPUTE_BUDGET=3000
export QEDAI_MAX_SUBGOALS=6
export QEDAI_GIT_COMMIT=$(git rev-parse HEAD)

SELECT=()
[ -n "$IDS" ] && SELECT+=(--ids "$IDS")
[ -n "$SUBSET" ] && SELECT+=(--subset "$SUBSET")
[ "$BENCHMARK" = proofbench ] && [ -z "$IDS" ] && SELECT+=(--difficulty "$DIFFICULTY")
"$SCRATCH/envs/qedai/bin/python" -m benchmarks.proofbench --benchmark "$BENCHMARK" --root "$ROOT" ${SELECT[@]+"${SELECT[@]}"} \
  --attempts 1 --budget-profile economy --max-iterations 2 \
  --problem-timeout "$PROBLEM_TIMEOUT" --final-verification-timeout 900 --workers "$WORKERS" \
  --validate-lean --output-dir "$OUT" --resume
echo "benchmark exit code: $?"
