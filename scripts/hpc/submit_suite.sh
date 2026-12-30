#!/bin/bash
# Queue the benchmark suite so the runs execute one after another.
#   DRY=1 bash scripts/hpc/submit_suite.sh          # print the plan, submit nothing
#   bash scripts/hpc/submit_suite.sh                # both model setups, every benchmark
#   CONFIGS=portfolio bash scripts/hpc/submit_suite.sh
#   AFTER=11889 bash scripts/hpc/submit_suite.sh    # wait for a job that is already running
#   RUNS="lean-eval:v1 arxivlean:0926" bash scripts/hpc/submit_suite.sh
#
# Each run waits for the previous one to end (any outcome), so they never
# compete for GPUs.  "portfolio" is Goedel + Kimina + Qwen on four GPUs
# (run_portfolio.sbatch); "glm" is GLM + Goedel + Kimina on the whole node
# (run_glm.sbatch).  Runs resume: a run whose output folder is already complete
# finishes in minutes, so the ProofBench entry only completes what is missing.
# Prepare the benchmarks first: scripts/hpc/prepare_benchmarks.sh.

set -uo pipefail
cd "${QEDAI_DIR:-$HOME/QEDAI}" || exit 1
CONFIGS=${CONFIGS:-"portfolio glm"}
RUNS=${RUNS:-"arxivlean:all lean-eval:v1 formal-conjectures:FC100SolvedSet1 formal-conjectures:FC100SolvedSet2 formal-conjectures:FC100OpenSet1 formal-conjectures:FC100OpenSet2 proofbench:"}
PARTITION=${PARTITION:-gpu64long}
TIME=${TIME:-3-00:00:00}
PROBLEM_TIMEOUT=${PROBLEM_TIMEOUT:-1800}
PROVER_TIME_BUDGET=${PROVER_TIME_BUDGET:-1200}
WORKERS=${WORKERS:-2}
AFTER=${AFTER:-}
DRY=${DRY:-0}

targets() {  # benchmark subset -> number of targets (from the adapters, 2026-11-15)
  case "$1:$2" in
    arxivlean:all|arxivlean:) echo 193 ;;
    arxivlean:0326) echo 41 ;;
    arxivlean:0626) echo 46 ;;
    arxivlean:0926) echo 106 ;;
    lean-eval:v1|lean-eval:) echo 107 ;;
    formal-conjectures:FC100SolvedSet1|formal-conjectures:) echo 93 ;;
    formal-conjectures:FC100SolvedSet2) echo 86 ;;
    formal-conjectures:FC100OpenSet1) echo 81 ;;
    formal-conjectures:FC100OpenSet2) echo 100 ;;
    proofbench:*) echo 116 ;;
    *) echo 0 ;;
  esac
}

previous=$AFTER
total_hours=0
printf "%-10s %-20s %-16s %8s %18s\n" config benchmark subset targets "worst case (h)"
for config in $CONFIGS; do
  script="scripts/hpc/run_$config.sbatch"
  [ -f "$script" ] || { echo "no job script $script"; exit 1; }
  for run in $RUNS; do
    benchmark=${run%%:*}
    subset=${run#*:}
    count=$(targets "$benchmark" "$subset")
    hours=$(( (count * PROBLEM_TIMEOUT + WORKERS * 3600 - 1) / (WORKERS * 3600) ))
    total_hours=$((total_hours + hours))
    printf "%-10s %-20s %-16s %8s %18s\n" "$config" "$benchmark" "${subset:--}" "$count" "$hours"
    [ "$DRY" = 1 ] && continue
    dependency=()
    [ -n "$previous" ] && dependency=(--dependency="afterany:$previous")
    job=$(sbatch --parsable --partition="$PARTITION" --time="$TIME" ${dependency[@]+"${dependency[@]}"} \
      --export="ALL,BENCHMARK=$benchmark,SUBSET=$subset,PROBLEM_TIMEOUT=$PROBLEM_TIMEOUT,PROVER_TIME_BUDGET=$PROVER_TIME_BUDGET,WORKERS=$WORKERS" \
      "$script") || { echo "sbatch failed for $config $run"; exit 1; }
    echo "  submitted job $job${previous:+ (after $previous)}"
    previous=$job
  done
done
echo "worst case in total: $total_hours hours if every problem uses its full $PROBLEM_TIMEOUT s; usually much less."
