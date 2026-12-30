#!/bin/bash
# One-screen progress view of your QEDAI benchmark jobs on the cluster.
#   bash scripts/hpc/status.sh
# Shows the SLURM queue, every benchmark run updated in the last two days with
# problems done / planned and passes, and the newest progress lines of the
# three most recent job logs.

SCRATCH=${SCRATCH_DIR:-/scratch/$USER}
PY=${PY:-$SCRATCH/envs/qedai/bin/python}
cd "${QEDAI_DIR:-$HOME/QEDAI}" || exit 1

echo "== SLURM queue"
squeue -u "$USER" -o "%.10i %.22j %.9T %.11M %R"

echo
echo "== runs updated in the last 2 days (done/planned, passed)"
find benchmark_results -name attempts.jsonl -mtime -2 2>/dev/null | sort | while read -r attempts; do
  run=$(dirname "$attempts")
  done_count=$(grep -c . "$attempts")
  passed=$(grep -c '"benchmark_success": true' "$attempts")
  planned=$("$PY" -c "import json,sys; print(len(json.load(open(sys.argv[1]))['problem_keys']))" "$run/manifest.json" 2>/dev/null || echo "?")
  printf "  %-58s %4s/%-4s %4s passed   last record %s\n" "$run" "$done_count" "$planned" "$passed" \
    "$(date -r "$attempts" '+%m-%d %H:%M')"
done

echo
echo "== newest job logs"
for log in $(ls -t "$SCRATCH"/qedai-*.log 2>/dev/null | head -3); do
  echo "-- $log (modified $(date -r "$log" '+%m-%d %H:%M'))"
  grep -E "^\[[0-9]+/[0-9]+\]|benchmark exit code|vLLM servers are up|exited early|not ready|Toolchain:|Benchmark failed|missing or incomplete|not built" "$log" | tail -4
done
