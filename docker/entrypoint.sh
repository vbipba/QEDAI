#!/bin/bash
# QEDAI entrypoint: validate the pinned Lean boundary, then start services.
set -euo pipefail

echo "============================================================"
echo "  QEDAI startup"
echo "============================================================"

echo "[lean] Checking Lean 4 toolchain..."
lean --version || { echo "ERROR: lean not found on PATH"; exit 1; }
lake --version || { echo "ERROR: lake not found on PATH"; exit 1; }

# Validate the actual mounted cache. A stale or empty named volume must fail
# before the API claims to be healthy.
echo "[lean] Checking Mathlib trust boundary..."
cd /app
lake env lean tests/lean/sera_mathlib_smoke.lean

echo "------------------------------------------------------------"
echo "  Starting backend  (FastAPI)  on :7860"
echo "  Starting frontend (Gradio)   on :8080"
echo "------------------------------------------------------------"

exec supervisord -n -c /etc/supervisor/conf.d/qedai.conf
