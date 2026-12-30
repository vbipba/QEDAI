#!/usr/bin/env bash
set -euo pipefail

# Reproducible miniF2F entrypoint for the F1MATHE/hephaistos Ubuntu host.
# Usage: bash scripts/f1mathe_minif2f.sh build|validate|smoke|full|resume

action="${1:-validate}"
case "${action}" in
  build|validate|smoke|full|resume) ;;
  *)
    echo "Usage: bash scripts/f1mathe_minif2f.sh build|validate|smoke|full|resume" >&2
    exit 2
    ;;
esac

command -v git >/dev/null || { echo "git is required" >&2; exit 2; }
command -v docker >/dev/null || { echo "Docker is required" >&2; exit 2; }
docker compose version >/dev/null

repo_root="$(git rev-parse --show-toplevel)"
cd "${repo_root}"

export QEDAI_GIT_COMMIT="$(git rev-parse HEAD)"
image_service="qedai-benchmark"
result_root="/app/benchmark_results/minif2f"

build_image() {
  docker compose --profile benchmark build "${image_service}"
}

require_model_config() {
  if [[ -z "${QEDAI_MODEL_NAME:-}" ]] && \
     ! grep -Eq '^QEDAI_MODEL_NAME=.+$' .env 2>/dev/null; then
    echo "Set QEDAI_MODEL_NAME in the environment or untracked .env file." >&2
    exit 2
  fi
}

case "${action}" in
  build)
    build_image
    ;;
  validate)
    build_image
    docker compose --profile benchmark run --rm "${image_service}" \
      --split test --validate-lean --dry-run \
      --output-dir "${result_root}/f1mathe-validation"
    ;;
  smoke)
    require_model_config
    build_image
    docker compose --profile benchmark run --rm "${image_service}" \
      --split test --mode formal --limit 10 --attempts 1 \
      --budget-profile smoke --max-iterations 1 \
      --output-dir "${result_root}/f1mathe-smoke"
    ;;
  full)
    require_model_config
    if [[ "${QEDAI_CONFIRM_FULL_RUN:-}" != "YES" ]]; then
      echo "Set QEDAI_CONFIRM_FULL_RUN=YES to authorize the paid 244-problem run." >&2
      exit 2
    fi
    build_image
    docker compose --profile benchmark run --rm "${image_service}" \
      --split test --mode formal --attempts 1 --budget-profile standard \
      --workers "${QEDAI_BENCH_WORKERS:-1}" \
      --output-dir "${result_root}/f1mathe-test-pass1"
    ;;
  resume)
    require_model_config
    docker compose --profile benchmark run --rm "${image_service}" \
      --split test --mode formal --attempts 1 --budget-profile standard \
      --workers "${QEDAI_BENCH_WORKERS:-1}" \
      --output-dir "${result_root}/f1mathe-test-pass1" --resume
    ;;
esac
