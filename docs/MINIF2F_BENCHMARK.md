# QEDAI miniF2F Lean 4 benchmark

This benchmark evaluates the canonical `QEDAIOrchestrator` with Lean as the
only proof-acceptance authority. It is resumable, containerized, and designed
to prevent statement drift and solution leakage.

## Benchmark contract

- Dataset: `AI-MO/minif2f_test`
- Pinned revision: `5def318348521dfc34875045a9ecddf729a2b49f`
- Split: 244 held-out test problems
- Default mode: `formal`
- Mathlib compatibility profile:
  `qedai-mathlib-v4.30-bigop-complex-norm-v1`
- Acceptance: QEDAI reports success, the final theorem declaration matches the
  pinned reference declaration, and an evaluator-side independent check of the
  exact final source passes strict Lean verification without `sorry`, `admit`,
  `axiom`, `unsafe`, or `native_decide`. The evaluator does not trust the
  pipeline's success flag by itself.

The loader removes the dataset's `informal_proof`/`nl_proof` solution column
immediately. It never sends that solution to the LLM, PGTM, DPPS, repair
controller, logs, or result files.

The pinned dataset predates this branch's Mathlib version. The loader records
and applies two syntax/API-equivalent ports before evaluation: legacy
`∑/∏ ... in ...` binders become current membership binders, and the removed
`Complex.abs` name becomes the equivalent real-valued `norm`. The theorem
declaration guard is computed after this versioned port, and the manifest
records per-run transform counts. No hypothesis or target proposition is
weakened.

`formal` mode supplies miniF2F's trusted Lean theorem to the Proof Planner and
therefore measures proof generation. This is the comparable miniF2F track.
`end-to-end` mode starts from the natural-language statement and also measures
autoformalization. An end-to-end attempt is counted only when its final theorem
matches the reference declaration; compiling an easier or different theorem
is not a pass.

## Model and cost configuration

QEDAI is an orchestration architecture, not a standalone model checkpoint. A
run is not reproducible unless the underlying model is named explicitly.

Copy `.env.example` to `.env` and set at least:

```text
QEDAI_MODEL_NAME=<exact model or served checkpoint name>
QEDAI_MODEL_ENDPOINT=<OpenAI-compatible endpoint>
OPENAI_API_KEY=<secret or provider token>
```

For cost reporting, set the prices that apply to that exact model at run time:

```text
QEDAI_BENCH_INPUT_PRICE_PER_MILLION=<USD>
QEDAI_BENCH_OUTPUT_PRICE_PER_MILLION=<USD>
```

Prices are never guessed. If the provider does not return token metadata, the
report marks token coverage as incomplete rather than inventing a cost.

## Local workflow

Install the benchmark-only dependencies:

```bash
pip install -r requirements-benchmark.txt
```

Validate the pinned dataset without initializing QEDAI or calling an LLM:

```bash
python -m benchmarks.minif2f \
  --split test \
  --validate-lean \
  --dry-run \
  --output-dir benchmark_results/minif2f/dataset-check
```

The maintained AI-MO dataset has no validation split. For an optional provider
connectivity diagnostic, run a fixed 10-problem subset and do not tune prompts,
retrieval, or search settings from its outcomes:

```bash
python -m benchmarks.minif2f \
  --split test \
  --mode formal \
  --limit 10 \
  --attempts 1 \
  --budget-profile smoke \
  --max-iterations 1 \
  --output-dir benchmark_results/minif2f/nonofficial-smoke
```

Run the complete held-out benchmark only after the smoke report is healthy:

```bash
python -m benchmarks.minif2f \
  --split test \
  --mode formal \
  --attempts 1 \
  --budget-profile standard \
  --workers 1 \
  --output-dir benchmark_results/minif2f/test-pass1
```

Interrupted runs are append-only and resumable:

```bash
python -m benchmarks.minif2f \
  --split test \
  --mode formal \
  --attempts 1 \
  --budget-profile standard \
  --output-dir benchmark_results/minif2f/test-pass1 \
  --resume
```

Increase `--workers` only after confirming the model provider's rate limits and
the host's RAM/CPU capacity. Each worker owns an independent orchestrator; the
adaptive PGTM and SERA memories are reset between attempts so test problems do
not train later test problems.

## Docker workflow

Build the dedicated one-shot image. The production API image does not include
the benchmark-only Arrow packages.

```bash
QEDAI_GIT_COMMIT=$(git rev-parse HEAD) \
docker compose --profile benchmark build qedai-benchmark
```

Dataset-only container check:

```bash
docker compose --profile benchmark run --rm qedai-benchmark \
  --split test --validate-lean --dry-run \
  --output-dir /app/benchmark_results/minif2f/docker-check
```

Optional non-official provider smoke run:

```bash
docker compose --profile benchmark run --rm qedai-benchmark \
  --split test --mode formal --limit 10 --attempts 1 \
  --budget-profile smoke --max-iterations 1 \
  --output-dir /app/benchmark_results/minif2f/nonofficial-smoke
```

The container mounts `./data` for the Hugging Face/model caches and PGTM vector
store, and `./benchmark_results` for reports. API keys remain in the untracked
`.env` file or the host's secret manager.

## F1MATHE deployment gate

The deployment target supplied for this experiment is the Ubuntu host
`hephaistos` (account `bajpai`). The repository intentionally stores no SSH
credential or provider secret, so deployment is launched from an authorized
terminal on that host and secrets remain in its untracked `.env` or secret
manager.

On any Docker-capable Linux host, the safe sequence is:

1. Check out the exact QEDAI commit and record it in `QEDAI_GIT_COMMIT`.
2. Inject `.env` through the host secret manager; never bake credentials into
   the image.
3. Build `qedai:minif2f` and run the dataset-only check.
4. Optionally run the fixed 10-problem non-official smoke subset.
5. Inspect the report and model/API failure rate.
6. Freeze configuration, then run the complete held-out test split once.

On the `hephaistos` Ubuntu host these stages are wrapped by:

```bash
bash scripts/f1mathe_minif2f.sh validate
bash scripts/f1mathe_minif2f.sh smoke
QEDAI_CONFIRM_FULL_RUN=YES bash scripts/f1mathe_minif2f.sh full
```

The full action has an explicit confirmation gate because it can create
material provider cost. Use `resume` after an interruption; completed JSONL
attempts are not repeated.

If F1MATHE accepts registry images rather than Git checkouts, tag and push the
same `benchmark` target to its approved registry. Do not launch a paid full
test until the dataset and provider-connectivity gates pass.

## Outputs and performance matrix

Each output directory contains:

- `manifest.json`: model, dataset revision, QEDAI/Mathlib/Lean versions, search
  budget, prices, selection, and dirty-worktree status;
- `attempts.jsonl`: append-only per-attempt outcomes for safe resume;
- `proofs/`: generated Lean sources, when present;
- `summary.json`: complete machine-readable metrics;
- `performance_matrix.csv`: overall and per-category metrics;
- `performance_report.md`: human-readable matrix and failure breakdown.

The matrix reports pass@k, solve rate with a 95% Wilson interval, exact
statement-match rate, pipeline success, SERA recoveries, latency, iterations,
token coverage, estimated cost, and structured failure categories. A report is
marked official-score eligible only for a complete run over the pinned 244
problem held-out test split in `formal` mode.
