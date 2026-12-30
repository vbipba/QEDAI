# QEDAI miniF2F research evaluation protocol

This protocol defines the results that may be reported as experimental evidence
for QEDAI. A readiness check is not a model score. A score is reported only
after every scheduled attempt has a recorded outcome and the returned proof has
passed the independent Lean gate.

## 1. Frozen experiment identity

Record these values in `manifest.json` and in the paper's supplementary table:

| Field | Required value |
|---|---|
| Repository branch | `QEDAI_Experiment_PGTM` |
| QEDAI commit | Exact Git commit; dirty worktree is not acceptable |
| Dataset | `AI-MO/minif2f_test` |
| Dataset revision | `5def318348521dfc34875045a9ecddf729a2b49f` |
| Evaluation split | Held-out `test`, 244 problems |
| Lean toolchain | Exact `lean-toolchain` value |
| Mathlib revision | Exact `lake-manifest.json` revision |
| Model | Exact provider/checkpoint name and endpoint type |
| Decoding | Temperature, top-p, seed, maximum output tokens |
| QEDAI budget | DPPS, convergence, Pareto and SERA limits |
| Hardware | CPU/GPU, RAM, operating system, worker count |

Do not report a result if the model name, checkpoint, dataset revision, or
Lean/Mathlib revision is missing.

## 2. Primary and secondary tracks

The primary comparable track is `formal` mode. It supplies the locked Lean
theorem statement and measures proof search through Proof Planner → PGTM → DPPS
→ Convergence Matcher → Pareto Filter → Lean → SERA-VGP. Autoformalization is
not mixed into this score.

Run `end-to-end` as a separate secondary track. It starts from natural
language and measures both autoformalization and proof search. Its score must
not be combined with the formal track.

The loader removes informal solution columns. The final theorem declaration is
compared with the pinned reference declaration, so proving an easier or altered
statement is not a pass.

## 3. Required runs

First execute one fixed 10-problem smoke run to detect provider, Docker, Lean
and timeout errors. This smoke run is diagnostic and is not a paper result.

Then execute the complete 244-problem `formal` test split:

- `attempts=1` for the primary pass@1 result;
- `attempts=5` or `attempts=10` with independently seeded runs for pass@5 or
  pass@10;
- one fixed worker configuration per experiment;
- no adaptive memory shared between test problems;
- no tuning on the held-out test split.

If a run is interrupted, resume the same output directory. Never delete failed
records or replace them with reruns without incrementing the attempt number.

## 4. Pass criteria

An attempt is a pass only when all conditions hold:

1. QEDAI reports pipeline success.
2. The final theorem declaration matches the locked reference declaration.
3. The exact returned Lean source passes a fresh strict Lean verification.
4. No `sorry`, `admit`, `axiom`, `unsafe`, or `native_decide` occurs in the
   executable proof source.
5. Lean reports zero errors and zero remaining goals.

The evaluator performs the final independent Lean check. A pipeline success
flag alone is not sufficient evidence.

## 5. Paper performance matrix

Report overall and per-category rows with numerator and denominator:

| Metric | Definition |
|---|---|
| Solve rate | Problems with at least one valid attempt / complete problems |
| pass@1, pass@5, pass@10 | Standard pass-at-k estimator over independent attempts |
| 95% confidence interval | Wilson interval for solve rate |
| Statement-match rate | Attempts preserving the locked theorem declaration |
| Independent Lean-pass rate | Attempts accepted by the fresh verifier |
| Pipeline-success rate | Attempts accepted by QEDAI before evaluator recheck |
| SERA recovery rate | Successful attempts requiring SERA repair / successful attempts |
| Mean and P95 latency | Wall-clock time per attempt |
| Mean iterations | Outer QEDAI iterations per attempt |
| Token usage | Input/output/total tokens, with coverage percentage |
| Cost | Provider-reported price calculation; otherwise `N/A` |
| Failure taxonomy | Configuration, API, timeout, Lean, planning, retrieval, repair and search failures |

Always report incomplete coverage separately. A partial run must not be
presented as a full 244-problem score.

## 6. Recommended ablations

For a research claim about orchestration, use the same model, prompt, budget,
hardware and dataset for:

1. LLM-only baseline;
2. LLM + PGTM;
3. LLM + PGTM + DPPS;
4. LLM + PGTM + DPPS + Convergence/Pareto;
5. Full QEDAI including SERA-VGP.

The principal claim should be supported by solve rate, pass@k and verifier
failure reduction, not by LLM confidence alone.

## 7. F1MATHE execution sequence

After the exact commit is available on `hephaistos`:

```bash
bash scripts/f1mathe_minif2f.sh validate
bash scripts/f1mathe_minif2f.sh smoke
QEDAI_CONFIRM_FULL_RUN=YES bash scripts/f1mathe_minif2f.sh full
```

For pass@5 or pass@10, repeat with independent seeds and separate output
directories, or extend the runner configuration to schedule those attempts.
The generated `performance_matrix.csv`, `performance_report.md`,
`summary.json`, `manifest.json` and `attempts.jsonl` are the experiment record.
