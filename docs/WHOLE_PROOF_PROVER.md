# Whole-proof prover (Goedel-Prover-V2)

QEDAI can try a specialised whole-proof model on the root theorem before the
planner / PGTM / DPPS search runs. The step is off unless
`QEDAI_PROVER_MODEL_NAME` is set.

## What it does

1. After Step 1 (autoformalization, or the locked benchmark statement), the
   root theorem is sent to the prover in Goedel-Prover-V2's own prompt format.
2. `QEDAI_PROVER_SAMPLES` replies are sampled. Only the last ` ```lean4 ` block
   of each reply is used; `<think>` text and earlier drafts are ignored.
3. Each failed candidate gets up to `QEDAI_PROVER_REVISIONS` self-correction
   turns that replay the conversation with the Lean errors, in the format of
   the Goedel-Prover-V2 reference pipeline.
4. The first candidate Lean accepts is returned as the result. If none is
   accepted, the normal pipeline (planning, PGTM, DPPS, convergence, Pareto,
   SERA-VGP) runs exactly as before.

## Trust boundary

The model's output is never compiled as written. QEDAI keeps only the proof
body and any helper `theorem` / `lemma` declarations, and puts them under the
trusted preamble and theorem statement. A reply is refused without compiling
when it restates the theorem differently, adds any other command before the
theorem (`def`, `notation`, `instance`, `namespace`, ...), or contains
`sorry`, `admit`, `axiom`, `unsafe` or `native_decide`. Accepted candidates go
through the same `LeanVerificationStep` as every other proof, and the
benchmark runner still re-verifies the final source independently.

## Serving the model

Any OpenAI-compatible server works. With vLLM, for example:

```bash
vllm serve Goedel-LM/Goedel-Prover-V2-32B --port 8001 --max-model-len 40960
```

The 32B model needs about one 80 GB GPU in bf16. Its published scores were
measured on Lean 4.9; this repository pins a newer Lean and Mathlib, so some
proofs will fail on renamed lemmas until a revision turn fixes them.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `QEDAI_PROVER_MODEL_NAME` | empty (step off) | Served model name, e.g. `Goedel-LM/Goedel-Prover-V2-32B` |
| `QEDAI_PROVER_ENDPOINT` | main endpoint | OpenAI-compatible base URL |
| `QEDAI_PROVER_API_KEY` | main key | Key for that endpoint (`EMPTY` for vLLM) |
| `QEDAI_PROVER_SAMPLES` | 4 | First-round samples per theorem |
| `QEDAI_PROVER_REVISIONS` | 2 | Self-correction rounds per failed sample |
| `QEDAI_PROVER_MAX_TOKENS` | 32768 | Output limit per reply |
| `QEDAI_PROVER_CONTEXT_TOKENS` | 40960 | Server context length; set to `--max-model-len` |
| `QEDAI_PROVER_TEMPERATURE` | 1.0 | Sampling temperature (top-p is 0.95) |
| `QEDAI_PROVER_TIME_BUDGET` | 900 | Seconds the step may use per problem |
| `QEDAI_PROVER_VERIFY_PARALLELISM` | 2 | Concurrent Lean checks |
| `QEDAI_PROVER_EXTRA_BODY` | empty | JSON fields added to every prover request, e.g. `{"chat_template_kwargs": {"enable_thinking": false}}` for GLM; `QEDAI_PROVER<n>_EXTRA_BODY` for further provers (not inherited) |

Keep `QEDAI_PROVER_TIME_BUDGET` well under the benchmark's `--problem-timeout`
(1800 s by default) so the search pipeline still has time after a failure.

## Per-job models

The formalizer, planner and DPPS tactic search can each use their own model:
`QEDAI_<ROLE>_MODEL_NAME`, `QEDAI_<ROLE>_MODEL_ENDPOINT` and
`QEDAI_<ROLE>_API_KEY`, where `<ROLE>` is `FORMALIZER`, `PLANNER` or `DPPS`.
Anything unset falls back to `QEDAI_MODEL_NAME`, `QEDAI_MODEL_ENDPOINT` and
`OPENAI_API_KEY`. The `model_name` argument of `solve_problem` still overrides
all three for a single request.

## Prover portfolio and prompt profiles

Up to four provers can run side by side.  The first is configured with
`QEDAI_PROVER_*` as above; further ones with `QEDAI_PROVER2_*`,
`QEDAI_PROVER3_*`, `QEDAI_PROVER4_*` (`MODEL_NAME` and `ENDPOINT` required;
`API_KEY`, `SAMPLES`, `REVISIONS`, `MAX_TOKENS`, `CONTEXT_TOKENS`,
`TEMPERATURE`, `TIME_BUDGET`, `VERIFY_PARALLELISM`, `PROMPT_PROFILE` optional,
falling back to the first prover's values).  All provers attack the root
theorem concurrently; the first proof Lean verifies wins and the others are
cancelled.  The first prover also does partial-proof completion.

Each prover is prompted in the format it was trained on, chosen from the model
name or forced with `QEDAI_PROVER<n>_PROMPT_PROFILE`:

| Profile | Models | First round | Correction round |
|---|---|---|---|
| `goedel` | Goedel-Prover-V2 | Goedel's "Complete the following Lean 4 code" with `:= by sorry` | Goedel's revision prompt with `<error>` markers |
| `kimina` | Kimina-Prover | system "You are an expert in mathematics and proving theorems in Lean 4.", then "Think about and solve the following problem step by step in Lean 4." with `# Problem:` (the informal statement) and `# Formal statement:` ending at `:= by` (AI-MO/Kimina-Prover-72B model card) | the formatted Lean errors alone as a user turn, at most three, each with message and a numbered five-line snippet (Kimina demo `create_tool_message`; the command-line verifier has no infotree, so goal states come only from Lean's own messages) |
| `generic` | chat models without a prover format: GLM, Qwen, GPT, Claude, ... (names containing `glm`, `qwen`, ... but not `prover`) | an explicit instruction: the statement with `:= by sorry`, the informal statement, keep everything as given, no sorry/admit/axiom/unsafe/native_decide/stop, end with one complete ```lean4 block | Lean's errors with `<error>` markers and a request for the corrected complete code |

`QEDAI_PIPELINE_MODE=prover-only` stops after this step: the configured
prover(s) alone, the baseline of [MODEL_VS_QEDAI.md](MODEL_VS_QEDAI.md).

Kimina's card recommends temperature 0.6 and top-p 0.95; the job scripts set
`QEDAI_PROVER2_TEMPERATURE=0.6`.  Telemetry adds per-prover counters
`prover_<slug>_verified`, `_samples`, `_lean_checks` and `cancelled_provers`,
and records carry `whole_proof_model`, so `scripts/component_report.py` splits
passes by prover.

## GLM and other reasoning models as the main model

`QEDAI_MODEL_EXTRA_BODY` (per role `QEDAI_<ROLE>_EXTRA_BODY`) adds JSON fields to
every OpenAI-compatible request of the main model.  GLM-4.6 thinks by default,
which spends the 4000-token reply budget of schema answers, so the GLM job sets
`{"chat_template_kwargs": {"enable_thinking": false}}` (the switch documented in
the GLM-4.5 repository for vLLM).

## Telemetry

Benchmark records gain a `whole_proof` entry in `component_metrics` (calls,
samples, Lean checks, refused candidates, revision rounds, verified, seconds),
and the manifest records the prover and per-job model settings. A proof found
by this step reports `strategy.planning_strategy = "whole_proof"` and
`iterations = 0`.
