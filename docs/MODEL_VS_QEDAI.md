# Model alone vs QEDAI + model

The question: given a ProofBench target (the problem file up to its
`:= by sorry`), does wrapping a model in QEDAI solve more problems than the
model filling the `sorry` on its own?  Each model is run in two arms on the
same problems, the same hardware and the same verifier.

| Arm | Setting | What runs |
|---|---|---|
| `alone-<model>` | `QEDAI_PIPELINE_MODE=prover-only`, `QEDAI_PROVER_REVISIONS=0` | The model gets the statement in its own prompt format and writes whole proofs; nothing else. |
| `qedai-<model>` | `QEDAI_PIPELINE_MODE=full` | The same first-round proofs, then Lean-error revision rounds, then the fallback chosen by `FALLBACK`: `sketch` (default; [SKETCH_AND_PROVE.md](SKETCH_AND_PROVE.md)), `classic` (planner, PGTM, DPPS, partial completion, SERA) or `sketch+classic`. |
| `loop-<model>` (`glm` or `kimi`) | `QEDAI_PIPELINE_MODE=loop`, `LOOP_ROUNDS`, `LOOP_TIME_BUDGET` | The plain baseline of [ARCHITECTURE_V2.md](ARCHITECTURE_V2.md): that model alone writes a proof and repairs it with Lean's messages and notes on earlier repairs, round after round, with no prover and no QEDAI stage.  `compare_runs.py` reports it against `qedai-<model>` as a second baseline. |

Models: GLM-4.6 (generic prompt), Goedel-Prover-V2-32B (its model-card prompt)
and Kimina-Prover-72B (its model-card prompt, FP8 in both arms).  GLM is the
planner / DPPS model in every QEDAI arm, because the two prover models do not
follow the planner's instructions.

GLM writes its proofs with thinking off by default (`GLM_THINKING=off`,
16k-token replies).  With thinking on, 109 of 145 replies of the first run
(job 11901) came back empty: the thinking used up the 32k-token limit or the
25-minute prover budget before any answer.  `GLM_THINKING=on` restores it;
raise `PROVER_TIME_BUDGET` and `PROBLEM_TIMEOUT` with it.

## Imports

The problem files import narrow modules (P041: `Mathlib.Data.Finset.Basic`
and `Mathlib.Data.Fintype.Basic`), where `linarith`, `nlinarith`, `norm_num`,
`positivity` and `ring` do not exist: "unknown tactic" was the most common
error of Goedel and Kimina in job 11901.  ProofBench's rules let a solution
import Mathlib proper (and `ProofBench.Mathlib_Problems.*`), and the
statements are audited to compile under `import Mathlib`.  The comparison
therefore runs with `--extra-imports Mathlib` (`EXTRA_IMPORTS`, empty for the
files as written): the import joins the trusted header, so every arm and
every check sees it and the preamble guard expects it.  Before the arms start,
the job compiles each selected statement with the extra imports and prints
those that do not elaborate (a name clash with Mathlib would fail both arms).

## What is held equal

* The first round of the prover stage: `SAMPLES` proofs per problem (default 8)
  with identical prompt, temperature, token limit and prover time budget
  (1500 s).  The model-alone arm therefore *is* QEDAI's first stage; any problem
  it solves, QEDAI's first stage could solve with the same luck.
* The header: the problem's imports plus `EXTRA_IMPORTS` (default `Mathlib`).
* The verdict.  A problem counts as solved only when the final source compiles
  in a fresh `lake env lean`, keeps the target's statement and preamble, shows
  no "declaration uses `sorry`" warning, and `#print axioms` reports nothing
  beyond the permitted axioms.  Both arms go through the same runner.

## What is not held equal (report it)

* Compute.  The QEDAI arm spends more tokens and time; `compare_runs.py`
  prints mean and median tokens and seconds per problem for both arms.  For a
  compute-matched baseline, run the alone arm again with a larger `SAMPLES`
  (for example 32) and compare at similar token counts.
* GLM's help.  `qedai-goedel` and `qedai-kimina` also use GLM for planning, so
  their gain over the model alone is "QEDAI with GLM as orchestrator".
* Wall-clock.  All six arms share the three model servers, so seconds per
  problem are comparable within a job, not with other jobs.

## Running it (TU Freiberg HPC)

```bash
cd ~/QEDAI && git pull
sbatch scripts/hpc/run_compare.sbatch                                     # calibration + undergraduate
STAGE=research DIFFICULTY=research WORKERS=2 sbatch scripts/hpc/run_compare.sbatch
python scripts/compare_runs.py benchmark_results/proofbench/compare-calibration
```

miniF2F (test, 244 problems) runs through the same job with `BENCHMARK=minif2f`:
the arms use the QEDAI Lake project and its REPL, two problems in parallel per
arm, and read the dataset offline after one dry run has cached it and compiled
every reference statement.  Results go to
`benchmark_results/minif2f/compare-$STAGE/<arm>/` (`STAGE` defaults to `test`).

```bash
BENCHMARK=minif2f sbatch scripts/hpc/run_compare.sbatch
python scripts/compare_runs.py benchmark_results/minif2f/compare-test
```

ProofNet# (Lean 4 port of ProofNet, undergraduate mathematics, 186 test and 185
validation problems, pinned revision) runs the same way with
`BENCHMARK=proofnet` (`PN_SPLIT=test|valid`, results in
`benchmark_results/proofnet/compare-$PN_SPLIT/<arm>/`).  Every problem carries
its own header (`import Mathlib`, `open ...`) and five also define helper
`def`s; they stay in the trusted preamble.  The dataset is documented for Lean
4.7 to 4.16 and QEDAI's REPL is 4.30, so before the arms start the job compiles
every reference statement, one file per distinct header, and leaves those that
do not elaborate out of all arms (`statements-<split>/uncompilable_ids.txt`,
counted in the manifest as `excluded_statements`).  Report that count next to
the result: the denominator is then 186 minus the excluded statements, not 186.
`nl_proof` is never read.

```bash
BENCHMARK=proofnet sbatch scripts/hpc/run_compare.sbatch
python scripts/compare_runs.py benchmark_results/proofnet/compare-test
```

The arm `classic-glm` shows what the classic loop does on its own: no
whole-proof prover, so every problem goes through planner, PGTM, DPPS,
partial completion and, once DPPS has proved every subgoal of a plan,
convergence, Pareto filtering and SERA.  On miniF2F it runs on a fixed random
sample (`CLASSIC_LIMIT`, default 40, seed `CLASSIC_SEED`) with
`CLASSIC_WORKERS` (default 4) problems in parallel; with `IDS` set it runs
those.  It only uses the GLM server, so it can share a job with arms that use
Goedel and Kimina.  `compare_runs.py` ignores it; read it with
`scripts/component_report.py`.

```bash
BENCHMARK=minif2f ARMS="classic-glm" sbatch scripts/hpc/run_compare.sbatch
python scripts/component_report.py benchmark_results/minif2f/compare-test/classic-glm
```

`run_compare.sbatch` takes the whole node (GLM TP4 on GPUs 0-3, Goedel on 4,
Kimina on 5), starts the six arms in parallel and writes
`benchmark_results/proofbench/compare-$STAGE/<arm>/`; resubmitting resumes.
`ARMS="alone-goedel qedai-goedel"` runs a subset.  Open problems are left out
by default: both arms are expected to score zero there.

## Reading the report

`compare_runs.py` pairs `alone-X` with `qedai-X`, compares only problems both
have finished, and prints per model: solved alone, solved with QEDAI, solved
by both, the problems only one arm solved (by id), and the exact two-sided
McNemar p-value over those discordant problems; then tokens and seconds per
problem and a per-difficulty breakdown.  With few discordant problems the test
has little power, so report the solved sets themselves.

## Re-checking older runs

Runs made before this change had two defects: ProofBench's axiom check read
the bare theorem name although Lean prints the namespaced one (every proof of
the 30 namespaced targets was rejected), and the verifier accepted proofs that
reach `sorryAx` without the word `sorry` (`stop`, a partial `apply?`).  The
miniF2F harness had no axiom check at all.

```bash
python scripts/recheck_axioms.py benchmark_results/proofbench/glm-all
python scripts/recheck_axioms.py benchmark_results/minif2f/full-qwen30b-goedel32b
```

Each saved proof that passed the strict re-verification is compiled again
with `#print axioms <full name>`; verdicts go to `<run>/axiom_recheck.json`
(the run's own files stay untouched) and `compare_runs.py` uses them.


## Kimi K3.1 Pro through a hosted API

Arms `alone-kimi` and `qedai-kimi` use Kimi K3.1 Pro (Moonshot, released
2026-10-23) as the prover through an OpenAI-compatible API; no GPU serves it.
GLM stays the planner and sketch model of the QEDAI arm, as in every other
QEDAI arm, so `qedai-kimi` is "QEDAI with GLM as orchestrator and Kimi as
prover".  The job starts only the servers the selected arms need, on GPUs
0, 1, ... in the order GLM, Goedel, Kimina, so the two Kimi arms need four GPUs.

The key is never in the repository, the job script or the logs.  It lives in a
private file, by default `~/.qedai/kimi.env`:

```
KIMI_API_KEY=...
KIMI_BASE_URL=https://os.openmathmodel.org/v1      # default: the OpenMathOS gateway
KIMI_MODEL=claude-openmathos-k3-1-pro              # default: the gateway's name for K3.1 Pro
```

With a key from Moonshot itself use `KIMI_BASE_URL=https://api.moonshot.ai/v1`,
`KIMI_MODEL=kimi-k3.1-pro` and `KIMI_API_FORMAT=openai`.

The OpenMathOS gateway wants a team key (`nuc_ak_…`, sent as `x-api-key`) and,
with it, serves Kimi only in Anthropic format: on 2026-11-22 it listed
`claude-openmathos-k3-1-pro` but answered 404 "model not found or disabled" on
`/v1/chat/completions`, and a thinking block plus a text block on
`/v1/messages`.  `KIMI_API_FORMAT` therefore defaults to `anthropic`, and the
job sets `QEDAI_PROVER_API_FORMAT` (Kimi arms) and `QEDAI_SKETCH_API_FORMAT`
(`SKETCHER=kimi`) so those roles use QEDAI's own Anthropic-format client
(`backend/src/utils/anthropic_chat.py`: system prompt as `system`, only text
blocks form the reply, thinking kept aside, usage counted, rate limits and
overload retried).  `scripts/hpc/check_kimi.sh` tests the
endpoint, the key and the model name without printing the key; the job runs it
from the compute node before anything starts, so a node without internet
access or a refused key fails within seconds.

Settings that follow from Moonshot's documentation (platform.kimi.ai, read
2026-11-20):

* K3.1 Pro always thinks, and its reasoning counts toward the reply limit:
  `KIMI_MAX_TOKENS` defaults to 32768 (Moonshot recommends at least 16000).
* Temperature and top-p are fixed by the API at 1.0 and 0.95; any other value
  is an error.  The prover client sends exactly those values.  The planner
  client sends 0.1, which is why Kimi is not used as planner.
* `reasoning_effort` (`low`, `high`, `max`; Moonshot's default `max`) is sent
  only when `KIMI_REASONING_EFFORT` is set.  Whether the OpenMathOS gateway
  forwards it is not known.
* `KIMI_RETRIES` (default 4) retries rate-limited or failed requests with
  back-off; the eight samples per problem run in parallel.
* Moonshot asks clients to send earlier assistant turns back with their
  `reasoning_content`; the QEDAI arm's revision turns send only the final
  answer.  If revisions fail with request errors, set `QEDAI_REVISIONS=0`.

```bash
mkdir -p ~/.qedai && chmod 700 ~/.qedai          # then write ~/.qedai/kimi.env with an editor
chmod 600 ~/.qedai/kimi.env
bash scripts/hpc/check_kimi.sh                   # endpoint, key, model, one tiny request
ARMS="alone-kimi qedai-kimi" STAGE=calibration-kimi DIFFICULTY=calibration \
  sbatch --gres=gpu:4 scripts/hpc/run_compare.sbatch
```

## Claude through the Anthropic API

Arm `alone-claude` (Claude as the prover, 8 samples and `ALONE_REVISIONS`
Lean-feedback rounds, no GPU) and `SKETCHER=claude` (Claude writes the
informal proofs, sketches and replans of the `qedai-*` arms; the arm's prover
fills the gaps, the planner server still runs gap search) use the Anthropic
API.  The key lives in a private file, by default `~/.qedai/anthropic.env`
(mode 600), never in the repository, the job script or the logs:

```
ANTHROPIC_API_KEY=...
CLAUDE_MODEL=claude-opus-5-5                 # default; claude-fable-5-2 is the stronger, dearer model
CLAUDE_BASE_URL=https://api.anthropic.com/v1 # default
```

What follows from the API (platform.claude.com, read 2026-12-13): Opus 5.5
and Fable reject `temperature` and `top_p`, so the Claude roles run with
`QEDAI_*_TEMPERATURE=none` (no sampling fields at all); thinking is always on
and its depth is `CLAUDE_EFFORT` (`low`, `medium`, `high` (default), `xhigh`,
`max`), sent as `output_config.effort`; thinking tokens count toward
`CLAUDE_MAX_TOKENS` (default 32768) and are billed as output; the key goes as
`x-api-key` only.  `scripts/hpc/check_claude.sh` tests the key and the model
id without printing the key; the job runs it from the compute node first.
`CLAUDE_RETRIES` (default 6) retries rate limits with the API's `retry-after`.

```bash
chmod 600 ~/.qedai/anthropic.env
bash scripts/hpc/check_claude.sh                 # key, model, one tiny request
# planner-strength study on the problems the self-correction baseline missed:
IDS=$(python3 scripts/analysis/case_dump.py --baseline <alone-kimina run> --ids hard)
IDS=$IDS PLANNER=qwen SKETCHER=claude REFINE_MODEL=prover ARMS="qedai-kimina" STAGE=test-e1-claude \
  BENCHMARK=minif2f QEDAI_REVISIONS=4 sbatch --gres=gpu:6 scripts/hpc/run_compare.sbatch
IDS=$IDS ARMS="alone-claude" ALONE_REVISIONS=4 STAGE=test-e1-claude BENCHMARK=minif2f \
  sbatch --gres=gpu:1 scripts/hpc/run_compare.sbatch
```
