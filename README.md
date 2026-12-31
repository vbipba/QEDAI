# Should the Planner Write the Proof?

**When explicit proof decomposition helps LLM theorem proving in Lean 4**
Vaibhav Bajpai and Oliver Rheinbach, Technische Universität Bergakademie Freiberg

This repository holds the code, the paper, the statistics script and the case-study
records for **QEDAI**, the Lean 4 pipeline studied in the paper.
Paper: [`paper/QEDAI.pdf`](paper/QEDAI.pdf).

## What the paper finds

Many LLM provers work on two levels: a planner writes a proof sketch with open steps,
and a prover closes each step. We compare such a pipeline with the prover's own
revision loop on Lean's error messages, which is the pipeline's first stage run alone.

- **The revision loop accounts for most of the gain.** The pipeline solves far more
  than the prover alone with 8 samples, but about as much as the revision loop, at
  roughly twice the time.
- **Lean's feedback matters, not only the extra samples.** Given the loop's samples
  without its feedback, the prover solves 5.7 to 8.6 percentage points fewer problems in
  three of four comparisons.
- **Decomposition helps in a few identifiable cases:** when the planner supplies one
  informal idea after which the steps are routine, or when the sketch exposes a step
  that one library lemma or tactic closes. GLM-4.6, planning for itself, solved seven easy
  problems because Lean checked each step separately, but its loop with as many samples
  solved 88 problems against the pipeline's 78.
- **On the 46 miniF2F problems that Kimina's loop fails, a strong planner does better
  as the prover.** Claude Opus 5.5 and Kimi K3.1 solve 43 and 45 writing whole proofs,
  and 10 and 9 when planning for Kimina. The controls are near their ceiling, and no
  arm used the strong model on both levels.

Problems solved (paired runs, each problem attempted once per arm):

| Benchmark | Prover | Alone, 8 samples | Revision loop | Same maximum samples, no feedback | QEDAI pipeline |
|---|---|---:|---:|---:|---:|
| miniF2F test (244), version 2, 4 rounds | Goedel-Prover-V2-32B | 152 | 182 | 179 | 177 |
| | Kimina-Prover-72B | 166 | 198 | 183 | 201 |
| ProofNet# test (175), version 1, 2 rounds | Goedel-Prover-V2-32B | 29 | 47 | 32 | 46 |
| | Kimina-Prover-72B | 25 | 43 | 33 | 40 |

Intervals, exact McNemar tests and Holm-adjusted p-values are in the paper.

## The pipeline

1. **Stage 1, whole proof and revision.** The prover writes eight proofs; rejected ones
   go back with Lean's errors for up to N rounds. The self-correction baseline is this
   stage alone.
2. **Stage 2, sketch and gaps.** A planner writes an informal proof and a Lean sketch
   with `sorry` steps. False gaps are refuted, the prover proves the rest, a tactic
   search tries those it cannot, and the proofs are assembled.
3. **Stage 3, refinement.** Rule-based repair, model repair and replanning.

A problem counts as solved only if the final source compiles in a fresh Lean process,
keeps the benchmark's statement and preamble, never reaches `sorryAx`, and depends only
on `propext`, `Classical.choice` and `Quot.sound`.

The paper evaluates the pipeline as a whole. The code also contains components that the
paper does not evaluate (for example the classic planner loop, a web API and a UI).

## Repository layout

| Path | Contents |
|---|---|
| `paper/` | the paper (PDF) |
| `backend/src/` | the pipeline (`steps/whole_proof.py`, `steps/sketch_prove.py`, `steps/refinement.py`, ...) |
| `benchmarks/` | miniF2F, ProofNet# and ProofBench/LPBench runners |
| `scripts/hpc/run_compare.sbatch` | the SLURM job that runs paired arms |
| `scripts/analysis/` | component report and case-study tools |
| `analysis/qedai_stats.py` | every statistical comparison in the paper, from paired counts |
| `examples/` | a small usage example |
| `results/cases/` | case-study records and proof-structure counts |
| `docs/` | design and component notes |
| `tests/` | unit tests |
| `LICENSE`, `NOTICE` | Apache License 2.0 and attribution |

## Setup

Requirements: Python 3.11, [elan](https://github.com/leanprover/elan), and for the
open-weight models a GPU node serving them with [vLLM](https://github.com/vllm-project/vllm).
The toolchain is Lean `v4.30.0-rc2` with Mathlib `49c95ed`.

```bash
git clone --recurse-submodules https://github.com/vbipba/QEDAI.git qedai && cd qedai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-benchmark.txt
lake exe cache get
lake build
```

Unit tests (the settings tests need a model name, any value):

```bash
QEDAI_MODEL_NAME=test-model python -m pytest tests -q
```

## Reproducing the experiments

`scripts/hpc/run_compare.sbatch` runs the arms as one SLURM job. It was written for the
TU Freiberg cluster: adjust the `#SBATCH` lines, and set `SCRATCH_DIR`, `MODELS_DIR`,
`PY` and `QEDAI_DIR` for your system. API keys are read from private files
(`KIMI_ENV_FILE`, `CLAUDE_ENV_FILE`); never commit them.

miniF2F, version 2, pipeline and self-correction baseline:

```bash
BENCHMARK=minif2f STAGE=v2 PLANNER=qwen MIN_GAPS=2 \
  ARMS="qedai-goedel qedai-kimina" PLANNER_GPUS=2 GOEDEL_GPUS=2 KIMINA_GPUS=4 \
  QEDAI_REVISIONS=4 PROVER_TIME_BUDGET=2500 PROBLEM_TIMEOUT=5400 \
  sbatch --gres=gpu:8 scripts/hpc/run_compare.sbatch

BENCHMARK=minif2f STAGE=selfcorrect ARMS="alone-goedel alone-kimina" \
  GOEDEL_GPUS=2 KIMINA_GPUS=4 ALONE_REVISIONS=4 \
  PROVER_TIME_BUDGET=2500 PROBLEM_TIMEOUT=5400 \
  sbatch --gres=gpu:6 scripts/hpc/run_compare.sbatch
```

Other arms use the same job:

| Arm | Settings |
|---|---|
| No feedback, miniF2F | `ARMS="alone-..."`, `SAMPLES=40`, `ALONE_REVISIONS=0` |
| No feedback, ProofNet# | `BENCHMARK=proofnet`, `SAMPLES=24`, `ALONE_REVISIONS=0` |
| Planner study, planner arm | `PLANNER=qwen`, `SKETCHER=claude` or `kimi`, `ARMS="qedai-kimina"`, `IDS=<the 46 problems>` |
| Planner study, control | `ARMS="alone-claude"` or `"alone-kimi"`, `ALONE_REVISIONS=4`, `IDS=<the 46 problems>` |

Reports and statistics:

```bash
python scripts/compare_runs.py benchmark_results/minif2f/compare-v2
python scripts/analysis/component_report.py \
  --run qedai=benchmark_results/minif2f/compare-v2/qedai-goedel \
  --baseline loop=benchmark_results/minif2f/compare-selfcorrect/alone-goedel
python analysis/qedai_stats.py        # standard library only
```

**Exactness.** The code here is the version-2 pipeline. The version-1 runs used an
earlier revision, and some job defaults changed between runs, so this code does not
reproduce every run bit for bit. Models are sampled, and three runs of the same first
round differed by up to 10 problems.

## Benchmarks and models

Benchmarks: [miniF2F](https://arxiv.org/abs/2109.00110),
[ProofNet#](https://arxiv.org/abs/2406.07222) and
[LPBench](https://github.com/lp-bench/lp-bench) (preliminary calibration only).
Models: GLM-4.6, Goedel-Prover-V2-32B, Kimina-Prover-72B, Qwen3.6-35B-A3B, Kimi K3.1
and Claude Opus 5.5.

## Citation

```bibtex
@misc{bajpai2026planner,
  title  = {Should the Planner Write the Proof? When Explicit Proof Decomposition
            Helps {LLM} Theorem Proving in {Lean} 4},
  author = {Bajpai, Vaibhav and Rheinbach, Oliver},
  year   = {2026},
  url    = {https://github.com/vbipba/QEDAI}
}
```

## Credits

- **Vaibhav Bajpai** and **Oliver Rheinbach**: authors of the paper.
- **Pramod Manohar Dalavi**: set up the QEDAI application, including the web interface,
  the API, the model connections and the Docker deployment.

## License

The code is released under the [Apache License 2.0](LICENSE); see also [NOTICE](NOTICE).
The license does not cover the paper in `paper/`, whose rights stay with its authors. The
`external/QED_LEAF` submodule, the benchmarks and the models keep their own licenses.

## Acknowledgments

Computing time was provided on the compute cluster of the Faculty of Mathematics and
Computer Science of TU Bergakademie Freiberg, operated by the computing center (URZ)
and funded by the Deutsche Forschungsgemeinschaft (DFG), grant 553406827.
