# The refinement loop (V2 stage 9)

`backend/src/steps/refinement.py`.  Runs after the prover (stage 1) and the
sketch stage (stages 2 to 5) have both failed, on the candidates they got
closest with:

* the prover's rejected proofs with the fewest Lean errors (three per prover,
  `WholeProofResult.failed_candidates`);
* each compiled sketch with its proved steps filled in and the open steps left
  as `sorry`, and any assembled proof Lean rejected
  (`SketchProveResult.partial_candidates`).

Three levels, cheapest first.  Every repaired source is grafted onto the
trusted statement (no `sorry`, no forbidden construct) and checked by the
verifier before it counts.

| Level | Who | What |
|---|---|---|
| 1 | SERA, no model | The controller's deterministic local repairs of the failing tactic (replace it by a closer, add a closing tactic), at most `QEDAI_REFINE_RULE_REPAIRS` Lean checks per candidate.  Candidates with `sorry` skip this level. |
| 2 | the sketch model | Up to `QEDAI_REFINE_ROUNDS` rounds: the model sees the proof, Lean's messages and the notes of every earlier round (what was changed, what Lean said), and returns a corrected proof.  The next round starts from the attempt with the fewest errors. |
| 3 | stage 2 again | The notes go into the sketch stage's prompt once more (`QEDAI_REFINE_REPLAN`, `QEDAI_REPLAN_TIME_BUDGET` seconds): a new informal proof and sketch, planned around the failures. |

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `QEDAI_REFINE` | 1 | Run the loop after the sketch stage fails |
| `QEDAI_REFINE_RULE_REPAIRS` | 4 | Level-1 Lean checks per candidate |
| `QEDAI_REFINE_ROUNDS` | 6 | Level-2 rounds |
| `QEDAI_REFINE_CANDIDATES` | 2 | Candidates worked on (fewest errors first) |
| `QEDAI_REFINE_TIME_BUDGET` | 600 | Seconds for levels 1 and 2 |
| `QEDAI_REFINE_MAX_TOKENS` | 0 | Reply limit of a repair (0: `QEDAI_SKETCH_MAX_TOKENS`) |
| `QEDAI_REFINE_REPLAN` | 1 | Level 3 |
| `QEDAI_REPLAN_TIME_BUDGET` | 600 | Seconds for the replanned sketch stage |

With the defaults a problem that fails everything costs up to 1500 s (prover)
+ 1500 s (sketch) + 600 s + 600 s; set the job's per-problem timeout
accordingly (`PROBLEM_TIMEOUT` in `scripts/hpc/run_compare.sbatch`).

## Telemetry

`component_metrics.refinement`: candidates, rule_repairs, rule_verified,
model_rounds, model_verified, lean_checks, replans, replan_verified,
verified, seconds.  A proof from level 1 or 2 reports
`planning_strategy = "refinement"`, one from level 3 `"sketch_prove_replan"`;
`scripts/component_summary.py` counts both in its `refine` column.  The last
notes are kept in the record's `lean_output_tail` as `[Refine] ...` lines.
