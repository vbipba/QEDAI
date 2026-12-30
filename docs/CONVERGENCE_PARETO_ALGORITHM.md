# Verifier-guided convergence and Pareto selection

This document records the implementation of the Convergence Matcher, the
DPPS-internal Pareto beam, and the global Pareto filter described in the QEDAI
white paper.

## Trust boundary

Lean, not an LLM score or Pareto score, is the proof authority. Candidate
metrics only decide which verifier-accepted states receive further compute.
The Convergence Matcher compiles each assembled prefix in a fresh Lean process
and requires a clean closed proof before emitting a chain. ROBUST-SERA-VGP then
verifies the ranked global portfolio and requires another clean reconstruction
before the orchestrator returns the exact source.

`sorry`, `admit`, `axiom`, `unsafe`, and `native_decide` are rejected at the
assembly boundary. Imports, theorem declarations, dependency IDs, and the
Planner dependency DAG are validated before search.

## DPPS internal Pareto beam

Every accepted Lean transition is scored with the paper's seven maximization
objectives, in this exact order:

1. verifier progress;
2. natural-language semantic agreement;
3. formal-goal agreement;
4. retrieved-lemma relevance;
5. tactic reliability;
6. proof simplicity;
7. repairability.

Canonical Lean-state hashes deduplicate equivalent successors. Strict epsilon
Pareto dominance removes dominated states. If the non-dominated frontier is
larger than the beam, NSGA-II crowding distance, tactic/lemma novelty, and mean
frontier quality choose a diverse subset. Dominated states are never added
merely to fill unused beam capacity. Execution cost remains a hard budget and
a deterministic tie-breaker, not an eighth objective.

## Convergence Matcher

The matcher performs bounded, dependency-aware best-first assembly instead of
materializing the Cartesian product of all subgoal candidates:

1. retain only safe DPPS candidates that were already Lean-verified;
2. validate the dependency DAG and select a canonical topological order;
3. introduce each selected subproof as a typed local `have` declaration;
4. compile the entire accumulated prefix in Lean, allowing only the expected
   still-open root goal;
5. reject incompatible variables, hypotheses, declarations, tactics, imports,
   or lemma seams from Lean's actual elaboration result;
6. deduplicate by selected candidates plus canonical Lean-state hash;
7. retain a diverse, non-dominated assembly beam;
8. try dependency-sink/root-compatible finalizers and require a clean, closed
   Lean reconstruction before emitting a `ProofChain`.

The search is capped by candidate, beam, parallel-verifier, complete-chain, and
total-verification-call limits. Verifier crashes are converted into structured
infrastructure failures instead of admitting a state.

## Partial-closure completion (STEP 4b)

Convergence stitches complete chains only, so it runs when every planner
subgoal has a verified candidate.  Until then the orchestrator keeps the
verified subgoals in play through `backend/src/steps/proof_completion.py`:

1. `build_partial_scaffold` writes the root theorem with one
   `have qedai_sg_k : <proposition> := by …` block per subgoal in dependency
   order, the best verified candidate's tactics for proved subgoals and
   `sorry` for the others, and a final `sorry` for the root goal.
2. `PartialProofCompleter` asks the proof model (the whole-proof prover when
   configured, otherwise the DPPS model) to complete that code, with one
   revision round that quotes Lean's errors.
3. Every reply is grafted onto the trusted statement with the whole-proof
   step's guards (statement unchanged, no `sorry`/`admit`/`axiom`/…, only plain
   helper lemmas) and checked by the final Lean verifier.

The step runs once per distinct set of verified subgoals; a success returns
with `planning_strategy = "partial_completion"` and the component counters
`completion.{islands, holes, samples_generated, verification_calls, verified}`.
Knobs: `QEDAI_COMPLETION_SAMPLES`, `QEDAI_COMPLETION_REVISIONS`,
`QEDAI_COMPLETION_TIME_BUDGET`.

## Global nine-objective Pareto filter

Only prefix-verified, fully verified, zero-unresolved-goal chains are eligible.
Normalized duplicate proof texts are collapsed before strict epsilon Pareto
dominance is computed over these nine maximization objectives:

1. Lean verifier progress;
2. semantic faithfulness;
3. lemma relevance;
4. simplicity;
5. tactic reliability;
6. inverse unresolved-goal count;
7. inverse repair distance;
8. inverse import cost;
9. proof/tactic diversity.

If the frontier exceeds capacity, the same crowding-and-novelty selector keeps
a diverse true-frontier subset. Scalar weights only order already
non-dominated chains; they never redefine Pareto dominance. Adaptive compute
shares use Lean progress, semantic faithfulness, inverse repair distance, and
diversity, minus a repeated-error penalty, then normalize to one.

## Current metric limitation

The data flow and selection semantics are implemented, but metric quality still
depends on its producers. In the current DPPS fallback, semantic/formal scores
are deterministic token-overlap proxies and tactic reliability combines graph
ranking with verifier acceptance. A trained HEAT controller, semantic encoder,
or calibrated verifier-distance model can improve ranking without changing the
Pareto or Lean trust boundary. No ranking model provides a 100% guarantee;
correctness applies only to the exact artifact accepted by Lean in the pinned
environment.

## Tests

`tests/test_convergence_and_global_pareto.py` covers dependency ordering,
cycles, invalid imports, verifier rejection, hard budgets, real Lean prefix and
full-proof compilation, nine-objective dominance, deduplication, hard rejection,
capacity truncation, diversity, and adaptive budget normalization.

`tests/test_robust_dpps.py` additionally checks the exact seven-dimensional
schema, malformed-vector rejection, canonical-state deduplication, and the rule
that dominated states cannot backfill an underfull beam.
