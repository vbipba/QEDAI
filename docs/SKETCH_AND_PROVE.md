# Sketch-and-prove (STEP 1c)

The classic search loop (planner, PGTM, DPPS, convergence, SERA) hands Lean a
complete proof only after *every* planner subgoal has been proved, and it
learns that a plan is unsound only when the search budget is spent.  Up to
November 2026 it had produced no proof on miniF2F or ProofBench; every pass
came from the whole-proof prover and its Lean-error correction rounds.

Sketch-and-prove turns the order around: Lean sees a complete proof shape
first, and the gaps are filled afterwards by the component that works.

## What it does

0. **The proof in words** (V2 stage 2, `QEDAI_SKETCH_INFORMAL_PROOF`, default
   on).  Before any sketch, the sketch model writes a complete proof of the
   theorem in ordinary mathematical language, with numbered steps.  One such
   proof per problem; the sketches below follow it step by step.  If the
   model fails, the sketch is made from the statement alone, as before.
1. **Sketch.**  The planner model (`QEDAI_MODEL_NAME` / the DPPS role) writes
   the root theorem's proof as `have` steps whose proofs are `sorry`, plus the
   tactics that derive the goal from them, with one comment line
   `-- Step k: <the step in words>` above each `have`.  `QEDAI_SKETCH_SAMPLES`
   sketches are requested at once.  Each gap is then an aligned pair: the
   step in words (`s`, from the comment) and the Lean statement Lean extracts
   for it (`s′`); the pairs are reported as the problem's `subgoals`, and the
   gap prover receives `s` as the informal statement of its lemma.
2. **Lean checks the sketch.**  Every `sorry` is replaced, on the same line,
   by `(extract_goal using qedai_hole_k; sorry)`.  One Lean call then tells us
   whether the steps imply the theorem, and prints each gap as a standalone
   theorem with its exact context (Mathlib's `extract_goal`).  A sketch with
   errors goes back to the model with Lean's messages
   (`QEDAI_SKETCH_REVISIONS`).
3. **The prover fills the gaps.**  Each extracted theorem is given to the first
   whole-proof prover (Goedel) under the root's imports and definitions, with
   `QEDAI_SKETCH_HOLE_SAMPLES` samples, the prover's usual correction rounds
   and `QEDAI_SKETCH_HOLE_TIME_BUDGET` seconds; gaps run in parallel.
3b. **The tactic search takes what the prover leaves open** (V2 stage 5,
   `QEDAI_SKETCH_SEARCH`, default on).  A gap the prover did not prove goes
   through PGTM (lemma retrieval and budget for this one subgoal) and the DPPS
   search, with the extracted theorem as the subgoal's formal statement and
   the step in words as its natural-language statement, for up to
   `QEDAI_SKETCH_SEARCH_TIME_BUDGET` seconds.  A verified tactic script is
   checked once more as the gap's lemma before it is used.  PGTM's memory
   receives the outcome.
4. **A gap that resists is sketched again**, up to `QEDAI_SKETCH_DEPTH` levels.
   A gap that still fails sinks its sketch; the next accepted sketch is tried
   (`QEDAI_SKETCH_MAX_SKETCHES`).  Proofs of identical gaps are reused.
5. **Assembly** (V2 stages 6 and 7, `QEDAI_SKETCH_SELECT`, default on).  The
   prover keeps up to `QEDAI_SKETCH_GAP_PROOFS` verified proofs per gap (the
   tactic search and a nested sketch give one each).  When some gap has more
   than one, the Convergence Matcher of the classic loop assembles their
   combinations gap by gap: each prefix is the sketch with the chosen proofs
   in place and the later gaps left as open goals, Lean checks it, and a
   combination whose proofs do not fit together is dropped there (at most
   `QEDAI_SKETCH_ASSEMBLY_CALLS` checks, beam `QEDAI_SKETCH_ASSEMBLY_BEAM`,
   up to `QEDAI_SKETCH_ASSEMBLY_CHAINS` complete assemblies,
   `QEDAI_SKETCH_ASSEMBLY_TIME_BUDGET` seconds).  The Pareto selector orders
   the complete assemblies by the paper's objectives, without a model (tactic
   reliability, simplicity, diversity), and up to
   `QEDAI_SKETCH_ASSEMBLY_CHECKS` of them go to the strict verifier in that
   order.  The plain assembly (the first proof of every gap) is the last one
   tried, and the only one with `QEDAI_SKETCH_SELECT=0` or when every gap has
   one proof.

   A gap proof enters the sketch as a named lemma: the verified theorem
   `qedai_hole_k` is written verbatim before the root theorem (after the
   prover's own helper lemmas, each declaration once), and the gap is closed by
   `exact qedai_hole_k h₁ h₂ …` with the lemma's explicit binders, which are the
   hypotheses in scope at the gap under the names Lean printed.  When the
   extracted statement binds a `let` (Lean prints a `set` variable of the
   sketch as `: let T := v; goal`, and the hypotheses after it as arrows), the
   lemma is applied and the arrows are closed by `assumption`.  Nothing the
   prover wrote is re-indented or cut, and the proof's `:=` is found past any
   `let`/`have` of the statement, so the statement guard compares the whole
   statement (job 12964: both assemblies of P035 had failed because the cut
   fell on the `let`, and the prover had been free to choose the goal after it).

## Grounding, sketch model and refutation (branch `research-v2`)

Three additions, all outside the trust boundary: they change prompts and
which gaps get prover samples, never what Lean accepts.

- **Grounded sketching.**  Most sketches Lean rejected on ProofBench used
  names the model invented (job 11912).  The first sketch prompt now lists the
  declarations of the *project* modules the problem imports, with their
  signatures, ranked by overlap with the statement (`library_context` in
  `backend/src/steps/grounding.py`; for ProofBench the visible library
  `ProofBench/Mathlib_Problems`, nothing for miniF2F).  When Lean rejects a
  sketch for an unknown identifier, the revision prompt adds the closest
  names that exist in the environment, from a name index built once per Lean
  project with `scripts/build_name_index.py` (all non-internal, non-private,
  non-deprecated declaration names of the compiled environment).  It catches
  primes (`Nat.pos_of_ne_zero'`), wrong namespaces (`card_le_card`) and close
  spellings; a renamed lemma whose new name shares little with the old one
  (`Finset.card_le_of_subset` -> `Finset.card_le_card`) is usually missed.
- **A separate sketch model.**  `QEDAI_SKETCH_MODEL_NAME` / `_MODEL_ENDPOINT`
  / `_API_KEY` / `_EXTRA_BODY` / `_TEMPERATURE` give the sketches their own
  model; unset, the sketch role falls back to the DPPS role, then to the main
  model.  Kimi K3.1 Pro accepts only temperature 1.0 and counts its reasoning
  toward the reply limit, so the comparison job sets
  `QEDAI_SKETCH_TEMPERATURE=1.0`, `QEDAI_SKETCH_MAX_TOKENS=32768` and an empty
  `QEDAI_SKETCH_EXTRA_BODY` (none of GLM's request fields) for `SKETCHER=kimi`.
- **Refuting false gaps.**  Before the prover spends samples on a gap, one
  short Lean check (`QEDAI_SKETCH_REFUTE_TIMEOUT`) runs `plausible` on the
  gap's closed statement and tries `decide` / `norm_num` on its negation
  (`refutation_source`).  A gap is *refuted* when `plausible` reports a
  counterexample, and *certified* when the negation is proved, which is read
  from `#print axioms` (no `sorryAx`), never from the absence of errors.  A
  refuted gap gets no prover samples and no nested sketch; its sketch fails,
  and after the accepted sketches are used up, the sketches with refuted gaps
  are sent back once with the counterexample.  Checked with Lean 4.30 and
  Mathlib on six gaps: false statements over ℕ (bounded, unbounded, closed)
  were refuted, the bounded and closed ones certified; true statements and a
  false one over ℝ (no `Testable` instance) were left alone.  The check has
  no verdict on goals over ℝ or with type parameters; it only ever saves
  prover samples.

## Trust boundary

`sorry` exists only in the sketch checks.  The sketch is grafted onto the
trusted statement (`assemble_candidate`), so a changed statement, a new
`axiom`, a definition or any other non-lemma command is refused before Lean
runs.  The returned source has no `sorry`; the strict verifier (which counts
"declaration uses sorry" as an error) and the benchmark runner's independent
re-verification and `#print axioms` check apply as to every other proof.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `QEDAI_FALLBACK` | `classic` | `classic`, `sketch` (this step only) or `sketch+classic` (this step, then the classic loop).  Needs a whole-proof prover. |
| `QEDAI_SKETCH_SAMPLES` | 4 | Sketches requested per round |
| `QEDAI_SKETCH_REVISIONS` | 2 | Rounds in which rejected sketches are corrected |
| `QEDAI_SKETCH_MAX_SKETCHES` | 2 | Accepted sketches whose gaps are attempted |
| `QEDAI_SKETCH_MIN_HOLES` | 1 | Fewest gaps a top-level sketch needs.  A reply without any gap is not a sketch but a proof and goes straight to the verifier; a bare `sorry` is refused.  (Was fixed at 2 until the first Qwen run showed a third of the replies discarded unseen.) |
| `QEDAI_SKETCH_MAX_HOLES` | 8 | Most gaps a sketch may have |
| `QEDAI_SKETCH_DEPTH` | 1 | How often a failed gap may be sketched again |
| `QEDAI_SKETCH_TIME_BUDGET` | 1500 | Seconds for the whole step |
| `QEDAI_SKETCH_HOLE_SAMPLES` | 4 | Prover samples per gap |
| `QEDAI_SKETCH_HOLE_TIME_BUDGET` | 600 | Seconds per gap |
| `QEDAI_SKETCH_HOLE_PARALLELISM` | 3 | Gaps proved at the same time |
| `QEDAI_SKETCH_MAX_TOKENS` | 8192 | Reply limit of a sketch |
| `QEDAI_SKETCH_MODEL_NAME`, `_MODEL_ENDPOINT`, `_API_KEY`, `_EXTRA_BODY`, `_TEMPERATURE` | DPPS role's | The model that writes sketches |
| `QEDAI_SKETCH_LIBRARY` | 1 | List the imported project declarations in the sketch prompt |
| `QEDAI_SKETCH_LIBRARY_LIMIT` | 40 | Most declarations listed |
| `QEDAI_NAME_INDEX` | empty | Name index file (`scripts/build_name_index.py`); empty: no name hints |
| `QEDAI_SKETCH_REFUTE` | 1 | Check every gap for a counterexample first |
| `QEDAI_SKETCH_REFUTE_TIMEOUT` | 60 | Seconds per refutation check |
| `QEDAI_SKETCH_INFORMAL_PROOF` | 1 | Write the proof in words first; the sketches follow it |
| `QEDAI_SKETCH_INFORMAL_MAX_TOKENS` | 0 | Reply limit of the proof in words (0: `QEDAI_SKETCH_MAX_TOKENS`) |
| `QEDAI_SKETCH_SEARCH` | 1 | Send a gap the prover left open to PGTM and the DPPS tactic search |
| `QEDAI_SKETCH_SEARCH_TIME_BUDGET` | 300 | Seconds of tactic search per gap |
| `QEDAI_SKETCH_GAP_PROOFS` | 2 | Verified proofs the prover keeps per gap |
| `QEDAI_SKETCH_SELECT` | 1 | Convergence Matcher and Pareto selector choose among the assemblies of the gap proofs |
| `QEDAI_SKETCH_ASSEMBLY_CALLS` | 16 | Lean checks the matcher may spend per sketch |
| `QEDAI_SKETCH_ASSEMBLY_BEAM` | 2 | Prefixes kept per gap |
| `QEDAI_SKETCH_ASSEMBLY_CHAINS` | 3 | Complete assemblies the matcher stops at |
| `QEDAI_SKETCH_ASSEMBLY_CHECKS` | 3 | Assemblies sent to the strict verifier, in Pareto order |
| `QEDAI_SKETCH_ASSEMBLY_TIME_BUDGET` | 240 | Seconds for the matcher per sketch |

In `scripts/hpc/run_compare.sbatch`: `SKETCHER=glm|kimi`, `GROUND=1|0`
(library listing and name hints; the job builds `NAME_INDEX` under
`/scratch/$USER/name-index/` when it is missing), `REFUTE=1|0`,
`REFUTE_TIMEOUT`.

`extract_goal` lives in `Mathlib.Tactic.ExtractGoal`: the source must import
Mathlib (miniF2F does; ProofBench runs use `--extra-imports Mathlib`).

## Telemetry

Records carry a `sketch` entry in `component_metrics` (sketches written,
checked and accepted, rejection reasons, gaps and gaps proved, prover samples
and Lean checks on gaps, recursive sketches, assembled proofs checked,
verified, seconds; on `research-v2` also library declarations listed, name
hints given, refutation checks, gaps refuted and certified, re-sketches,
proofs in words written and gaps whose step is stated in words, gap proofs
collected and assemblies the matcher verified).  The matcher's and the
selector's work on the gaps is counted in the record's `convergence` and
`pareto` entries, where the classic loop counts its own, and the record's
`components_used` names them.  The record's `subgoals` list holds every gap
of every attempted sketch as
`{id, depth, informal, formal, proved, proved_by, proofs, refuted, attempted}`.
A proof found here reports `planning_strategy = "sketch_prove"` with
`sketch_gap_proofs` and `sketch_assembly_rank` (which assembly passed, 1 =
the first the selector proposed); an unsolved problem in `sketch` mode has
the failure category `sketch_unsolved` and keeps the last Lean errors of its
sketches and gaps in `lean_output_tail`.  `scripts/component_report.py` prints
the section and counts these passes separately.

## Limits

- The planner model must find a decomposition Lean accepts; no lemma prover
  rescues a wrong plan.
- A gap whose context has unnamed hypotheses cannot be written as a theorem;
  such sketches are sent back once asking for names.
- The pasted proof is checked in place.  If a proof that held as a standalone
  theorem fails inside the sketch, the assembled source is rejected and the
  failure is recorded as `[Sketch:assembly]`.
