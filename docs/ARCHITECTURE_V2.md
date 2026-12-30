# QEDAI V2: target architecture

Historical design note. Agreed on 2026-11-22 for the `research-v2` branch. It keeps the stages of the
earlier design white paper in their order and changes how four of them
work. The last section says what exists and what still has to be built.

## Why the first version fell short

Measured on miniF2F (244 problems), ProofBench and the 40-problem search-loop run:

1. **Plans were not checked before the search.** The planner's subgoals often did not
   compile or did not imply the theorem, and the Convergence Matcher needs every
   subgoal proved. In the full-pipeline job (two arms, 488 problem attempts) it was
   never reached.
2. **The proof engine in DPPS was weak.** Tactic-by-tactic search with GLM-4.6 and a
   fixed scoring rule closed 11 to 30 % of subgoals. The trained graph model (LF-HGT)
   and the learned search policy (VPH-AC) of the white paper do not exist yet. Goedel
   and Kimina, writing whole proofs, closed 41 to 48 % of sketch gaps.
3. **Selection had nothing to select.** PGTM scheduling and the Pareto selector choose
   among candidates; the bottleneck was that no complete candidate existed.
4. **The refinement loop was short and forgot.** Two revision rounds, a repair of at
   most 20 Lean calls, no notes carried from one round to the next.
5. **Small budget and small models.** At most one hour and about 400,000 tokens per
   problem with open-weight models. The systems that proved open problems use a
   frontier model for 10 to 72 hours and 200 to 300 dollars per problem.

What worked: Lean-error revision of whole proofs (nearly all of the gain on miniF2F)
and, to a small extent, the Lean-checked sketch.

## Pipeline

```mermaid
flowchart TD
    IN([Problem: natural language or Lean statement])
    S1[1 Formalize and first attempt<br/>reasoning model + prover, Lean]
    S2[2 Informal proof and Lean sketch<br/>reasoning model, grounded names, Lean]
    S3[3 Proof Planner<br/>aligned subgoals s and s', refutation, Lean]
    S4[4 PGTM<br/>lemma retrieval and budget per subgoal]
    S5[5 DPPS<br/>prover first, then tactic search, Lean]
    S6[6 Convergence Matcher<br/>no model, Lean]
    S7[7 Pareto selector<br/>no model]
    S8{8 Final gate<br/>Lean + QED_LEAF}
    S9[9 Refinement loop SERA-VGP<br/>rule repair, model repair with notes, replan]
    OUT([Verified Lean proof])

    IN --> S1
    S1 -- proved --> S8
    S1 -- not proved --> S2
    S2 --> S3
    S3 --> S4
    S4 --> S5
    S5 -- unproved subgoal: split again --> S3
    S5 --> S6
    S6 --> S7
    S7 --> S8
    S8 -- passes --> OUT
    S8 -- fails --> S9
    S9 -- repaired proof --> S8
    S9 -- replan with failure notes --> S2
```

## Stages

| # | Stage | Input → output | Model | Lean's part |
|---|---|---|---|---|
| 1 | Formalize and first attempt | problem → Lean statement; 8 whole proofs, 2 revision rounds with Lean's errors | reasoning model (statement), prover (proofs) | compiles every proof |
| 2 | Informal proof and Lean sketch | statement → proof in words, then a sketch whose steps are `have … := by sorry` | reasoning model | compiles the sketch: the steps must imply the theorem |
| 3 | Proof Planner | sketch → aligned subgoals: `s` (the step in words) and `s'` (the Lean gap as a standalone theorem) | none; Lean extracts `s'` | `extract_goal`; counterexample search on every `s'` |
| 4 | PGTM | `s'` → lemmas and tactic families, compute budget per subgoal | embeddings (all-MiniLM-L6-v2) | feedback memory from earlier checks |
| 5 | DPPS | `s`, `s'`, lemmas → several verified proofs per subgoal | prover first, tactic search with the general model for the rest | checks every candidate |
| 6 | Convergence Matcher | subgoal proofs → complete candidate proofs | none | checks each assembled proof |
| 7 | Pareto selector | candidates → ranked shortlist | none | none |
| 8 | Final gate | candidate → passed, failed or inconclusive | none | fresh compile, then QED_LEAF |
| 9 | Refinement loop (SERA-VGP) | failed candidate and Lean's errors → repaired proof or a new plan | none at first, then the reasoning model | checks every repair |

A problem leaves at the first proof that passes stage 8.

### What changes against the first version

- **Stage 2 is new in this form.** The reasoning model writes the full argument in
  words before the sketch, and the sketch follows it. Names come from the library
  context and the name index (`backend/src/steps/grounding.py`).
- **Stage 3 takes its subgoals from a sketch Lean has compiled.** They are valid Lean
  and jointly imply the theorem before any search starts. A subgoal with a
  counterexample sends the sketch back once (`refutation_source` in
  `backend/src/steps/sketch_prove.py`).
- **Stage 5 calls the prover on every subgoal first.** The tactic search runs only on
  what the prover leaves open. A subgoal nobody proves is split again (stage 3) up to
  `QEDAI_SKETCH_DEPTH`.
- **Stage 8 adds QED_LEAF** (below).
- **Stage 9 gets three levels and a memory.** Level 1 is the existing rule-based
  repair (no model, at most 20 Lean calls). Level 2 is a longer loop in which the
  reasoning model edits the proof, compiles and reads Lean's errors, with notes on
  what failed. Level 3 sends the problem back to stage 2 with those notes.

Stages 6 and 7 stay free of language models, as the white paper describes them, so
each can be switched off to measure what it adds.

## Models

| Role | Default | Alternative | Settings |
|---|---|---|---|
| Reasoning: formalization, informal proof, sketch, level 2 of stage 9 | Kimi K3.1 Pro (API, Anthropic format) | GLM-4.6 (local); any model with an OpenAI- or Anthropic-format API | `QEDAI_SKETCH_*`, `QEDAI_FORMALIZER_*`, `QEDAI_PLANNER_*` |
| Prover: stages 1 and 5 | Goedel-Prover-V2-32B | Kimina-Prover-72B, or both as a portfolio | `QEDAI_PROVER_*`, `QEDAI_PROVER2_*` |
| Tactic search in stage 5 | GLM-4.6 (local) | | `QEDAI_DPPS_*` |
| Retrieval in stage 4 | all-MiniLM-L6-v2 | | `QEDAI_EMBEDDING_MODEL` |

The reasoning role is model-agnostic on purpose: the same pipeline can run with a
frontier model when a key is available, which is the only way to compare QEDAI with
that model in a plain loop.

## QED_LEAF at the final gate

QED_LEAF (separate repository, connected as the git submodule `external/QED_LEAF`;
"fail-closed release gate for Lean 4 proofs") checks what a clean compile does not:

- **`statement-match`:** the proved statement equals a protected copy the pipeline
  cannot edit, by structure and not by text.
- **`axiom-policy` and `sorry-free`:** an allow-list of axioms, which also catches
  `native_decide`.
- **Kernel replay:** `leanchecker` and, where configured, independent kernels.
- **`vacuity-probe`:** hypotheses that contradict each other.

Use in QEDAI:

1. **Benchmark runs:** `qed-leaf batch` over the final proofs of a run, with the
   benchmark's statement file as the protected specification. A solve counts only when
   the verdict is `passed`; `inconclusive` is reported separately.
2. **Natural-language input:** the statement of stage 1 is frozen as the protected
   specification before any proving starts, so no later stage can weaken it.
   `vacuity-probe` runs on it at once; `qed-leaf equiv` compares it with a reference
   statement when one exists.

Open points: QED_LEAF's profiles are pinned to Lean 4.33.1, the miniF2F project uses
4.30.0-rc2 and ProofBench 4.34.1 (a schema-2 policy can pin another toolchain); the
sandboxed Gate needs Linux with Landlock, the analyzer does not.

## How it is tested

Same model, same problems, same budget per problem:

| Arm | What runs |
|---|---|
| Model alone | whole proofs, no feedback |
| Plain loop | the reasoning model edits, compiles and reads errors; no QEDAI stages |
| QEDAI V2 | all stages |
| QEDAI V2 minus one | without the Convergence Matcher, the Pareto selector, PGTM memory, refutation or stage 9, one at a time |

QEDAI's claim is the difference between the third arm and the second, in solves or in
cost per solve. Benchmarks: ProofBench calibration and undergraduate first, then
ProofNet#, then the open subsets of Formal Conjectures.

