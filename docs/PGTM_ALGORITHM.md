# PGTM algorithm in `QEDAI_Experiment_PGTM`

This branch implements the PGTM paper as a contextual, non-stationary,
budgeted, multi-objective bandit while preserving the orchestrator's existing
`schedule_and_retrieve(...) -> PGTMResult` interface.

## Scheduling algorithm

For every paired subgoal `g_i = (S_i, S'_i)`:

1. Compute a stable context fingerprint from the formal goal head,
   namespaces, and inferred subgoal category.
2. Retrieve independently with `S_i` and `S'_i`, then combine both ranked
   lists with reciprocal-rank fusion.
3. Group premises by namespace/family and pair each family with applicable
   tactic skeletons. Add one costly `ESCALATE` arm for premise gaps.
4. Seed seven Beta posteriors for every contextual arm: verifier progress,
   semantic match, formal match, lemma relevance, tactic reliability,
   simplicity, and repairability.
5. Add a per-objective UCB confidence radius and retain the non-dominated
   optimistic Pareto frontier. Quality is not scalarised before this step.
6. Derive `gap_flag` from whether `ESCALATE` lies on the frontier.
7. Draw a Dirichlet preference vector and run diversity-aware density-greedy
   selection over all subgoal frontiers under one hard global budget.
8. Return selected premises, tactic templates, per-subgoal compute budgets,
   priorities, frontier metadata, and the gap flag.
9. After Lean verification, call `record_verifier_feedback(...)` to update
   discounted sufficient statistics. Optional JSON persistence carries this
   memory across processes.

The current vector retriever supplies the dense candidate lists. The PGTM
interface is ready for a retriever that additionally implements the paper's
BM25, HNSW, discrimination-tree type filter, RRF, and cross-encoder stages.

## Safety and compatibility properties

- Global selected arm cost never exceeds the provided compute budget.
- Cold-start UCB indices are finite because priors have positive strength.
- The active QEDAI orchestrator continues to receive `RelevantCandidate`
  objects with the original fields expected by DPPS.
- Missing retrieval does not crash scheduling; it produces an escalation-only
  frontier and a premise-gap signal.
- Feedback is bounded to `[0, 1]` and geometrically discounts stale outcomes.
