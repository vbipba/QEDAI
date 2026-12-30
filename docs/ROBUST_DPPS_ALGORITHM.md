# Robust DPPS algorithm

`backend/src/steps/dpps.py` implements verifier-guided distributed proof search
for each enriched `SubgoalPackage` produced by Proof Planner and PGTM.

## Trust boundary

The LLM and graph controller are proposal and ranking mechanisms. Lean is the
transition function and correctness authority. A state enters the beam only
when a fresh Lean process accepts the complete tactic prefix. A proof is
returned as verified only after a second clean reconstruction succeeds.

## Search loop

1. Normalize and validate imports and the formal subgoal in Lean.
2. Build a typed proof hypergraph containing NL/formal subgoals, hypotheses,
   dependencies, Mathlib modules, retrieved declarations, tactic templates, and
   the initial Lean state.
3. Generate grounded actions from deterministic tactics, PGTM templates,
   retrieved declarations, verifier-specific repairs, and optional LLM proposals.
4. Execute every action one tactic at a time in a fresh Lean process.
5. Reject elaboration failures, forbidden placeholders, timeouts, repeated
   canonical states, and actions that consume the verification-call budget.
6. Add accepted transitions and structured Lean errors to the proof graph.
7. Score accepted states on the paper's seven objectives: verifier progress,
   NL agreement, formal agreement, lemma relevance, tactic reliability,
   simplicity, and repairability. Execution cost remains a hard budget and a
   deterministic tie-breaker, rather than an eighth quality objective.
8. Deduplicate by canonical Lean-state hash, compute the Pareto frontier, and
   retain a tactic-diverse beam.
9. Refresh retrieval on stagnation through an optional callback. Propagate the
   PGTM premise-gap signal when no applicable action makes progress.
10. Return verified proofs plus best partial traces and structured failure
    evidence for SERA-VGP and replanning.

## Action grounding and the `exact?` oracle

Grounding orders candidate actions by intent: model proposals for the current
goal, then the default closers, then PGTM tactic templates, then premise
actions for the two best retrieved lemmas (`exact`/`apply`, plus `rw` for
equations).  Three filters then run before any Lean check:

- incomplete tactics (bare keywords, dangling `[`/`at`/`using`, Lean 3 names,
  capitalised heads such as `Nat.succ`) are dropped;
- library-search tactics never enter a script;
- a goal-shape gate drops closers that cannot apply: `positivity` unless the
  goal is `0 < _`, `0 ≤ _` or `_ ≠ 0`; `field_simp` without a division;
  `assumption` unless a hypothesis matches the goal textually; `rfl` without a
  reflexive relation; `omega`/`linarith`/`nlinarith` without a relation or on a
  quantified goal; `tauto` without a connective; `ring`/`ring_nf` off equations.

Library search is used as an *oracle* instead: once per beam state (top three
states per round, one Lean check), DPPS runs `exact?` and, when Lean answers
`Try this: exact …`, that term becomes an ordinary action that is verified like
any other.  Telemetry records it as `exact?|hit` / `exact?|miss`.

Each subgoal's first Lean check (the preflight of the bare declaration) is
reported separately: `DPPSResult.preflight_rejections` carries the Lean
message and the theorem line, the orchestrator aggregates them as
`preflight_samples`, and `scripts/component_report.py` prints the top ten.

## Graph-controller status

The module defines a `ProofGraphEncoder` interface and ships a deterministic
`HeuristicLFHGTEncoder`. This is an explicit fallback, not a claim that a trained
LF-HGT model exists. A trained checkpoint must implement `score_actions(...)`
and can then be injected without changing the search engine.

QEDAI now also includes `HEATProofGraphEncoder`, an edge-aware heterogeneous
PyTorch Geometric encoder. It represents NL/formal subgoals, hypotheses,
Mathlib modules, lemmas, tactics, Lean states, structured errors, proposed
repairs, and verifier results as typed nodes. Relations are typed edges whose
continuous attributes carry retrieval confidence, type compatibility, source
trust, verifier progress, execution cost, recoverability, and recency evidence.
Every semantic relation receives a distinct inverse relation during tensor
conversion so evidence can propagate in both directions without discarding the
original edge semantics.

HEAT is checkpoint-gated: selecting a HEAT profile without a trained
`qedai-heat-v1` checkpoint either fails fast or emits a warning and uses the
deterministic fallback, according to `QEDAI_ALLOW_ENCODER_FALLBACK`. Random
weights are never silently treated as a production theorem-proving model.
Checkpoint files include the model dimensions and exact node/edge vocabularies;
loading fails if their schema differs from the running DPPS implementation. If
an already-loaded neural encoder produces malformed or non-finite scores, the
same fallback policy applies and the degradation is reported in `DPPSResult`.

## Deployment profiles

| Profile | Proposal model | Proposal adapter | DPPS graph controller |
|---|---|---|---|
| `premium_heat` | premium API LLM | none | QEDAI-HEAT |
| `qwen_schwarz_heat` | Qwen | Proof-Schwarz | QEDAI-HEAT |
| `premium_schwarz` | premium API LLM | Proof-Schwarz | injected Proof-Schwarz encoder |
| `qwen_schwarz` | Qwen | Proof-Schwarz | injected Proof-Schwarz encoder |

The profile selects the DPPS graph-controller implementation. Proposal-family
and adapter fields are deployment metadata; the corresponding formalizer or
Proof-Schwarz model must still be configured and injected separately.

Configure a trained HEAT deployment with:

```text
QEDAI_DPPS_ARCHITECTURE_PROFILE=qwen_schwarz_heat
QEDAI_HEAT_CHECKPOINT=/absolute/path/to/qedai-heat-v1.pt
QEDAI_ALLOW_ENCODER_FALLBACK=false
```

Proof-Schwarz profiles require an object implementing `score_actions(...)` to
be injected into `QEDAIOrchestrator`; the current Proof-Schwarz repository does
not provide a compatible trained checkpoint automatically.
