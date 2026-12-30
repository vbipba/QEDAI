# ROBUST-SERA-VGP verification and retry controller

ROBUST-SERA-VGP is the QEDAI control boundary after convergence and the global
Pareto filter. It does not trust a model score, a repaired string, or an earlier
compiler result. It returns a proof only after the exact final source passes
Lean and then passes a second clean reconstruction.

## Control flow

```mermaid
flowchart TD
    PF["Global Pareto frontier"] --> PV["Verify ranked portfolio in Lean"]
    PV -->|"one or more pass"| RP["Re-Pareto passing chains"]
    RP --> CV["Clean Lean reconstruction"]
    CV -->|"pass"| OK["Return verified proof and trace"]
    CV -->|"fail"| EP["Structured error parser"]
    PV -->|"all fail"| EP

    EP --> LR["Bounded local repair beam"]
    LR -->|"each edit"| LV["Lean verification"]
    LV -->|"pass"| RRP["Clone repaired chain and re-Pareto"]
    RRP --> CV
    LV -->|"smaller verifier distance"| LR
    LV -->|"stalled"| TL["Targeted LLM patch, maximum two proposals"]
    TL --> LV

    EP -->|"identifier, import, premise gap"| PG["Selective PGTM refresh"]
    EP -->|"tactic, rewrite, timeout, repeated state"| DP["Selective DPPS resume"]
    EP -->|"remaining goals"| PP["Planner replan"]
    EP -->|"type/formal/semantic drift"| AF["Formalization recheck"]
    EP -->|"verifier infrastructure failure"| STOP["Stop"]

    PG --> PF
    DP --> PF
    PP --> PF
    AF --> PP
```

The local beam is attempted before any upstream restart. The selected route is
therefore the smallest remaining component that can plausibly resolve the
verified failure.

## Algorithm

```text
ROBUST-SERA-VGP(ParetoPortfolio P, CandidateCache C, SubgoalDAG G)

1. Remove empty, duplicate, and forbidden proof sources.
2. Verify the top Pareto portfolio in bounded batches.
3. If a candidate passes:
   a. re-Pareto all passing candidates;
   b. reconstruct the best candidate in a fresh Lean process;
   c. return only if the clean reconstruction passes.
4. Parse every failure into a structured category, source location, failed
   tactic/identifier, affected subgoal IDs, verifier distance, and fingerprint.
5. Initialize a local repair beam of size at most 5.
6. For depth 1..3:
   a. propose line-local deterministic and repair-memory edits;
   b. reject duplicate or forbidden sources before Lean;
   c. verify every edit in Lean;
   d. retain a failed edit only when D(edit) < D(original);
   e. deduplicate by source and diagnostic fingerprint;
   f. if an edit passes, re-Pareto it and clean-reconstruct it.
7. If deterministic repair stalls, request at most two targeted model patches.
   Preserve the theorem declaration, permit a maximum two-line insertion / local
   three-line diff, reject trust bypasses, and verify each proposal in Lean.
8. If no proof survives, emit one typed selective-retry directive.
9. Stop on verification-call budget, repeated diagnostic, no progress, maximum
   depth, unsafe portfolio, empty portfolio, or infrastructure failure.
```

The hard limits implemented by default are:

| Resource | Limit |
|---|---:|
| Final-Pareto candidates tried | 8 |
| Portfolio batch size | 3 |
| Local repair beam | 5 |
| Local repair depth | 3 |
| Total Lean calls per controller invocation | 20 |
| Repeated identical error fingerprint | 3 |
| Targeted model proposals | 2 |

One Lean call is always reserved for clean reconstruction. A first-pass success
without remaining clean-check budget is not returned as verified.

## Error-directed routing

| Verified failure | Local action | Exhausted route |
|---|---|---|
| Unknown identifier, invalid import, missing instance, premise gap | Try a bounded import/type-compatible repair | Refresh PGTM for the affected subgraph |
| Failed tactic/rewrite, metavariable, unchanged state, timeout | Replace/close only the failed local block | Resume DPPS with repeated tactics blacklisted |
| Unsolved goals | Try bounded goal closure | Replan/split the affected subgoal |
| Type mismatch or syntax/formalization error | Try a line-local type-compatible tactic when safe | Recheck formalization and rebuild the plan |
| Semantic drift, vacuity, forbidden construct | No trusted shortcut | Recheck NL/Lean formalization |
| Lean worker/infrastructure failure | No proof edit | Stop and repair infrastructure |

The affected set is expanded through the Planner dependency DAG. Unaffected
subgoal candidates remain cached. `DPPS_RESUME` preserves PGTM retrieval
packages; `PGTM_REFRESH` evicts and retrieves only the implicated packages.
Planner or formalization routes clear caches because subgoal identities and
statements may change.

The current Proof Planner exposes a whole-plan API rather than a targeted
subgraph mutation API. Consequently `PLANNER_REPLAN` records the affected
subgraph but rebuilds the complete plan as a conservative fallback. Selective
PGTM refresh and DPPS resume are implemented directly.

## Trust and safety invariants

- `sorry`, `admit`, `axiom`, `unsafe`, and `native_decide` are rejected before
  verification and can never be generated by deterministic repair.
- A proposal is not a successful repair until Lean accepts it.
- Every accepted proposal is compiled again from a clean environment.
- A repaired chain re-enters the global Pareto filter before final selection.
- Pareto scores allocate verification effort; they do not establish truth.
- Repeated proof hashes and normalized diagnostic fingerprints stop cycles.
- The exact final source and pinned Lean/Mathlib environment define the
  correctness claim. The controller does not promise that every theorem will
  be solved.

## Implementation

- `backend/src/steps/error_repair.py` contains the controller, structured
  records, repair memory, routing, dependency closure, and selective cache merge.
- `backend/src/core/qedai_orchestrator.py` invokes it as the real Step 7/8
  boundary and applies its selective restart directives.
- `tests/test_robust_sera_vgp.py` covers portfolio-first behavior, mandatory
  clean reconstruction, verifier-gated local repair, re-Pareto filtering,
  routing, hard call budgets, forbidden-token safety, and selective caching.
