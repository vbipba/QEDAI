"""Summarise QEDAI component performance for one benchmark run folder.

Usage: python component_report.py benchmark_results/minif2f/<run-dir>
Works on finished runs and on runs still in progress.
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

run = Path(sys.argv[1])
records = []
for line in (run / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a record still being written
if not records:
    sys.exit("no records yet")

passed = [r for r in records if r.get("benchmark_success")]
failed = [r for r in records if not r.get("benchmark_success")]
sketched = [r for r in passed if r.get("planning_strategy") == "sketch_prove"]
refined = [r for r in passed if r.get("planning_strategy") in ("refinement", "sketch_prove_replan")]
looped = [r for r in passed if r.get("planning_strategy") == "plain_loop"]
whole = [
    r for r in passed
    if "ProofPlanningStep" not in r.get("components_used", []) and r not in sketched and r not in refined and r not in looped
]
completion = [r for r in passed if "PartialProofCompletion" in r.get("components_used", [])]
fallback = [
    r for r in passed
    if "ProofPlanningStep" in r.get("components_used", []) and r not in completion
]
times = [float(r.get("wall_time_seconds", 0)) for r in records]

print(f"Run: {run}")
print(f"Problems finished: {len(records)}   passed: {len(passed)}   failed: {len(failed)}")
print(f"Pass rate so far: {100 * len(passed) / len(records):.1f}%")
by_model = Counter(r.get("whole_proof_model") or "unrecorded" for r in whole)
print(f"  passes from whole-proof provers: {len(whole)}"
      + (" (" + ", ".join(f"{m.split('/')[-1]} {c}" for m, c in by_model.most_common()) + ")" if whole else ""))
print(f"  passes from sketch-and-prove (Lean-checked sketch, prover fills the gaps): {len(sketched)}")
print(f"  passes from the refinement loop (stage 9: rule repair, model repair with notes, replan): {len(refined)}")
if looped:
    print(f"  passes from the plain loop (baseline arm, no QEDAI stage): {len(looped)}")
print(f"  passes from planner/PGTM/DPPS/convergence/SERA pipeline: {len(fallback)}")
print(f"  passes from partial completion (verified subgoal islands + model): {len(completion)}")
print(
    f"Wall time per problem: mean {statistics.mean(times) / 60:.1f} min, "
    f"median {statistics.median(times) / 60:.1f} min, max {max(times) / 60:.1f} min"
)
print(
    f"Total LLM calls: {sum(int(r.get('llm_calls', 0)) for r in records)}   "
    f"total tokens: {sum(int(r.get('total_tokens', 0)) for r in records):,}"
)

print("\nFailure categories:")
for category, count in Counter(r.get("failure_category", "?") for r in failed).most_common():
    print(f"  {category:28} {count}")

print("\nLast component reached by failed problems:")
for last, count in Counter(
    (r.get("components_used") or ["(none recorded)"])[-1] for r in failed
).most_common():
    print(f"  {last:28} {count}")
no_metrics = [r for r in records if not r.get("component_metrics")]
if no_metrics:
    print(f"  ({len(no_metrics)} records carry no component counters, usually benchmark timeouts)")

totals = defaultdict(lambda: defaultdict(float))
problems = Counter()
action_outcomes = Counter()
error_samples = Counter()
preflight_samples = Counter()
for r in records:
    dpps_values = (r.get("component_metrics") or {}).get("dpps") or {}
    action_outcomes.update({k: int(v) for k, v in (dpps_values.get("action_outcomes") or {}).items()})
    error_samples.update({k: int(v) for k, v in (dpps_values.get("error_samples") or {}).items()})
    preflight_samples.update({k: int(v) for k, v in (dpps_values.get("preflight_samples") or {}).items()})
    for component, values in (r.get("component_metrics") or {}).items():
        if isinstance(values, dict) and values.get("calls"):
            problems[component] += 1
            for key, value in values.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    totals[component][key] += float(value)


def show(label, value):
    print(f"  {label:38} {value}")


order = ["whole_proof", "sketch", "planner", "pgtm", "dpps", "completion", "convergence", "pareto", "sera", "refinement"]
print("\nComponent performance (totals over the problems where the component ran):")
for component in order + [c for c in totals if c not in order]:
    if component not in totals:
        print(f"\n[{component}] did not run on any finished problem")
        continue
    t = totals[component]
    n = problems[component]
    print(f"\n[{component}] ran on {n} problems, {int(t.get('calls', 0))} calls")
    if component == "whole_proof":
        show("proofs verified by Lean", f"{int(t['verified'])} of {n} problems")
        show("samples generated", f"{int(t['samples_generated'])} (avg {t['samples_generated'] / n:.1f} per problem)")
        show("Lean checks", int(t["verification_calls"]))
        show("candidates refused by statement guard", int(t["rejected_candidates"]))
        show("replies cut off by the token limit", int(t.get("truncated_replies", 0)))
        show("revision rounds used", int(t["revision_rounds"]))
        for key in sorted(k for k in t if k.startswith("prover_") and k.endswith("_verified")):
            slug = key[len("prover_"):-len("_verified")]
            show(f"  {slug}", f"verified {int(t[key])}, samples {int(t.get(f'prover_{slug}_samples', 0))}, "
                 f"Lean checks {int(t.get(f'prover_{slug}_lean_checks', 0))}")
        if t.get("cancelled_provers"):
            show("provers cancelled after another won", int(t["cancelled_provers"]))
        show("time", f"{t['seconds'] / 60:.1f} min total, avg {t['seconds'] / n / 60:.1f} min per problem")
    elif component == "planner":
        show("repair calls (subgoals Lean rejected at first check)", int(t["calls"]))
        show("rejected subgoals sent for repair", int(t["rejected_subgoals"]))
        show("subgoals restated by the planner", int(t["repaired_subgoals"]))
        show("repair time", f"{t['seconds']:.1f} s")
    elif component == "pgtm":
        show("subgoals scheduled", int(t["subgoals"]))
        show("lemmas retrieved", int(t["lemmas_retrieved"]))
        show("tactics retrieved", int(t["tactics_retrieved"]))
        show("retrieval gaps flagged", int(t["gap_flags"]))
        show("retrieval time", f"{t['retrieval_seconds']:.1f} s")
    elif component == "dpps":
        subgoals = t["subgoals"] or 1
        show("subgoals searched", int(t["subgoals"]))
        show("subgoals closed (verified)", f"{int(t['verified_subgoals'])} ({100 * t['verified_subgoals'] / subgoals:.0f}%)")
        show("proofs generated", int(t["proofs_generated"]))
        show("Lean checks", int(t["verification_calls"]))
        show("search graph nodes / edges", f"{int(t['graph_nodes'])} / {int(t['graph_edges'])}")
        show("budget-exhausted subgoals", int(t["budget_exhausted_subgoals"]))
        show("structured failures", int(t["failure_count"]))
        for key in sorted(k for k in t if k.startswith("failures_")):
            show(f"  {key[len('failures_'):]}", int(t[key]))
        show("search time", f"{t['search_seconds'] / 60:.1f} min")
        if action_outcomes:
            print("  tactic outcomes (tactic|outcome), top 25:")
            for key, count in action_outcomes.most_common(25):
                show(f"    {key}", count)
            by_tactic = defaultdict(Counter)
            for key, count in action_outcomes.items():
                tactic, _, outcome = key.partition("|")
                by_tactic[tactic][outcome] += count
            print("  closing rate per tactic (closed / tried), tactics tried 10+ times:")
            for tactic, c in sorted(by_tactic.items(), key=lambda kv: -sum(kv[1].values())):
                tried = sum(c.values())
                if tried >= 10:
                    show(f"    {tactic}", f"{c.get('closed', 0)} / {tried}  (progress {c.get('progress', 0)}, unchanged {c.get('unchanged', 0)})")
        if error_samples:
            print("  most common Lean errors:")
            for key, count in error_samples.most_common(12):
                show(f"    {key[:70]}", count)
        if preflight_samples:
            print("  subgoals rejected at the first Lean check (message | theorem line), top 10:")
            for key, count in preflight_samples.most_common(10):
                show(f"    {key[:150]}", count)
    elif component == "sketch":
        show("sketches written by the sketch model", int(t["sketches_generated"]))
        show("sketches checked by Lean / accepted", f"{int(t['sketch_checks'])} / {int(t['sketches_valid'])}")
        for key in sorted(k for k in t if k.startswith("refusal_")):
            show(f"  rejected: {key[len('refusal_'):]}", int(t[key]))
        if t.get("library_declarations", 0) or t.get("name_hints_given", 0):
            show("project declarations listed in sketch prompts", int(t.get("library_declarations", 0)))
            show("rejected sketches revised with name hints", int(t.get("name_hints_given", 0)))
        if t.get("informal_proofs", 0) or t.get("steps_described", 0):
            show("proofs in words written before sketching", int(t.get("informal_proofs", 0)))
            show("gaps whose sketch states the step in words", int(t.get("steps_described", 0)))
        show("gaps in the attempted sketches / proved", f"{int(t['holes'])} / {int(t['holes_proved'])}")
        if t.get("refutation_checks", 0):
            show(
                "gaps checked for counterexamples / refuted (certified)",
                f"{int(t['refutation_checks'])} / {int(t.get('holes_refuted', 0))} "
                f"({int(t.get('holes_refuted_certified', 0))})",
            )
            show("sketches redone after a refuted gap", int(t.get("resketches", 0)))
        show("prover samples / Lean checks on gaps", f"{int(t['lemma_samples'])} / {int(t['lemma_lean_checks'])}")
        if t.get("holes_searched", 0):
            show(
                "gaps sent to the tactic search (PGTM + DPPS) / proved there",
                f"{int(t['holes_searched'])} / {int(t.get('holes_proved_by_search', 0))}",
            )
        show("gaps sketched again (recursion)", int(t["recursive_sketches"]))
        if t.get("gap_proofs", 0) > t.get("holes_proved", 0) or t.get("assemblies_built", 0):
            show("verified gap proofs collected (several per gap for stages 6 and 7)", int(t.get("gap_proofs", 0)))
            show("assemblies the Convergence Matcher verified", int(t.get("assemblies_built", 0)))
        show("assembled proofs sent to Lean", int(t["final_checks"]))
        show("proofs verified by Lean", f"{int(t['verified'])} of {n} problems")
        show("time", f"{t['seconds'] / 60:.1f} min total, avg {t['seconds'] / n / 60:.1f} min per problem")
    elif component == "completion":
        show("attempts (problems with some subgoals proved)", int(t["calls"]))
        show("verified subgoal islands written in", int(t["islands"]))
        show("holes left for the model", int(t["holes"]))
        show("samples generated", int(t["samples_generated"]))
        show("Lean checks", int(t["verification_calls"]))
        show("candidates refused before Lean", int(t["rejected_candidates"]))
        for key in sorted(k for k in t if k.startswith("refusal_")):
            show(f"  {key[len('refusal_'):]}", int(t[key]))
        show("proofs verified by Lean", int(t["verified"]))
        show("time", f"{t['seconds'] / 60:.1f} min")
    elif component == "convergence":
        show("proof chains generated", int(t["chains_generated"]))
        show("combinations explored", int(t["combinations_explored"]))
        show("Lean checks (prefix / full)", f"{int(t['prefix_verification_calls'])} / {int(t['full_verification_calls'])}")
        show("prefixes pruned", int(t["pruned_prefixes"]))
        show("matching time", f"{t['matching_seconds'] / 60:.1f} min")
    elif component == "pareto":
        show("candidates evaluated", int(t["candidates_evaluated"]))
        show("frontier size", int(t["frontier_size"]))
        show("filtered / dominated / hard-rejected", f"{int(t['filtered_count'])} / {int(t['dominated_count'])} / {int(t['hard_rejected_count'])}")
        show("filtering time", f"{t['filtering_seconds']:.1f} s")
    elif component == "sera":
        show("repair attempts", int(t["repair_attempts"]))
        show("successful repairs", int(t["successful_repairs"]))
        show("Lean checks", int(t["verification_calls"]))
        show("problems recovered", int(t["recovered"]))
        show("repair time", f"{t['repair_seconds'] / 60:.1f} min")
    elif component == "refinement":
        show("candidates handed over (prover misses, partial sketches)", int(t.get("candidates", 0)))
        show("level 1 rule repairs checked / verified", f"{int(t.get('rule_repairs', 0))} / {int(t.get('rule_verified', 0))}")
        show("level 2 model rounds / verified", f"{int(t.get('model_rounds', 0))} / {int(t.get('model_verified', 0))}")
        show("level 2 replies cut off by the token limit", int(t.get("truncated", 0)))
        show("Lean checks", int(t.get("lean_checks", 0)))
        show("level 3 replans / verified", f"{int(t.get('replans', 0))} / {int(t.get('replan_verified', 0))}")
        show("proofs verified by Lean", f"{int(t.get('verified', 0))} of {n} problems")
        show("time", f"{t.get('seconds', 0.0) / 60:.1f} min total, avg {t.get('seconds', 0.0) / n / 60:.1f} min per problem")
    elif component == "plain_loop":
        show("proofs verified by Lean", f"{int(t.get('verified', 0))} of {n} problems")
        show("first-draft requests", int(t.get("drafts", 0)))
        show("replies cut off by the token limit (drafts and repairs)", int(t.get("truncated", 0)))
        show("repair rounds", int(t.get("rounds", 0)))
        show("Lean checks", int(t.get("lean_checks", 0)))
        show("time", f"{t.get('seconds', 0.0) / 60:.1f} min total, avg {t.get('seconds', 0.0) / n / 60:.1f} min per problem")
    else:
        for key, value in sorted(t.items()):
            show(key, round(value, 2))
