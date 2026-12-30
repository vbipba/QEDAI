#!/usr/bin/env python3
"""Per-component report for QEDAI benchmark runs.

Reads the attempts.jsonl files the benchmark runners write (one record per
problem, with ``planning_strategy`` and ``component_metrics``) and shows, per
run, which component produced each final proof, how each component behaved
(tries, successes, time) and where the unsolved problems got stuck.

With a baseline run -- the prover alone with the same Lean-feedback rounds,
i.e. exactly QEDAI's step 1 -- it also reports the hard subset: the problems
the baseline does not solve, which are the only ones QEDAI's later stages can
add.  Step 1 is the same code in both runs, so problems one run solves in
step 1 and the other does not are run-to-run noise.

Activity is not causation: a component that finished a proof may only have
finished what another one would have.  Leave-one-out runs answer that.

Standard library only (Python 3.6+), so it runs with the system python3:

    python3 component_report.py --title kimina \\
        --run v2=$HOME/QEDAI-v2/benchmark_results/minif2f/compare-test-v2-qwen/qedai-kimina \\
        --baseline selfcorrect=$HOME/QEDAI-v2/benchmark_results/minif2f/compare-test-selfcorrect-r4/alone-kimina \\
        --compare alone8=$HOME/QEDAI/benchmark_results/minif2f/compare-test/alone-kimina

Each path is an arm folder (with attempts.jsonl in it) or the file itself.
``--scoreboard`` prints one table instead, with a column per ``--run``.
"""

import argparse
import json
import os
import statistics
import sys
from collections import Counter

STEP1 = ("whole_proof", "prover_only")
# Final-proof labels in a fixed order: by pipeline step, then the rest.
LABEL_ORDER = (
    "1 whole proof, first round",
    "1 whole proof, after 1 fixing round",
    "1 whole proof, after 2 fixing rounds",
    "1 whole proof, after 3 fixing rounds",
    "1 whole proof, after 4 fixing rounds",
    "2 complete proof by the planner",
    "2 sketch + gap proofs",
    "2 sketch + gap proofs (gap search used)",
    "3 refinement: rule repair",
    "3 refinement: model repair",
    "3 refinement",
    "3 replan: new sketch",
    "plain loop",
)
STUCK_ORDER = (
    "step 1 failed, later stages did not run",
    "no Lean-valid sketch",
    "valid sketch, a gap stayed unproved",
    "timed out: step 1 failed, later stages did not run",
    "timed out: no Lean-valid sketch",
    "timed out: valid sketch, a gap stayed unproved",
    "proof found, rejected by the final check",
    "timed out (no telemetry)",
    "no telemetry",
)
CLASSIC = ("planner", "pgtm", "dpps", "sera", "completion", "plain_loop")


class Run:
    def __init__(self, label, path, records, skipped_lines, missing):
        self.label = label
        self.path = path
        self.records = records          # problem key -> record
        self.skipped_lines = skipped_lines
        self.missing = missing


def solved(record):
    return bool(record.get("benchmark_success"))


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def metric(record, component, key):
    block = (record.get("component_metrics") or {}).get(component) or {}
    return _num(block.get(key, 0)) if isinstance(block, dict) else 0.0


def has_telemetry(record):
    return bool(record.get("component_metrics"))


def load_run(spec):
    """``label=path`` (or a bare path) -> Run.  Keeps one record per problem:
    the first one that solved it, otherwise the latest."""
    label, sep, path = spec.partition("=")
    if not sep:
        label, path = os.path.basename(os.path.normpath(spec)), spec
    path = os.path.expanduser(path.strip())
    file = os.path.join(path, "attempts.jsonl") if os.path.isdir(path) else path
    if not os.path.isfile(file):
        return Run(label.strip(), file, {}, 0, True)
    records, skipped = {}, 0
    with open(file, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:   # a line cut off when a job was killed
                skipped += 1
                continue
            key = record.get("problem_key") or record.get("dataset_id")
            if not key:
                skipped += 1
                continue
            old = records.get(key)
            if old is None or not solved(old):
                records[key] = record
    return Run(label.strip(), file, records, skipped, False)


def final_component(record):
    """Which step produced the verified proof (None if unsolved)."""
    if not solved(record):
        return None
    strategy = str(record.get("planning_strategy") or "")
    if strategy in STEP1:
        rounds = int(metric(record, "whole_proof", "revision_rounds"))
        if rounds <= 0:
            return "1 whole proof, first round"
        return "1 whole proof, after %d fixing round%s" % (rounds, "" if rounds == 1 else "s")
    if strategy == "sketch_prove":
        if metric(record, "sketch", "complete_proofs_verified") and not metric(record, "sketch", "holes_proved"):
            return "2 complete proof by the planner"
        if metric(record, "sketch", "holes_proved_by_search"):
            return "2 sketch + gap proofs (gap search used)"
        return "2 sketch + gap proofs"
    if strategy == "refinement":
        if metric(record, "refinement", "rule_verified"):
            return "3 refinement: rule repair"
        if metric(record, "refinement", "model_verified"):
            return "3 refinement: model repair"
        return "3 refinement"
    if strategy == "sketch_prove_replan":
        return "3 replan: new sketch"
    if strategy == "plain_loop":
        return "plain loop"
    return "classic: %s" % (strategy or "unknown")


def stuck_at(record):
    """Where an unsolved problem stopped (None if solved)."""
    if solved(record):
        return None
    if record.get("pipeline_success") or record.get("final_verification_attempted"):
        return "proof found, rejected by the final check"
    if not has_telemetry(record):
        return "timed out (no telemetry)" if record.get("timed_out") else "no telemetry"
    if not metric(record, "sketch", "calls"):
        where = "step 1 failed, later stages did not run"
    elif not metric(record, "sketch", "sketches_valid"):
        where = "no Lean-valid sketch"
    else:
        where = "valid sketch, a gap stayed unproved"
    return "timed out: " + where if record.get("timed_out") else where


def ordered(labels, order):
    known = [label for label in order if label in labels]
    return known + sorted(label for label in labels if label not in order)


def pct(part, whole):
    return "%d (%.0f%%)" % (part, 100.0 * part / whole) if whole else str(part)


def ratio(part, whole):
    return "%d / %d (%.0f%%)" % (part, whole, 100.0 * part / whole) if whole else "%d / 0" % part


def table(headers, rows):
    cells = [[str(cell) for cell in headers]] + [[str(cell) for cell in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    lines = []
    for index, row in enumerate(cells):
        lines.append("  " + "  ".join(
            cell.ljust(width) if column == 0 else cell.rjust(width)
            for column, (cell, width) in enumerate(zip(row, widths))
        ))
        if index == 0:
            lines.append("  " + "  ".join("-" * width for width in widths))
    return lines


def mcnemar_p(only_a, only_b):
    """Exact two-sided McNemar (binomial) p-value."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    term, total = 1.0, 0.0
    for i in range(k + 1):     # C(n, i) built up step by step, no math.comb needed
        if i:
            term = term * (n - i + 1) / i
        total += term
    return min(1.0, 2.0 * total / 2.0 ** n)


# ----------------------------------------------------------------- sections

def section_overview(runs):
    rows = []
    for run in runs:
        records = list(run.records.values())
        done = len(records)
        walls = [_num(r.get("wall_time_seconds")) for r in records]
        tokens = [_num(r.get("total_tokens")) for r in records]
        rows.append([
            run.label, done, pct(sum(solved(r) for r in records), done),
            sum(bool(r.get("timed_out")) for r in records),
            sum(not has_telemetry(r) for r in records),
            "%.0f" % statistics.median(walls) if walls else "-",
            "%.1f" % (sum(walls) / 3600.0),
            "{:,.0f}".format(sum(tokens) / done) if done else "-",
        ])
    return ["[1] Overview"] + table(
        ["run", "done", "solved", "timed out", "no telemetry", "median s", "hours", "tokens/problem"], rows
    )


def section_final(runs):
    labels, counts = set(), []
    for run in runs:
        count = Counter(final_component(r) for r in run.records.values())
        count.pop(None, None)
        labels.update(count)
        counts.append(count)
    rows = [[label] + [counts[i].get(label, 0) for i in range(len(runs))]
            for label in ordered(labels, LABEL_ORDER)]
    rows.append(["unsolved"] + [sum(not solved(r) for r in run.records.values()) for run in runs])
    lines = ["[2] Which step produced the final proof (1 = whole proof, 2 = sketch stage, 3 = refinement)"]
    lines += table(["final proof by"] + [run.label for run in runs], rows)
    # What the solved problems cost, by the step that solved them.
    lines.append("  median wall seconds of the solved problems, by that step:")
    for run in runs:
        by_label = {}
        for record in run.records.values():
            label = final_component(record)
            if label:
                by_label.setdefault(label.split(",")[0].split(":")[0].split(" (")[0], []).append(
                    _num(record.get("wall_time_seconds")))
        parts = ["%s %.0f s (%d)" % (label, statistics.median(values), len(values))
                 for label, values in sorted(by_label.items())]
        lines.append("    %s: %s" % (run.label, "; ".join(parts) or "-"))
    return lines


def section_step1(runs):
    rows = []
    for run in runs:
        entered = [r for r in run.records.values() if metric(r, "whole_proof", "calls")]
        n = len(entered)
        won = [r for r in entered if solved(r) and str(r.get("planning_strategy")) in STEP1]
        by_round = Counter(int(metric(r, "whole_proof", "revision_rounds")) for r in won)
        rows.append([
            run.label, n, pct(len(won), n),
            " / ".join(str(by_round.get(i, 0)) for i in range(max(by_round or {0: 0}) + 1)),
            "%.1f" % (sum(metric(r, "whole_proof", "samples_generated") for r in entered) / n) if n else "-",
            "%.1f" % (sum(metric(r, "whole_proof", "verification_calls") for r in entered) / n) if n else "-",
            "%d (%d)" % (sum(1 for r in entered if metric(r, "whole_proof", "truncated_replies")),
                         sum(metric(r, "whole_proof", "truncated_replies") for r in entered)),
            "%.0f" % (sum(metric(r, "whole_proof", "seconds") for r in entered) / n) if n else "-",
        ])
    return ["[3] Step 1: whole proof (prover + Lean-feedback rounds)"] + table(
        ["run", "ran", "solved", "solved in round 0/1/2/..", "replies/problem", "Lean checks/problem",
         "cut-off replies: problems (replies)", "mean s"], rows
    )


def section_sketch(run):
    reached = [r for r in run.records.values() if metric(r, "sketch", "calls")]
    if not reached:
        return []
    total = lambda key: int(sum(metric(r, "sketch", key) for r in reached))
    with_count = lambda key: sum(1 for r in reached if metric(r, "sketch", key))
    holes, proved = total("holes"), total("holes_proved")
    lines = ["[4] %s, stage 2: sketch and gap proofs (%d problems reached it)" % (run.label, len(reached))]
    rows = [
        ["informal proofs written: problems (total)", "%d (%d)" % (with_count("informal_proofs"), total("informal_proofs"))],
        ["sketches generated", total("sketches_generated")],
        ["sketches Lean accepted", ratio(total("sketches_valid"), total("sketches_generated"))],
        ["problems with at least one valid sketch", ratio(with_count("sketches_valid"), len(reached))],
        ["gap-free replies checked as proofs / verified",
         "%d / %d" % (total("complete_proofs_checked"), total("complete_proofs_verified"))],
        ["sketch revisions / recursive sketches", "%d / %d" % (total("resketches"), total("recursive_sketches"))],
        ["Mathlib name hints given", total("name_hints_given")],
        ["gaps attempted", holes],
        ["gaps proved", ratio(proved, holes)],
        ["  of which by gap search (searched)", "%d (%d)" % (total("holes_proved_by_search"), total("holes_searched"))],
        ["gaps refuted (certified) / refutation checks",
         "%d (%d) / %d" % (total("holes_refuted"), total("holes_refuted_certified"), total("refutation_checks"))],
        ["gap proofs kept per proved gap", "%.2f" % (total("gap_proofs") / proved) if proved else "-"],
        ["assemblies built (Convergence)", total("assemblies_built")],
        ["Pareto picks that verified", int(sum(metric(r, "pareto", "selected_verified") for r in reached))],
        ["solved in stage 2", sum(1 for r in reached if str(r.get("planning_strategy")) == "sketch_prove" and solved(r))],
    ]
    lines += table(["measure", "value"], rows)
    refusals = Counter()
    for record in reached:
        for key, value in ((record.get("component_metrics") or {}).get("sketch") or {}).items():
            if key.startswith("refusal_"):
                refusals[key[len("refusal_"):]] += int(_num(value))
    if refusals:
        lines.append("  why sketches were rejected: " + ", ".join(
            "%s %d" % (reason, count) for reason, count in refusals.most_common(6)))
    outcome = Counter(final_component(r) or stuck_at(r) for r in reached)
    lines.append("  outcome of the problems that reached stage 2:")
    for label in ordered(set(outcome), LABEL_ORDER + STUCK_ORDER):
        lines.append("    %-45s %d" % (label, outcome[label]))
    return lines


def section_refinement(run):
    entered = [r for r in run.records.values() if metric(r, "refinement", "calls")]
    if not entered:
        return []
    total = lambda key: int(sum(metric(r, "refinement", key) for r in entered))
    rows = [
        ["candidates handed in", total("candidates")],
        ["rule repairs: tried / verified", "%d / %d" % (total("rule_repairs"), total("rule_verified"))],
        ["model repair rounds / verified", "%d / %d" % (total("model_rounds"), total("model_verified"))],
        ["cut-off repair replies", total("truncated")],
        ["Lean checks", total("lean_checks")],
        ["replans (new sketch) / verified", "%d / %d" % (total("replans"), total("replan_verified"))],
        ["mean seconds per problem", "%.0f" % (sum(metric(r, "refinement", "seconds") for r in entered) / len(entered))],
    ]
    return ["[5] %s, stage 3: refinement (%d problems entered it)" % (run.label, len(entered))] + table(
        ["measure", "value"], rows)


def section_classic(runs):
    rows = []
    for name in CLASSIC:
        row = [name]
        for run in runs:
            used = [r for r in run.records.values() if metric(r, name, "calls")]
            row.append("%d (%d)" % (len(used), int(sum(metric(r, name, "calls") for r in used))))
        rows.append(row)
    return ["[6] Other components: problems that used them (calls). In the sketch fallback PGTM and DPPS "
            "run only inside gap search; planner and SERA belong to the classic pipeline"] + table(
        ["component"] + [run.label for run in runs], rows)


def _worked(worked, tried):
    """``7 / 63 (11%)``, or ``not used`` for a component that never ran."""
    if not tried:
        return "not used"
    return "%d / %d (%.0f%%)" % (worked, tried, 100.0 * worked / tried)


def scoreboard(runs):
    """One table, one column per run: how often each component worked out of how
    often it was tried, and how many problems each step finished."""

    def column(run):
        records = list(run.records.values())
        total = lambda component, key: int(sum(metric(r, component, key) for r in records))
        used = lambda component: sum(1 for r in records if metric(r, component, "calls"))
        final = Counter(final_component(r) or "" for r in records)
        by = lambda *starts: sum(n for label, n in final.items() if label.startswith(starts))
        return [
            _worked(sum(map(solved, records)), len(records)),
            "%d" % sum(bool(r.get("timed_out")) for r in records),
            "%d" % sum(not has_telemetry(r) for r in records),
            "",
            "%d" % final["1 whole proof, first round"],
            "%d" % by("1 whole proof, after"),
            "%d" % by("2 "),
            "%d" % by("3 "),
            "%d" % by("classic", "plain loop"),
            "",
            _worked(total("sketch", "sketches_valid"), total("sketch", "sketches_generated")),
            _worked(total("sketch", "complete_proofs_verified"), total("sketch", "complete_proofs_checked")),
            _worked(total("sketch", "holes_proved"), total("sketch", "holes")),
            _worked(total("sketch", "holes_proved_by_search"), total("sketch", "holes_searched")),
            _worked(total("sketch", "holes_refuted"), total("sketch", "refutation_checks")),
            _worked(total("pareto", "selected_verified"), total("pareto", "calls")),
            _worked(total("refinement", "rule_verified"), total("refinement", "rule_repairs")),
            _worked(total("refinement", "model_verified"), total("refinement", "model_rounds")),
            _worked(total("refinement", "replan_verified"), total("refinement", "replans")),
            _worked(total("completion", "verified"), total("completion", "calls")),
            _worked(total("sera", "recovered"), total("sera", "calls")),
            "",
            "%d" % used("sketch"), "%d" % used("refinement"), "%d" % used("planner"),
            "%d" % used("pgtm"), "%d" % used("dpps"), "%d" % used("convergence"), "%d" % used("sera"),
        ]

    labels = [
        "problems solved / done", "problems timed out", "problems without component data",
        "SOLVED BY",
        "  step 1: prover, first round", "  step 1: prover, Lean-feedback rounds", "  stage 2: sketch and gap proofs",
        "  stage 3: refinement and replanning", "  classic pipeline",
        "WORKED / TRIED",
        "  sketches Lean accepted", "  gap-free replies that were proofs", "  gaps proved",
        "  gap search (PGTM + DPPS)", "  false gaps found (refutation)", "  Pareto picks that verified",
        "  rule repair", "  model or prover repair", "  replanning", "  partial completion", "  error repair (SERA)",
        "PROBLEMS THAT REACHED",
        "  sketch stage", "  refinement", "  classic planner", "  PGTM", "  DPPS", "  Convergence", "  SERA",
    ]
    columns = [column(run) for run in runs]
    lines = table(["component"] + [run.label for run in runs],
                  [[label] + [values[i] for values in columns] for i, label in enumerate(labels)])
    lines.append("  Problems without component data (timed out in older runs) are missing from WORKED / TRIED and REACHED.")
    return lines


def section_time(runs):
    rows = []
    for run in runs:
        records = list(run.records.values())
        wall = sum(_num(r.get("wall_time_seconds")) for r in records)
        step1 = sum(metric(r, "whole_proof", "seconds") for r in records)
        sketch = sum(metric(r, "sketch", "seconds") for r in records)
        refine = sum(metric(r, "refinement", "seconds") for r in records)
        share = lambda part: "%.1f h (%.0f%%)" % (part / 3600.0, 100.0 * part / wall) if wall else "-"
        rows.append([run.label, "%.1f h" % (wall / 3600.0), share(step1), share(sketch), share(refine),
                     share(max(0.0, wall - step1 - sketch - refine))])
    return ["[7] Where the time went (problems without telemetry count only in 'rest')"] + table(
        ["run", "wall", "step 1", "stage 2 sketch", "stage 3 refinement", "rest (checks, overhead, timeouts)"], rows)


def section_paired(main, others, baseline):
    lines = ["[8] Paired with %s (same problems only)" % main.label]
    rows = []
    for other in others:
        common = sorted(set(main.records) & set(other.records))
        a = [k for k in common if solved(main.records[k]) and not solved(other.records[k])]
        b = [k for k in common if solved(other.records[k]) and not solved(main.records[k])]
        both = sum(1 for k in common if solved(main.records[k]) and solved(other.records[k]))
        rows.append([other.label, len(common), both, len(a), len(b), len(common) - both - len(a) - len(b),
                     "%.3g" % mcnemar_p(len(a), len(b))])
    lines += table(["vs", "common", "both", "only " + main.label, "only other", "neither", "McNemar p"], rows)
    if baseline is not None and not baseline.missing:
        common = sorted(set(main.records) & set(baseline.records))
        hard = [k for k in common if not solved(baseline.records[k])]
        wins = Counter(final_component(main.records[k]) for k in hard if solved(main.records[k]))
        step1_wins = sum(v for label, v in wins.items() if label.startswith("1 "))
        later_wins = sum(wins.values()) - step1_wins
        losses = [k for k in common if solved(baseline.records[k]) and not solved(main.records[k])]
        lines.append("  hard subset (%s fails it): %d problems; %s solves %d of them:"
                     % (baseline.label, len(hard), main.label, sum(wins.values())))
        lines.append("    %d in step 1 -- same code as the baseline, so run-to-run noise" % step1_wins)
        lines.append("    %d in stages 2-3 -- what sketching, refinement and replanning add" % later_wins)
        for label in ordered(set(wins), LABEL_ORDER):
            if not label.startswith("1 "):
                lines.append("      %-43s %d" % (label, wins[label]))
        lines.append("  %s solves but %s does not: %d%s" % (
            baseline.label, main.label, len(losses),
            (" (" + ", ".join(k.split("/")[-1] for k in losses[:12]) + (", ..." if len(losses) > 12 else "") + ")")
            if losses else ""))
    return lines


def problem_list(run):
    lines = ["[9] %s, every problem" % run.label]
    for key in sorted(run.records):
        record = run.records[key]
        lines.append("  %-62s %-5s %-42s %5.0f s" % (
            key, "PASS" if solved(record) else "fail",
            final_component(record) or stuck_at(record), _num(record.get("wall_time_seconds"))))
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", action="append", default=[], metavar="LABEL=PATH",
                        help="QEDAI run to report on (repeatable; the first is paired with the others)")
    parser.add_argument("--baseline", metavar="LABEL=PATH",
                        help="prover alone with the same Lean-feedback rounds: defines the hard subset")
    parser.add_argument("--compare", action="append", default=[], metavar="LABEL=PATH",
                        help="run used only in the paired comparison (e.g. alone with 8 samples, v1)")
    parser.add_argument("--title", default="", help="heading, e.g. the prover")
    parser.add_argument("--problems", action="store_true", help="also list every problem of the first run")
    parser.add_argument("--scoreboard", action="store_true",
                        help="only one table: every component of every --run side by side")
    args = parser.parse_args(argv)
    if not args.run:
        parser.error("give at least one --run LABEL=PATH")

    runs = [load_run(spec) for spec in args.run]
    baseline = load_run(args.baseline) if args.baseline else None
    compares = [load_run(spec) for spec in args.compare]
    out = ["==== %s ====" % args.title] if args.title else []
    if args.scoreboard:
        out += ["  %s: not found, skipped (%s)" % (run.label, run.path) for run in runs if run.missing]
        shown = [run for run in runs if not run.missing]
        out += scoreboard(shown) if shown else ["no run found"]
        print("\n".join(out))
        return 0 if shown else 1
    for run in runs + ([baseline] if baseline else []) + compares:
        state = "missing, skipped" if run.missing else "%d problems%s" % (
            len(run.records), ", %d unreadable lines" % run.skipped_lines if run.skipped_lines else "")
        out.append("  %-12s %s  (%s)" % (run.label, run.path, state))
    present = [run for run in runs if not run.missing]
    if not present:
        out.append("no run found")
        print("\n".join(out))
        return 1
    reported = present + ([baseline] if baseline and not baseline.missing else [])
    counts = [len(run.records) for run in reported + [c for c in compares if not c.missing]]
    if len(set(counts)) > 1 or (counts and max(counts) < 244):
        out.append("  NOTE: unfinished or unequal runs -- counts and p-values are for orientation only")
    blocks = [section_overview(reported), section_final(reported), section_step1(reported)]
    for run in present:
        blocks += [section_sketch(run), section_refinement(run)]
    blocks += [section_classic(reported), section_time(reported)]
    others = present[1:] + ([baseline] if baseline and not baseline.missing else []) + [
        c for c in compares if not c.missing]
    if others:
        blocks.append(section_paired(present[0], others, baseline))
    if args.problems:
        blocks.append(problem_list(present[0]))
    for block in blocks:
        if block:
            out += [""] + block
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
