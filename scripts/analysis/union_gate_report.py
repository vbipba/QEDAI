#!/usr/bin/env python3
"""Union analysis and final-gate statistics over every finished QEDAI run.

Walks one or more ``benchmark_results`` trees, finds every arm folder that holds
an ``attempts.jsonl`` (model alone, plain loop, self-correction, QEDAI, classic
loop), applies ``axiom_recheck.json`` where a run has one, and reports per
benchmark:

  [0] the runs found and how each was classified;
  [1] UNION: problems solved by any baseline arm at any budget (B) against
      problems solved by any QEDAI arm (Q); the problems only QEDAI ever solved,
      split into those a later stage (sketch, gap proofs, refinement, classic
      loop) produced and those stage 1 produced (stage 1 is the baseline's code,
      so those are run-to-run noise); and the headline set L = problems that a
      later stage solved and that no stage-1 run, baseline or QEDAI, ever solved;
  [2] NOISE: pairwise discordant counts between stage-1 outcomes of runs of the
      same prover (how many problems exactly one of two runs solved);
  [3] CASES: every problem a later stage ever solved, with the runs and stages
      that solved it and whether stage 1 anywhere solved it too;
  [4] GATE: per run, how many pipeline-accepted proofs the final gate rejected
      and why (statement changed, fresh kernel check failed or timed out, axioms,
      QED_LEAF), and what the axiom re-check changed afterwards.

Standard library only, Python 3.6 grammar, so it runs with /usr/bin/python3:

    python3 union_gate_report.py ~/QEDAI/benchmark_results ~/QEDAI-v2/benchmark_results
    python3 union_gate_report.py ROOT [ROOT ...] --json union_gate.json --exclude crashed,smoke

Arms are classified by folder name: ``qedai-*`` and ``classic-*`` are QEDAI
arms, ``alone-*``, ``loop-*`` and ``selfcorrect*`` are baselines; anything else
is listed and left out.  Folders whose path contains an ``--exclude`` word are
left out too (default: crashed, statements-check, smoke, dry-run).
"""

import argparse
import json
import os
import sys
from collections import Counter, OrderedDict, defaultdict

STEP1 = ("whole_proof", "prover_only")
QEDAI_PREFIXES = ("qedai", "classic")
BASELINE_PREFIXES = ("alone", "loop", "selfcorrect", "self-corr", "baseline")
DEFAULT_EXCLUDE = "crashed,statements-check,smoke,dry-run"


# ----------------------------------------------------------------- loading

def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def metric(record, component, key):
    block = (record.get("component_metrics") or {}).get(component) or {}
    return _num(block.get(key, 0)) if isinstance(block, dict) else 0.0


def solved(record):
    return bool(record.get("benchmark_success"))


def final_label(record):
    """Which step produced the verified proof (None if unsolved); same rules as
    component_report.py."""
    if not solved(record):
        return None
    strategy = str(record.get("planning_strategy") or "")
    if strategy in STEP1:
        rounds = int(metric(record, "whole_proof", "revision_rounds"))
        return "1 whole proof, round %d" % rounds
    if strategy == "sketch_prove":
        if metric(record, "sketch", "complete_proofs_verified") and not metric(record, "sketch", "holes_proved"):
            return "2 complete proof by the planner"
        if metric(record, "sketch", "holes_proved_by_search"):
            return "2 sketch + gap proofs (gap search)"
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
    if strategy == "partial_completion":
        return "2 partial completion"
    if strategy == "":
        # Older records: tell the whole-proof step from the classic chain by what ran.
        used = record.get("components_used") or []
        classic_ran = "ProofPlanningStep" in used or any(
            metric(record, name, "calls") for name in ("planner", "convergence", "pareto", "sera"))
        if "WholeProofStep" in used and not classic_ran:
            return "1 whole proof (no strategy recorded)"
        if classic_ran:
            return "classic: (no strategy recorded)"
        return "1 whole proof (no strategy recorded)"
    return "classic: %s" % strategy


def is_stage1(label):
    """Stage-1 solves are the baseline's own code: whole proof with Lean-feedback
    rounds, or the plain loop."""
    return label is not None and (label.startswith("1 ") or label == "plain loop")


class Run(object):
    def __init__(self, path, benchmark, rundir, arm, kind, model):
        self.path = path
        self.benchmark = benchmark
        self.rundir = rundir
        self.arm = arm
        self.kind = kind            # "QEDAI", "BASELINE" or "OTHER"
        self.model = model
        self.label = "%s/%s" % (rundir, arm)
        self.records = OrderedDict()  # problem_key -> kept record
        self.skipped = 0
        self.recheck_changes = Counter()
        self.recheck_present = False

    def load(self):
        attempts = os.path.join(self.path, "attempts.jsonl")
        with open(attempts, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    self.skipped += 1
                    continue
                key = record.get("problem_key") or record.get("dataset_id")
                if not key:
                    self.skipped += 1
                    continue
                key = str(key)
                old = self.records.get(key)
                # keep the first attempt that solved the problem, else the latest
                if old is None or not solved(old):
                    self.records[key] = record
        recheck = os.path.join(self.path, "axiom_recheck.json")
        if os.path.isfile(recheck):
            self.recheck_present = True
            with open(recheck, encoding="utf-8") as handle:
                items = json.load(handle).get("results", [])
            by_key_attempt, by_key = {}, {}
            for item in items:
                k = str(item.get("problem_key"))
                by_key_attempt[(k, int(item.get("attempt", 1)))] = item
                by_key[k] = item
            for key, record in self.records.items():
                item = by_key_attempt.get((key, int(record.get("attempt", 1)))) or by_key.get(key)
                if item is None or not record.get("final_verification_success"):
                    continue
                before = solved(record)
                after = bool(item.get("ok"))
                record["benchmark_success"] = after
                record["axiom_recheck_verdict"] = str(item.get("verdict") or "")
                if before != after:
                    self.recheck_changes["%s -> %s" % ("accepted" if before else "rejected",
                                                       "accepted" if after else "rejected")] += 1
                    self.recheck_changes["verdict " + record["axiom_recheck_verdict"]] += 1


def classify_arm(arm):
    name = arm.lower()
    for prefix in QEDAI_PREFIXES:
        if name.startswith(prefix):
            return "QEDAI"
    for prefix in BASELINE_PREFIXES:
        if name.startswith(prefix):
            return "BASELINE"
    return "OTHER"


def model_of(arm, label="", model_map=()):
    """Prover name from the arm folder (qedai-goedel -> goedel; alone64k -> unknown,
    budget-like tokens are skipped).  ``model_map`` holds (substring of
    'rundir/arm', model) pairs that override the guess; the first match wins."""
    for needle, model in model_map:
        if needle and needle in label:
            return model
    name = arm.lower()
    for prefix in QEDAI_PREFIXES + BASELINE_PREFIXES:
        if name.startswith(prefix):
            rest = name[len(prefix):].lstrip("-_")
            parts = [p for p in rest.replace("_", "-").split("-") if p and not p.rstrip("k").isdigit()]
            return parts[0] if parts else "unknown"
    return "unknown"


def benchmark_of(path):
    parts = os.path.normpath(path).split(os.sep)
    for index, part in enumerate(parts):
        if part == "benchmark_results" and index + 1 < len(parts):
            return parts[index + 1]
    return parts[-3] if len(parts) >= 3 else "unknown"


def discover(roots, exclude, model_map=()):
    runs, seen, excluded, other = [], set(), [], []
    for root in roots:
        root = os.path.expanduser(root)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            dirnames.sort()
            if "attempts.jsonl" not in filenames:
                continue
            real = os.path.realpath(os.path.join(dirpath, "attempts.jsonl"))
            if real in seen:            # symlinked arm folders point at the same run
                continue
            seen.add(real)
            lowered = dirpath.lower()
            if any(word and word in lowered for word in exclude):
                excluded.append(dirpath)
                continue
            arm = os.path.basename(dirpath)
            rundir = os.path.basename(os.path.dirname(dirpath))
            kind = classify_arm(arm)
            run = Run(dirpath, benchmark_of(dirpath), rundir, arm, kind,
                      model_of(arm, "%s/%s" % (rundir, arm), model_map))
            if kind == "OTHER":
                other.append(dirpath)
                continue
            try:
                run.load()
            except (OSError, ValueError) as exc:
                other.append("%s (unreadable: %s)" % (dirpath, exc))
                continue
            if run.records:
                runs.append(run)
    return runs, excluded, other


# ----------------------------------------------------------------- helpers

def table(headers, rows):
    cells = [[str(c) for c in headers]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    out = []
    for index, row in enumerate(cells):
        out.append("  " + "  ".join(
            cell.ljust(width) if column == 0 else cell.rjust(width)
            for column, (cell, width) in enumerate(zip(row, widths))))
        if index == 0:
            out.append("  " + "  ".join("-" * width for width in widths))
    return out


def short(key):
    return key.split("/")[-1]


# ----------------------------------------------------------------- sections

def section_inventory(runs, excluded, other):
    lines = ["[0] Runs found (one line per arm folder; symlinked duplicates skipped)"]
    rows = []
    for run in runs:
        n = len(run.records)
        later = sum(1 for r in run.records.values() if solved(r) and not is_stage1(final_label(r)))
        rows.append([run.benchmark, run.label, run.kind, run.model, n,
                     sum(solved(r) for r in run.records.values()), later,
                     "yes" if run.recheck_present else "-",
                     run.skipped or "-"])
    lines += table(["benchmark", "run/arm", "kind", "model", "problems", "solved",
                    "by later stage", "axiom recheck", "bad lines"], rows)
    for path in excluded:
        lines.append("  excluded by name: %s" % path)
    for path in other:
        lines.append("  not classified, left out: %s" % path)
    return lines


def union_for(runs):
    """Per-problem solve facts over a list of runs."""
    facts = {}
    for run in runs:
        for key, record in run.records.items():
            fact = facts.setdefault(key, {
                "category": str(record.get("category") or ""),
                "attempted": 0, "base": [], "q_stage1": [], "q_later": [], "wall_later": []})
            fact["attempted"] += 1
            if not solved(record):
                continue
            label = final_label(record)
            if run.kind == "BASELINE":
                fact["base"].append(run.label)
            elif is_stage1(label):
                fact["q_stage1"].append(run.label)
            else:
                fact["q_later"].append("%s [%s]" % (run.label, label))
                fact["wall_later"].append(_num(record.get("wall_time_seconds")))
    return facts


def union_rows(title, facts):
    base = set(k for k, f in facts.items() if f["base"])
    q = set(k for k, f in facts.items() if f["q_stage1"] or f["q_later"])
    stage1_any = set(k for k, f in facts.items() if f["base"] or f["q_stage1"])
    later_any = set(k for k, f in facts.items() if f["q_later"])
    only_q = q - base
    only_q_later = set(k for k in only_q if facts[k]["q_later"])
    only_q_stage1 = only_q - only_q_later
    headline = later_any - stage1_any
    return [
        [title, len(facts), len(base), len(q), len(base | q), len(only_q), len(only_q_later),
         len(only_q_stage1), len(base - q), len(later_any), len(later_any & stage1_any), len(headline)],
    ], headline


def section_union(benchmark, runs):
    lines = ["[1] UNION over all runs of %s" % benchmark,
             "  B = solved by any baseline arm (alone at any sample count, plain loop, self-correction)",
             "  Q = solved by any QEDAI arm; 'only Q, later' = a later stage produced the proof in some run;",
             "  'only Q, stage 1' = only stage 1 did, which is the baseline's code (noise);",
             "  L = solved by a later stage AND never by stage 1 of any run, baseline or QEDAI."]
    rows = []
    headlines = {}
    facts_all = union_for(runs)
    row, headline = union_rows("all models pooled", facts_all)
    rows += row
    headlines["pooled"] = headline
    models = sorted(set(run.model for run in runs))
    for model in models:
        subset = [run for run in runs if run.model == model]
        if not any(run.kind == "QEDAI" for run in subset):
            continue
        facts = union_for(subset)
        row, headline = union_rows(model, facts)
        rows += row
        headlines[model] = headline
    lines += table(["runs of", "problems", "B", "Q", "B or Q", "only Q", "only Q, later", "only Q, stage 1",
                    "only B", "later any", "later but stage 1 too", "L"], rows)
    for name, keys in headlines.items():
        if keys:
            lines.append("  L (%s): %s" % (name, ", ".join(sorted(short(k) for k in keys))))
    lines.append("  Note: the pooled row unions different provers, i.e. an ensemble; the per-model rows are the"
                 " comparison the paper makes.")
    return lines, facts_all, headlines


def section_noise(benchmark, runs):
    lines = ["[2] NOISE: stage-1 outcomes, pairwise discordant problems (solved by exactly one of the two runs)",
             "  Stage 1 of a QEDAI arm is the same code as a baseline arm with the same sample count and"
             " revision rounds; budgets differ between run folders, so read pairs with equal settings."]
    by_model = defaultdict(list)
    for run in runs:
        by_model[run.model].append(run)
    for model in sorted(by_model):
        subset = by_model[model]
        if len(subset) < 2:
            continue
        outcomes = []
        for run in subset:
            outcome = {}
            for key, record in run.records.items():
                label = final_label(record)
                outcome[key] = bool(label) and is_stage1(label)
            outcomes.append((run, outcome))
        lines.append("  %s (%s):" % (model, benchmark))
        rows = []
        for i, (run_a, out_a) in enumerate(outcomes):
            for run_b, out_b in outcomes[i + 1:]:
                common = set(out_a) & set(out_b)
                if not common:
                    continue
                only_a = sum(1 for k in common if out_a[k] and not out_b[k])
                only_b = sum(1 for k in common if out_b[k] and not out_a[k])
                both = sum(1 for k in common if out_a[k] and out_b[k])
                rows.append([run_a.label, run_b.label, len(common), both, only_a, only_b, only_a + only_b])
        lines += table(["run A", "run B", "common", "both", "only A", "only B", "discordant"], rows)
    return lines


def section_cases(benchmark, facts):
    lines = ["[3] CASES of %s: every problem a later stage ever solved (L first)" % benchmark,
             "  'stage-1 runs solving it' counts baseline runs and QEDAI runs whose stage 1 solved it."]
    rows = []
    items = []
    for key, fact in facts.items():
        if not fact["q_later"]:
            continue
        stage1_runs = len(fact["base"]) + len(fact["q_stage1"])
        items.append((0 if stage1_runs == 0 else 1, key, fact, stage1_runs))
    items.sort(key=lambda item: (item[0], item[1]))
    for flag, key, fact, stage1_runs in items:
        rows.append([
            "L" if flag == 0 else "", short(key), fact["category"] or "-", fact["attempted"], stage1_runs,
            len(fact["q_later"]), "%.0f" % min(fact["wall_later"]) if fact["wall_later"] else "-",
            "; ".join(fact["q_later"])])
    if not rows:
        lines.append("  no later-stage solve in any run")
        return lines
    lines += table(["", "problem", "category", "runs attempting", "stage-1 runs solving it",
                    "later-stage solves", "min wall s", "runs [stage] that solved it by a later stage"], rows)
    return lines


def gate_counts(run):
    c = Counter()
    axioms = Counter()
    for record in run.records.values():
        c["problems"] += 1
        if record.get("timed_out"):
            c["timed out"] += 1
        if not record.get("pipeline_success"):
            continue
        c["pipeline accepted"] += 1
        if not record.get("statement_match", True):
            c["statement changed"] += 1
            continue
        if record.get("prefix_match") is False:
            c["preamble changed"] += 1
            continue
        if not record.get("final_verification_attempted"):
            c["fresh check not run"] += 1
            continue
        if not record.get("final_verification_success"):
            if str(record.get("failure_category") or "") == "lean_timeout" or \
                    "timed out" in str(record.get("error_message") or "").lower():
                c["fresh check timed out"] += 1
            else:
                c["fresh check failed"] += 1
            continue
        axiom_report = record.get("axioms") or {}
        if isinstance(axiom_report, dict) and axiom_report.get("attempted") and not axiom_report.get("ok", True):
            c["axioms not permitted"] += 1
            for name in axiom_report.get("axioms") or []:
                axioms[str(name)] += 1
            continue
        verdict = str(record.get("axiom_recheck_verdict") or "")
        if verdict and verdict != "pass" and not solved(record):
            c["axiom re-check rejected"] += 1
            axioms["recheck:" + verdict] += 1
            continue
        gate = record.get("qed_leaf") or {}
        if isinstance(gate, dict) and gate.get("attempted"):
            c["QED_LEAF checked"] += 1
            if gate.get("status") != "passed":
                c["QED_LEAF not passed"] += 1
                if not solved(record):
                    c["QED_LEAF rejected"] += 1
                    continue
        if solved(record):
            c["accepted"] += 1
        else:
            c["rejected, other"] += 1
    return c, axioms


GATE_COLUMNS = ["problems", "timed out", "pipeline accepted", "statement changed", "preamble changed",
                "fresh check not run", "fresh check failed", "fresh check timed out", "axioms not permitted",
                "axiom re-check rejected", "QED_LEAF checked", "QED_LEAF not passed", "QED_LEAF rejected",
                "rejected, other", "accepted"]


def section_gate(benchmark, runs):
    lines = ["[4] GATE of %s: what happened to the proofs the pipeline accepted" % benchmark,
             "  'pipeline accepted' = the arm's own Lean check passed (for alone arms: the model's proof);",
             "  the final gate then requires the unchanged statement, a fresh kernel check, permitted axioms"
             " and, where on, QED_LEAF."]
    rows, totals, axioms_total = [], Counter(), Counter()
    for run in runs:
        c, axioms = gate_counts(run)
        totals.update(c)
        axioms_total.update(axioms)
        rows.append([run.label] + [c.get(col, 0) or "-" for col in GATE_COLUMNS])
    rows.append(["TOTAL"] + [totals.get(col, 0) or "-" for col in GATE_COLUMNS])
    lines += table(["run/arm"] + GATE_COLUMNS, rows)
    accepted_by_pipeline = totals.get("pipeline accepted", 0)
    rejected = accepted_by_pipeline - totals.get("accepted", 0)
    if accepted_by_pipeline:
        lines.append("  gate rejected %d of %d pipeline-accepted proofs (%.1f%%)" % (
            rejected, accepted_by_pipeline, 100.0 * rejected / accepted_by_pipeline))
    if axioms_total:
        lines.append("  axioms behind the rejections: " + ", ".join(
            "%s %d" % (name, n) for name, n in axioms_total.most_common()))
    changes = Counter()
    for run in runs:
        changes.update(run.recheck_changes)
    if changes:
        lines.append("  axiom re-check changed verdicts: " + ", ".join(
            "%s %d" % (name, n) for name, n in sorted(changes.items())))
    return lines, totals


# ----------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("roots", nargs="+", help="benchmark_results folders to walk")
    parser.add_argument("--exclude", default=DEFAULT_EXCLUDE,
                        help="comma-separated words; arm folders whose path contains one are left out")
    parser.add_argument("--json", default="", help="also write the per-benchmark sets to this file")
    parser.add_argument("--model-map", default="",
                        help="comma-separated SUBSTRING=MODEL pairs matched against 'rundir/arm', e.g. "
                             "hard/qedai-kimi=kimina,64k=kimi; overrides the prover guessed from the arm name")
    args = parser.parse_args(argv)
    exclude = [w.strip().lower() for w in args.exclude.split(",") if w.strip()]
    model_map = [tuple(item.split("=", 1)) for item in args.model_map.split(",") if "=" in item]

    runs, excluded, other = discover(args.roots, exclude, model_map)
    out = section_inventory(runs, excluded, other)
    if not runs:
        out.append("no runs found")
        print("\n".join(out))
        return 1
    dump = {}
    benchmarks = sorted(set(run.benchmark for run in runs))
    for benchmark in benchmarks:
        subset = [run for run in runs if run.benchmark == benchmark]
        out += ["", "=" * 78, "BENCHMARK %s: %d arms (%d QEDAI, %d baseline)" % (
            benchmark, len(subset), sum(run.kind == "QEDAI" for run in subset),
            sum(run.kind == "BASELINE" for run in subset))]
        union_lines, facts, headlines = section_union(benchmark, subset)
        out += [""] + union_lines
        out += [""] + section_noise(benchmark, subset)
        out += [""] + section_cases(benchmark, facts)
        gate_lines, gate_totals = section_gate(benchmark, subset)
        out += [""] + gate_lines
        dump[benchmark] = {
            "L": {name: sorted(keys) for name, keys in headlines.items()},
            "later_stage_solves": {k: f["q_later"] for k, f in facts.items() if f["q_later"]},
            "gate_totals": dict(gate_totals),
        }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(dump, handle, indent=2, sort_keys=True)
        out.append("")
        out.append("wrote %s" % args.json)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
