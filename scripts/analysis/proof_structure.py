#!/usr/bin/env python3
"""Structure of accepted Lean proofs: does a model decompose by itself?

For every solved problem of each --run it reads the accepted proof and counts

  lines     non-blank lines outside comments
  aux       auxiliary declarations besides the benchmark theorem (lemma,
            theorem, def, abbrev), and of them gap lemmas (qedai_hole_*)
  top       statements at the top level of the main proof
  facts     intermediate facts at that top level: have and suffices
  obtain    obtain / rcases at that top level
  set       set / let / generalize at that top level (named substitutions)
  haves     have statements anywhere in the proof
  cases     case analyses anywhere: by_cases, cases, cases', rcases or obtain
            with an alternative pattern, induction, interval_cases,
            fin_cases, split_ifs, match
  calc      calc blocks

Per run it prints medians and means and the share of proofs with at least two
top-level facts or an auxiliary lemma, then one line per problem.

--subset LABEL restricts every run to the problems of that run (for example
the 46 problems of the planner study), so that runs are compared on the same
problems.  --pair CONTROL=PLANNER sets the control's proofs next to what the
same model wrote as planner on the same problem: the gaps of the sketches
it tried, from the planner arm's telemetry, and the gap lemmas of its
accepted proof if it solved the problem.  The tried gaps are not a count per
Lean-valid sketch: the sketch step tries at most two valid sketches per call,
those with the fewest gaps, and counts only their gaps.  The gap lemmas of an
accepted proof are the exact gap count of that sketch.

Standard library only, Python 3.6 grammar:

    R=$HOME/QEDAI-v2/benchmark_results/minif2f
    /usr/bin/python3 ~/proof_structure.py \\
        --run opus=$R/compare-test-e1-claude/alone-claude \\
        --run opus64k=$R/compare-test-e1-claude-64k/alone-claude \\
        --run kimi=$R/compare-test-e1-kimi/alone-kimi \\
        --run plan-opus=$R/compare-test-e1-claude/qedai-kimina \\
        --run plan-kimi=$R/compare-test-e1-kimi/qedai-kimina \\
        --run plan-qwen=$R/compare-test-e1-qwen/qedai-kimina \\
        --run goedel-sc=$R/compare-test-selfcorrect-r4/alone-goedel \\
        --run kimina-sc=$R/compare-test-selfcorrect-r4/alone-kimina \\
        --subset opus --pair opus=plan-opus --pair kimi=plan-kimi \\
        --out ~/proof_structure.txt --json ~/proof_structure.json
"""

import argparse
import io
import json
import os
import re
import statistics
import sys

STEP1 = ("whole_proof", "prover_only")
DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+|noncomputable\s+)*"
                  r"(theorem|lemma|def|abbrev|instance|example)\b\s*([^\s:({\[]*)")
CASE_WORDS = re.compile(r"(?<![\w.'])(by_cases|cases'|cases|induction'|induction|interval_cases|fin_cases|split_ifs|match)(?![\w'])")
RCASES = re.compile(r"(?<![\w.'])(rcases|obtain)(?![\w'])[^\n]*\|")
HAVE_ANY = re.compile(r"(?<![\w.'])have(?![\w'])")
CALC = re.compile(r"(?<![\w.'])calc(?![\w'])")
FEATURES = ("lines", "aux", "gaps", "top", "facts", "obtain", "set", "haves", "cases", "calc")


# ---------------------------------------------------------------- records

class Run(object):
    def __init__(self, label, folder, records, missing):
        self.label = label
        self.folder = folder
        self.records = records
        self.missing = missing


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def solved(record):
    return bool(record.get("benchmark_success"))


def metric(record, component, key):
    value = (record.get("component_metrics") or {}).get(component) or {}
    return num(value.get(key, 0)) if isinstance(value, dict) else 0.0


def bare_id(key, record):
    return str(record.get("dataset_id") or key).split("/")[-1]


def load_run(spec):
    label, sep, path = spec.partition("=")
    if not sep:
        label, path = os.path.basename(os.path.normpath(spec)), spec
    path = os.path.expanduser(path.strip())
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    file = os.path.join(path, "attempts.jsonl") if os.path.isdir(path) else path
    if not os.path.isfile(file):
        return Run(label.strip(), folder, {}, True)
    records = {}
    with io.open(file, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            key = bare_id(record.get("problem_key") or "", record)
            if not key:
                continue
            old = records.get(key)
            if old is None or not solved(old):
                records[key] = record
    return Run(label.strip(), folder, records, False)


def step_label(record):
    if not solved(record):
        return "unsolved"
    strategy = str(record.get("planning_strategy") or "")
    if strategy in STEP1:
        rounds = int(metric(record, "whole_proof", "revision_rounds"))
        return "stage 1, round %d" % rounds if rounds else "stage 1, first round"
    if strategy == "sketch_prove":
        return "sketch + gaps"
    if strategy == "refinement":
        return "refinement"
    return strategy or "unknown"


def proof_source(run, record):
    path = record.get("proof_file")
    if not path:
        return None
    full = os.path.join(run.folder, path)
    if not os.path.isfile(full):
        return None
    with io.open(full, encoding="utf-8", errors="replace") as handle:
        return handle.read()


# ---------------------------------------------------------------- Lean text

def strip_comments(source):
    """Remove -- line comments and (nested) /- -/ block comments, keep newlines."""
    out, i, depth, n = [], 0, 0, len(source)
    in_string = False
    while i < n:
        two = source[i:i + 2]
        ch = source[i]
        if depth:
            if two == "/-":
                depth += 1
                i += 2
            elif two == "-/":
                depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif two == "/-":
            depth = 1
            i += 2
        elif two == "--":
            while i < n and source[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def indent(line):
    return len(line) - len(line.lstrip(" "))


def analyse(source, theorem_name):
    text = strip_comments(source)
    lines = text.splitlines()
    starts = []
    for index, line in enumerate(lines):
        match = DECL.match(line)
        if match:
            starts.append((index, match.group(1), match.group(2)))
    decls = []
    for position, (index, kind, name) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        decls.append((kind, name, index, end))
    main = [d for d in decls if d[1] == theorem_name] or [d for d in decls if d[0] in ("theorem", "lemma")][-1:]
    aux = [d for d in decls if d not in main and d[0] in ("theorem", "lemma", "def", "abbrev")]
    gaps = [d for d in aux if d[1].startswith("qedai_hole")]
    result = dict((key, 0) for key in FEATURES)
    result["lines"] = sum(1 for line in lines if line.strip() and not line.strip().startswith(("import ", "open ", "set_option ")))
    result["aux"] = len(aux)
    result["gaps"] = len(gaps)
    result["haves"] = len(HAVE_ANY.findall(text))
    result["cases"] = len(CASE_WORDS.findall(text)) + len(RCASES.findall(text))
    result["calc"] = len(CALC.findall(text))
    if not main:
        return result
    kind, name, start, end = main[0]
    body = []
    for index in range(start, end):
        if ":= by" in lines[index] or lines[index].rstrip().endswith(":=") or lines[index].strip() == "by":
            after = lines[index].split(":= by", 1)[1].strip() if ":= by" in lines[index] else ""
            body = ([" " * (indent(lines[index]) + 2) + after] if after else []) + lines[index + 1:end]
            break
    body = [line for line in body if line.strip()]
    if body and body[0].strip() == "by":
        body = body[1:]
    if not body:
        return result
    base = min(indent(line) for line in body)
    top = [line.strip() for line in body if indent(line) == base]
    result["top"] = len(top)
    result["facts"] = sum(1 for line in top if re.match(r"(have|suffices)(?![\w'])", line))
    result["obtain"] = sum(1 for line in top if re.match(r"(obtain|rcases)(?![\w'])", line))
    result["set"] = sum(1 for line in top if re.match(r"(set|let|generalize)(?![\w'])", line))
    return result


# ---------------------------------------------------------------- output

def fmt(value):
    return ("%.1f" % value).rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


def summarise(rows):
    if not rows:
        return None
    out = {"proofs": len(rows)}
    for key in FEATURES:
        values = [row[key] for row in rows]
        out[key + "_median"] = statistics.median(values)
        out[key + "_mean"] = round(sum(values) / float(len(values)), 1)
    out["share_two_facts_or_aux"] = round(
        sum(1 for row in rows if row["facts"] >= 2 or row["aux"] - row["gaps"] >= 1) / float(len(rows)), 2)
    out["share_any_case_split"] = round(sum(1 for row in rows if row["cases"]) / float(len(rows)), 2)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=PATH",
                        help="an arm folder or attempts.jsonl; repeat for each run")
    parser.add_argument("--subset", metavar="LABEL", help="restrict every run to the problems of this run")
    parser.add_argument("--pair", action="append", default=[], metavar="CONTROL=PLANNER",
                        help="labels of a model-alone control and the planner arm with that model as sketch writer")
    parser.add_argument("--out", help="write the report to this file (UTF-8) instead of stdout")
    parser.add_argument("--json", help="also write every per-problem row as JSON")
    args = parser.parse_args(argv)

    runs, order = {}, []
    for spec in args.run:
        run = load_run(spec)
        if run.missing:
            print("run not found: %s" % spec)
            return 1
        if run.label in runs:
            print("duplicate label: %s" % run.label)
            return 1
        runs[run.label] = run
        order.append(run.label)
    subset = None
    if args.subset:
        if args.subset not in runs:
            print("--subset %s is not a --run label" % args.subset)
            return 1
        subset = set(runs[args.subset].records)

    rows, missing_files = {}, {}
    for label in order:
        run = runs[label]
        rows[label], missing_files[label] = [], 0
        for key in sorted(run.records):
            if subset is not None and key not in subset:
                continue
            record = run.records[key]
            if not solved(record):
                continue
            source = proof_source(run, record)
            if source is None:
                missing_files[label] += 1
                continue
            row = analyse(source, str(record.get("theorem_name") or key))
            row["problem"] = key
            row["step"] = step_label(record)
            rows[label].append(row)

    out = ["==== proof structure ====",
           "  %s" % ("restricted to the %d problems of run %s" % (len(subset), args.subset) if subset is not None
                     else "each run on all its problems (runs with different problem sets are not comparable)"),
           "", "Per run (median / mean; facts = top-level have or suffices; aux excludes gap lemmas in the share):"]
    head = "  %-12s %6s %7s" % ("run", "solved", "proofs") + "".join(" %11s" % key for key in FEATURES) + \
        " %9s %9s" % (">=2f|aux", "any case")
    out.append(head)
    summaries = {}
    for label in order:
        run = runs[label]
        keys = [k for k in run.records if subset is None or k in subset]
        solved_count = sum(1 for k in keys if solved(run.records[k]))
        summary = summarise(rows[label])
        summaries[label] = summary
        if summary is None:
            out.append("  %-12s %6d %7d   no proofs to read" % (label, solved_count, 0))
            continue
        cells = "".join(" %11s" % ("%s / %s" % (fmt(summary[k + "_median"]), fmt(summary[k + "_mean"]))) for k in FEATURES)
        out.append("  %-12s %6d %7d%s %9s %9s" % (label, solved_count, summary["proofs"], cells,
                                                 fmt(summary["share_two_facts_or_aux"]), fmt(summary["share_any_case_split"])))
        if missing_files[label]:
            out.append("  %-12s %d solved problems without a readable proof file" % ("", missing_files[label]))

    for pair in args.pair:
        control, sep, planner = pair.partition("=")
        if not sep or control not in runs or planner not in runs:
            out.append("")
            out.append("pair %s: both labels must be --run labels" % pair)
            continue
        out.append("")
        out.append("Pair %s (model alone) against %s (same model as planner, Kimina proves the gaps):" % (control, planner))
        out.append("  %-46s %-20s %4s %5s %4s %5s | %-14s %10s %-16s %4s" % (
            "problem", "control step", "top", "facts", "aux", "cases", "planner valid", "gaps tried", "planner step", "gap lemmas"))
        by_key = dict((row["problem"], row) for row in rows[control])
        prow = dict((row["problem"], row) for row in rows[planner])
        keys = sorted(set(runs[control].records) | set(runs[planner].records))
        if subset is not None:
            keys = [k for k in keys if k in subset]
        pairs_json = []
        for key in keys:
            c = by_key.get(key)
            p = runs[planner].records.get(key)
            valid = int(metric(p, "sketch", "sketches_valid")) if p else 0
            written = int(metric(p, "sketch", "sketches_generated")) if p else 0
            holes = int(metric(p, "sketch", "holes")) if p else 0
            pstep = step_label(p) if p else "not attempted"
            glem = prow[key]["gaps"] if key in prow else 0
            out.append("  %-46s %-20s %4s %5s %4s %5s | %6d of %-5d %10d %-16s %4d" % (
                key[:46], c["step"] if c else (step_label(runs[control].records[key]) if key in runs[control].records else "not attempted"),
                c["top"] if c else 0, c["facts"] if c else 0, c["aux"] if c else 0, c["cases"] if c else 0,
                valid, written, holes, pstep[:16], glem))
            pairs_json.append({"problem": key, "control": c, "planner_valid_sketches": valid,
                               "planner_sketches": written, "planner_gaps_tried": holes, "planner_step": pstep,
                               "planner_gap_lemmas_in_proof": glem})
        summaries["pair:" + pair] = pairs_json

    for label in order:
        out.append("")
        out.append("Problems of %s:" % label)
        out.append("  %-46s %-20s" % ("problem", "step") + "".join(" %6s" % key for key in FEATURES))
        for row in rows[label]:
            out.append("  %-46s %-20s" % (row["problem"][:46], row["step"][:20]) +
                       "".join(" %6d" % row[key] for key in FEATURES))

    text = "\n".join(out) + "\n"
    if args.out:
        with io.open(os.path.expanduser(args.out), "w", encoding="utf-8") as handle:
            handle.write(text)
        print("wrote %s" % args.out)
    else:
        stream = io.open(sys.stdout.fileno(), "w", encoding="utf-8", closefd=False)
        stream.write(text)
        stream.flush()
    if args.json:
        with io.open(os.path.expanduser(args.json), "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"rows": rows, "summaries": summaries}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
