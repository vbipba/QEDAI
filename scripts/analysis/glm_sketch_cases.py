#!/usr/bin/env python3
"""Case material for the problems a QEDAI run solved after stage 1.

Written for the GLM-4.6 run of version 1 (sketch stage after a two-round
revision loop), but it reads any QEDAI arm.  For every problem the run solved
by a later stage it prints:

  * the producing step, the time, and stage 1's effort (revision rounds,
    samples, cut-off replies) with the rest of the stage-1 telemetry;
  * the sketch telemetry (sketches written and Lean-valid, gaps and gaps
    proved, recursive sketches, rejection reasons);
  * the structure of the accepted proof: each gap lemma (qedai_hole_k) with
    its statement and its proof, then the root theorem's body, which is the
    sketch as assembled;
  * the model-alone baseline: solved or not, the tail of its Lean output and,
    if it saved one, the start of its last candidate;
  * with --context-root: every other arm that solved the problem, and how.

A summary table comes first.  Standard library only, Python 3.6 grammar:

    /usr/bin/python3 ~/glm_sketch_cases.py \\
        --run qedai-glm=$HOME/QEDAI/benchmark_results/minif2f/compare-test/qedai-glm \\
        --alone alone-glm=$HOME/QEDAI/benchmark_results/minif2f/compare-test/alone-glm \\
        --context-root $HOME/QEDAI/benchmark_results/minif2f \\
        --context-root $HOME/QEDAI-v2/benchmark_results/minif2f \\
        --out ~/glm_cases.txt --json ~/glm_cases.json
"""

import argparse
import io
import json
import os
import re
import sys

STEP1 = ("whole_proof", "prover_only")
SKETCH_KEYS = (
    ("sketches written", "sketches_generated"), ("Lean-checked", "sketch_checks"),
    ("Lean-valid", "sketches_valid"), ("gaps", "holes"), ("gaps proved", "holes_proved"),
    ("by search", "holes_proved_by_search"), ("refuted", "holes_refuted"),
    ("recursive sketches", "recursive_sketches"), ("gap samples", "lemma_samples"),
    ("gap Lean checks", "lemma_lean_checks"), ("final checks", "final_checks"),
)
SKIP_ARM_WORDS = ("crashed", "smoke")
DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+|noncomputable\s+)*"
                  r"(theorem|lemma|def|abbrev|instance|example)\b\s*([^\s:({\[]*)")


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


def block(record, component):
    value = (record.get("component_metrics") or {}).get(component) or {}
    return value if isinstance(value, dict) else {}


def metric(record, component, key):
    return num(block(record, component).get(key, 0))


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
    """Which step produced the accepted proof (None if unsolved)."""
    if not solved(record):
        return None
    strategy = str(record.get("planning_strategy") or "")
    if strategy in STEP1:
        rounds = int(metric(record, "whole_proof", "revision_rounds"))
        if rounds <= 0:
            return "1 whole proof, first round"
        return "1 whole proof, after %d revision round%s" % (rounds, "" if rounds == 1 else "s")
    if strategy == "sketch_prove":
        if metric(record, "sketch", "holes_proved_by_search"):
            return "2 sketch + gap proofs (gap search used)"
        if metric(record, "sketch", "complete_proofs_verified") and not metric(record, "sketch", "holes_proved"):
            return "2 complete proof by the planner"
        return "2 sketch + gap proofs"
    if strategy == "partial_completion":
        return "2 partial completion"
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


def later_stage(record):
    return solved(record) and str(record.get("planning_strategy") or "") not in STEP1


def proof_source(run, record):
    path = record.get("proof_file")
    if not path:
        return None
    full = os.path.join(run.folder, path)
    if not os.path.isfile(full):
        return None
    with io.open(full, encoding="utf-8", errors="replace") as handle:
        return handle.read()


# ---------------------------------------------------------------- proofs

def declarations(source):
    """Top-level declarations: list of (kind, name, start line, end line)."""
    lines = source.splitlines()
    starts = []
    for index, line in enumerate(lines):
        match = DECL.match(line)
        if match:
            starts.append((index, match.group(1), match.group(2)))
    out = []
    for position, (index, kind, name) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        end = trim_trailing(lines, index, end)
        out.append((kind, name, index, end))
    return out, lines


def trim_trailing(lines, start, end):
    """Drop blank lines and the doc comment of the next declaration from a declaration's end."""
    while True:
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1
        if end > start + 1 and lines[end - 1].rstrip().endswith("-/"):
            back = end - 1
            while back > start and not lines[back].lstrip().startswith("/-"):
                back -= 1
            if back > start and lines[back].startswith("/-"):
                end = back
                continue
        return end


def split_statement(lines, start, end):
    """Statement (one line) and proof lines of a declaration."""
    text, body_from = [], end
    for index in range(start, end):
        line = lines[index]
        if ":=" in line:
            head = line.split(":=", 1)[0]
            text.append(head.strip())
            rest = line.split(":=", 1)[1].strip()
            body_from = index + 1
            body = ([rest] if rest and rest != "by" else []) + lines[body_from:end]
            return " ".join(part for part in text if part), body
        text.append(line.strip())
    return " ".join(text), []


def gap_report(source, theorem_name, gap_lines, root_lines):
    decls, lines = declarations(source)
    gaps = [d for d in decls if d[1].startswith("qedai_hole")]
    others = [d for d in decls if not d[1].startswith("qedai_hole") and d[1] != theorem_name]
    out = ["  accepted proof: %d lines, %d gap lemma%s, %d other auxiliary declaration%s" % (
        len(lines), len(gaps), "" if len(gaps) == 1 else "s", len(others), "" if len(others) == 1 else "s")]
    for kind, name, start, end in gaps:
        statement, body = split_statement(lines, start, end)
        out.append("  gap %s (%d proof lines):" % (name, len(body)))
        out.append("    statement: %s" % statement[:400])
        for line in body[:gap_lines]:
            out.append("    | " + line)
        if len(body) > gap_lines:
            out.append("    | ... (%d more lines)" % (len(body) - gap_lines))
    root = [d for d in decls if d[1] == theorem_name]
    if root:
        kind, name, start, end = root[0]
        out.append("  root theorem %s (the sketch as assembled):" % name)
        for line in lines[start:min(end, start + root_lines)]:
            out.append("    | " + line)
        if end - start > root_lines:
            out.append("    | ... (%d more lines)" % (end - start - root_lines))
    else:
        out.append("  root theorem %s not found; first %d lines of the proof:" % (theorem_name, root_lines))
        out += ["    | " + line for line in lines[:root_lines]]
    return out, len(gaps)


def tail(text, count):
    lines = [line for line in str(text or "").splitlines() if line.strip()]
    return lines[-count:], len(lines)


def nonzero(blockdict, skip=()):
    parts = []
    for key in sorted(blockdict):
        if key in skip:
            continue
        value = blockdict[key]
        if isinstance(value, dict):
            inner = ", ".join("%s %s" % (k, v) for k, v in sorted(value.items()) if v)
            if inner:
                parts.append("%s {%s}" % (key, inner))
        elif isinstance(value, (int, float)) and value:
            parts.append("%s %s" % (key, ("%.0f" % value) if isinstance(value, float) else value))
    return ", ".join(parts)


# ---------------------------------------------------------------- context

def arm_folders(roots):
    found = []
    for root in roots:
        root = os.path.expanduser(root)
        for folder, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d != "proofs"]
            if "attempts.jsonl" in files:
                if any(word in folder for word in SKIP_ARM_WORDS):
                    continue
                label = os.path.relpath(folder, root)
                found.append((os.path.basename(os.path.normpath(root.rstrip("/"))) + ":" + label, folder))
    return found


# ---------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, metavar="LABEL=PATH", help="the QEDAI arm (folder or attempts.jsonl)")
    parser.add_argument("--alone", metavar="LABEL=PATH", help="the same model alone (8 samples)")
    parser.add_argument("--context-root", action="append", default=[], metavar="DIR",
                        help="benchmark_results/<benchmark> folder; every arm below it is checked")
    parser.add_argument("--ids", default="", help="comma-separated problem ids instead of all later-stage solves")
    parser.add_argument("--gap-lines", type=int, default=25, help="lines of each gap proof shown")
    parser.add_argument("--root-lines", type=int, default=60, help="lines of the root theorem shown")
    parser.add_argument("--lean-lines", type=int, default=15, help="lines of the baseline's Lean output shown")
    parser.add_argument("--alone-proof-lines", type=int, default=40, help="lines of the baseline's candidate shown")
    parser.add_argument("--out", help="write the report to this file (UTF-8) instead of stdout")
    parser.add_argument("--json", help="also write the per-problem summary as JSON")
    args = parser.parse_args(argv)

    run = load_run(args.run)
    if run.missing:
        print("run not found: %s" % args.run)
        return 1
    alone = load_run(args.alone) if args.alone else None
    if alone is not None and alone.missing:
        print("baseline not found: %s" % args.alone)
        return 1

    if args.ids.strip():
        keys = [k.strip() for k in args.ids.split(",") if k.strip()]
        absent = [k for k in keys if k not in run.records]
        if absent:
            print("not in the run: %s" % ", ".join(absent))
            return 1
    else:
        keys = sorted(k for k, r in run.records.items() if later_stage(r))

    context = []
    for label, folder in arm_folders(args.context_root):
        if os.path.abspath(folder) in (os.path.abspath(run.folder), os.path.abspath(alone.folder) if alone else ""):
            continue
        other = load_run(label + "=" + folder)
        if not other.missing:
            context.append(other)

    out, summary = [], []
    out.append("==== later-stage cases of %s: %d problem%s ====" % (run.label, len(keys), "" if len(keys) == 1 else "s"))
    out.append("  run: %s (%d records)" % (run.folder, len(run.records)))
    if alone:
        out.append("  baseline: %s (%d records)" % (alone.folder, len(alone.records)))
    if context:
        out.append("  context: %d other arms under %s" % (len(context), ", ".join(args.context_root)))

    details = []
    for key in keys:
        record = run.records[key]
        source = proof_source(run, record)
        theorem = str(record.get("theorem_name") or key)
        lines = ["", "---- %s | %s | %s | %.0f s" % (key, record.get("category") or "?", step_label(record) or "unsolved",
                                                   num(record.get("wall_time_seconds")))]
        wp = block(record, "whole_proof")
        lines.append("  stage 1: %d revision round%s, %d samples, %d cut-off replies" % (
            int(num(wp.get("revision_rounds"))), "" if int(num(wp.get("revision_rounds"))) == 1 else "s",
            int(num(wp.get("samples_generated"))), int(num(wp.get("truncated_replies")))))
        rest = nonzero(wp, skip=("revision_rounds", "samples_generated", "truncated_replies"))
        if rest:
            lines.append("  stage-1 telemetry: " + rest)
        sk = block(record, "sketch")
        parts = ["%s %d" % (label, int(num(sk.get(name)))) for label, name in SKETCH_KEYS if num(sk.get(name))]
        lines.append("  sketch: " + (", ".join(parts) if parts else "no sketch telemetry"))
        rejections = sk.get("sketch_rejections")
        if isinstance(rejections, dict) and rejections:
            lines.append("  sketch rejections: " + ", ".join("%s %s" % kv for kv in sorted(rejections.items())))
        for component in ("completion", "refinement", "dpps", "pgtm", "sera"):
            text = nonzero(block(record, component))
            if text:
                lines.append("  %s: %s" % (component, text))
        gap_count = 0
        if source is None:
            lines.append("  accepted proof: no proof file in the record")
        else:
            report, gap_count = gap_report(source, theorem, args.gap_lines, args.root_lines)
            lines += report

        alone_state = "no baseline"
        if alone:
            base = alone.records.get(key)
            if base is None:
                alone_state = "not attempted"
                lines.append("  %s: not attempted" % alone.label)
            else:
                alone_state = step_label(base) or ("unsolved" + (", timed out" if base.get("timed_out") else ""))
                lines.append("  %s: %s, %.0f s, %d samples" % (alone.label, alone_state, num(base.get("wall_time_seconds")),
                                                              int(metric(base, "whole_proof", "samples_generated"))))
                if not solved(base):
                    kept, total = tail(base.get("lean_output_tail"), args.lean_lines)
                    if not total:
                        lines.append("  its Lean output: none recorded")
                    else:
                        lines.append("  its Lean output, last %d of %d lines:" % (len(kept), total))
                    lines += ["    > " + line[:220] for line in kept]
                    cand = proof_source(alone, base)
                    if cand:
                        cl = cand.splitlines()
                        lines.append("  its last candidate, first %d of %d lines:" % (min(len(cl), args.alone_proof_lines), len(cl)))
                        lines += ["    | " + line for line in cl[:args.alone_proof_lines]]

        solvers = []
        for other in context:
            rec = other.records.get(key)
            if rec is not None and solved(rec):
                solvers.append("%s [%s]" % (other.label, step_label(rec)))
        attempted = sum(1 for other in context if key in other.records)
        if context:
            lines.append("  other arms: %d of %d attempting solved it" % (len(solvers), attempted))
            lines += ["    " + s for s in solvers]
        details += lines
        summary.append({
            "problem": key, "category": record.get("category"), "step": step_label(record),
            "seconds": round(num(record.get("wall_time_seconds"))), "stage1_rounds": int(num(wp.get("revision_rounds"))),
            "stage1_samples": int(num(wp.get("samples_generated"))), "sketches": int(num(sk.get("sketches_generated"))),
            "sketches_valid": int(num(sk.get("sketches_valid"))), "gaps": int(num(sk.get("holes"))),
            "gaps_proved": int(num(sk.get("holes_proved"))), "gap_lemmas_in_proof": gap_count,
            "baseline": alone_state, "other_arms_solving": len(solvers), "other_arms_attempting": attempted,
        })

    out.append("")
    out.append("  %-58s %-30s %6s %6s %9s %10s %-22s %s" % (
        "problem", "step", "s", "rounds", "sk valid", "gaps prvd", "baseline", "others"))
    for row in summary:
        out.append("  %-58s %-30s %6d %6d %4d/%-4d %4d/%-5d %-22s %d/%d" % (
            row["problem"][:58], (row["step"] or "")[:30], row["seconds"], row["stage1_rounds"],
            row["sketches_valid"], row["sketches"], row["gaps_proved"], row["gaps"], row["baseline"][:22],
            row["other_arms_solving"], row["other_arms_attempting"]))
    out += details

    text = "\n".join(out) + "\n"
    if args.out:
        with io.open(os.path.expanduser(args.out), "w", encoding="utf-8") as handle:
            handle.write(text)
        print("wrote %s (%d problems)" % (args.out, len(summary)))
    else:
        stream = io.open(sys.stdout.fileno(), "w", encoding="utf-8", closefd=False)
        stream.write(text)
        stream.flush()
    if args.json:
        with io.open(os.path.expanduser(args.json), "w", encoding="utf-8") as handle:
            handle.write(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
