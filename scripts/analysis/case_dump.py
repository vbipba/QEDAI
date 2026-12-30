#!/usr/bin/env python3
"""Case material for the problems where a QEDAI run and its baseline disagree.

The component report says how many problems each stage won or lost; this
script shows them, one by one, so the proofs can be read:

  A. problems only the QEDAI run solved, by a stage after step 1 (the
     pipeline's real contribution): the stage, the time, the sketch and
     refinement telemetry and the verified proof;
  B. problems only the QEDAI run solved, in step 1 (run-to-run noise): a list;
  C. problems only the baseline solved: where QEDAI stopped, its Lean errors,
     and the baseline's proof (which shows what the problem needed).

The baseline is the prover alone with the same Lean-feedback rounds (QEDAI's
step 1 and nothing else).  Proofs are read from the runs' ``proofs/`` folders
(record key ``proof_file``).

``--ids hard|won|stage-won|lost`` prints only the dataset ids, comma-separated,
ready for the job scripts' IDS= setting; ``hard`` needs only the baseline.

Standard library only (Python 3.6+):

    python3 case_dump.py --run v2=.../compare-test-v2-qwen/qedai-kimina \\
        --baseline selfcorrect=.../compare-test-selfcorrect-r4/alone-kimina > cases-kimina.txt
    IDS=$(python3 case_dump.py --baseline .../alone-kimina --ids hard)
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import component_report as cr  # noqa: E402

SKETCH_KEYS = (
    ("sketches", "sketches_generated"), ("Lean-valid", "sketches_valid"), ("gaps", "holes"),
    ("proved", "holes_proved"), ("by search", "holes_proved_by_search"), ("refuted", "holes_refuted"),
    ("gap-free checked", "complete_proofs_checked"), ("name hints", "name_hints_given"),
)
REFINE_KEYS = (
    ("candidates", "candidates"), ("rule repairs", "rule_repairs"), ("rule verified", "rule_verified"),
    ("model rounds", "model_rounds"), ("model verified", "model_verified"), ("replans", "replans"),
)


def bare_id(key, record):
    return str(record.get("dataset_id") or key).split("/")[-1]


def step1_line(record):
    rounds = int(cr.metric(record, "whole_proof", "revision_rounds"))
    samples = int(cr.metric(record, "whole_proof", "samples_generated"))
    cut = int(cr.metric(record, "whole_proof", "truncated_replies"))
    text = "step 1: %d fixing round%s, %d samples" % (rounds, "" if rounds == 1 else "s", samples)
    return text + (", %d cut-off replies" % cut if cut else "")


def telemetry_line(record, component, keys):
    if not cr.metric(record, component, "calls") and not any(cr.metric(record, component, k) for _, k in keys):
        return None
    parts = ["%s %d" % (label, int(cr.metric(record, component, key))) for label, key in keys
             if cr.metric(record, component, key)]
    return "%s: %s" % (component, ", ".join(parts) if parts else "entered, nothing counted")


def proof_text(run, record, limit):
    path = record.get("proof_file")
    if not path:
        return ["  (no proof file in the record)"]
    full = os.path.join(os.path.dirname(run.path), path)
    if not os.path.isfile(full):
        return ["  (proof file missing: %s)" % full]
    with open(full, encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    shown = ["  | " + line for line in lines[:limit]]
    if len(lines) > limit:
        shown.append("  | ... (%d more lines)" % (len(lines) - limit))
    return shown


def lean_tail(record, limit):
    text = str(record.get("lean_output_tail") or "").strip()
    if not text:
        return ["  Lean output: none recorded%s" % (" (timed out)" if record.get("timed_out") else "")]
    lines = [line for line in text.splitlines() if line.strip()]
    kept = lines[-limit:]
    out = ["  Lean output, last %d line%s%s:" % (len(kept), "" if len(kept) == 1 else "s",
                                                 " of %d" % len(lines) if len(lines) > limit else "")]
    return out + ["  > " + line[:200] for line in kept]


def header(key, record, label):
    return "---- %s | %s | %.0f s | %s" % (bare_id(key, record), label, cr._num(record.get("wall_time_seconds")),
                                           step1_line(record))


def classify(run, baseline):
    common = sorted(set(run.records) & set(baseline.records))
    stage_won, step1_won, lost = [], [], []
    for key in common:
        mine, theirs = run.records[key], baseline.records[key]
        if cr.solved(mine) and not cr.solved(theirs):
            (step1_won if (cr.final_component(mine) or "").startswith("1 ") else stage_won).append(key)
        elif cr.solved(theirs) and not cr.solved(mine):
            lost.append(key)
    hard = [key for key in sorted(baseline.records) if not cr.solved(baseline.records[key])]
    return {"common": common, "stage-won": stage_won, "won": step1_won, "lost": lost, "hard": hard}


def dump(run, baseline, lean_lines, proof_lines):
    groups = classify(run, baseline)
    out = ["==== case dump: %s against %s ====" % (run.label, baseline.label),
           "  %s: %d problems; %s: %d problems; %d in common" % (
               run.label, len(run.records), baseline.label, len(baseline.records), len(groups["common"]))]

    out += ["", "A. Only %s solved, by a stage after step 1: %d problem%s" % (
        run.label, len(groups["stage-won"]), "" if len(groups["stage-won"]) == 1 else "s")]
    for key in groups["stage-won"]:
        record = run.records[key]
        out.append(header(key, record, cr.final_component(record)))
        for line in (telemetry_line(record, "sketch", SKETCH_KEYS), telemetry_line(record, "refinement", REFINE_KEYS)):
            if line:
                out.append("  " + line)
        base = baseline.records[key]
        out.append("  %s: %s, %s" % (baseline.label, cr.stuck_at(base) or "solved", step1_line(base)))
        out.append("  verified proof:")
        out += proof_text(run, record, proof_lines)

    out += ["", "B. Only %s solved, in step 1 (same code as the baseline: run-to-run noise): %d" % (
        run.label, len(groups["won"]))]
    for key in groups["won"]:
        record = run.records[key]
        out.append("  %-50s %-40s %5.0f s" % (bare_id(key, record), cr.final_component(record),
                                               cr._num(record.get("wall_time_seconds"))))

    out += ["", "C. Only %s solved: %d problem%s" % (baseline.label, len(groups["lost"]),
                                                      "" if len(groups["lost"]) == 1 else "s")]
    for key in groups["lost"]:
        record, base = run.records[key], baseline.records[key]
        out.append(header(key, record, "%s: %s" % (run.label, cr.stuck_at(record))))
        if record.get("failure_category"):
            out.append("  failure category: %s" % record["failure_category"])
        for line in (telemetry_line(record, "sketch", SKETCH_KEYS), telemetry_line(record, "refinement", REFINE_KEYS)):
            if line:
                out.append("  " + line)
        error = str(record.get("error_message") or "").strip()
        if error:
            out.append("  error: " + error[:300].replace("\n", " "))
        out += lean_tail(record, lean_lines)
        out.append("  %s: %s, %.0f s; its proof:" % (baseline.label, cr.final_component(base),
                                                     cr._num(base.get("wall_time_seconds"))))
        out += proof_text(baseline, base, proof_lines)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", metavar="LABEL=PATH", help="the QEDAI run (arm folder or attempts.jsonl)")
    parser.add_argument("--baseline", required=True, metavar="LABEL=PATH",
                        help="prover alone with the same Lean-feedback rounds")
    parser.add_argument("--ids", choices=("hard", "won", "stage-won", "lost"),
                        help="print only these dataset ids, comma-separated (hard: the baseline fails them)")
    parser.add_argument("--lean-lines", type=int, default=12, help="lines of Lean output per lost problem")
    parser.add_argument("--proof-lines", type=int, default=60, help="lines of each proof shown")
    args = parser.parse_args(argv)

    baseline = cr.load_run(args.baseline)
    if baseline.missing:
        print("baseline not found: %s" % baseline.path)
        return 1
    if args.ids == "hard":
        print(",".join(bare_id(k, baseline.records[k]) for k in sorted(baseline.records)
                       if not cr.solved(baseline.records[k])))
        return 0
    if not args.run:
        parser.error("--run LABEL=PATH is needed (only --ids hard works without it)")
    run = cr.load_run(args.run)
    if run.missing:
        print("run not found: %s" % run.path)
        return 1
    if args.ids:
        keys = classify(run, baseline)[args.ids]
        print(",".join(bare_id(k, run.records[k]) for k in keys))
        return 0
    print("\n".join(dump(run, baseline, args.lean_lines, args.proof_lines)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
