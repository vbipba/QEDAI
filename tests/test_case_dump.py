"""scripts/analysis/case_dump.py: the problems a QEDAI run and its baseline disagree on."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("case_dump", ROOT / "scripts" / "analysis" / "case_dump.py")
dump = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dump)


def _record(key, success, strategy, rounds, proof=None, **extra):
    record = {
        "problem_key": "test/" + key, "dataset_id": key, "benchmark_success": success,
        "pipeline_success": success, "planning_strategy": strategy, "wall_time_seconds": 100.0,
        "component_metrics": {"whole_proof": {"calls": 1, "revision_rounds": rounds, "samples_generated": 8}},
    }
    if proof is not None:
        record["proof_file"] = "proofs/test/%s/attempt_1.lean" % key
    record.update(extra)
    return record, proof


def _write(folder: Path, items):
    folder.mkdir(parents=True)
    with open(folder / "attempts.jsonl", "w", encoding="utf-8") as handle:
        for record, proof in items:
            handle.write(json.dumps(record) + "\n")
            if proof is not None:
                path = folder / record["proof_file"]
                path.parent.mkdir(parents=True)
                path.write_text(proof, encoding="utf-8")


def _runs(tmp_path):
    sketch = {"calls": 1, "sketches_generated": 5, "sketches_valid": 2, "holes": 3, "holes_proved": 3,
              "holes_proved_by_search": 1}
    qedai = [
        _record("both", True, "whole_proof", 0, "theorem both : True := trivial"),
        _record("noise", True, "whole_proof", 2, "theorem noise : True := trivial"),
        _record("stage", True, "sketch_prove", 4, "theorem stage : 1 = 1 := by\n  rfl\n" + "-- line\n" * 70,
                component_metrics={"whole_proof": {"calls": 1, "revision_rounds": 4, "samples_generated": 8,
                                                   "truncated_replies": 2}, "sketch": sketch}),
        _record("lost", False, "sketch_prove", 4, None, timed_out=True, failure_category="timeout",
                lean_output_tail="line1\nerror: unsolved goals\n  x : Nat\n  |- x = x\n", wall_time_seconds=5400.0,
                component_metrics={"whole_proof": {"calls": 1, "revision_rounds": 4, "samples_generated": 8},
                                   "sketch": {"calls": 1, "sketches_generated": 3, "sketches_valid": 1, "holes": 2,
                                              "holes_proved": 1}}),
        _record("neither", False, "sketch_prove", 4, None),
    ]
    base = [
        _record("both", True, "prover_only", 1, "theorem both : True := trivial"),
        _record("noise", False, "prover_only", 4, None),
        _record("stage", False, "prover_only", 4, None),
        _record("lost", True, "prover_only", 3, "theorem lost : 2 = 2 := by\n  norm_num"),
        _record("neither", False, "prover_only", 4, None),
    ]
    _write(tmp_path / "qedai-kimina", qedai)
    _write(tmp_path / "alone-kimina", base)
    return tmp_path / "qedai-kimina", tmp_path / "alone-kimina"


def test_ids_for_the_job_scripts(tmp_path, capsys):
    run, base = _runs(tmp_path)
    assert dump.main(["--baseline", "sc=%s" % base, "--ids", "hard"]) == 0
    assert capsys.readouterr().out.strip() == "neither,noise,stage"   # sc solves both and lost
    for mode, expected in (("stage-won", "stage"), ("won", "noise"), ("lost", "lost")):
        assert dump.main(["--run", "v2=%s" % run, "--baseline", "sc=%s" % base, "--ids", mode]) == 0
        assert capsys.readouterr().out.strip() == expected


def test_dump_shows_stage_wins_noise_and_losses(tmp_path, capsys):
    run, base = _runs(tmp_path)
    assert dump.main(["--run", "v2=%s" % run, "--baseline", "sc=%s" % base, "--lean-lines", "2",
                      "--proof-lines", "5"]) == 0
    out = capsys.readouterr().out
    assert "A. Only v2 solved, by a stage after step 1: 1 problem" in out
    assert "---- stage | 2 sketch + gap proofs (gap search used) | 100 s | step 1: 4 fixing rounds, 8 samples, 2 cut-off replies" in out
    assert "sketch: sketches 5, Lean-valid 2, gaps 3, proved 3, by search 1" in out
    assert "sc: step 1 failed, later stages did not run, step 1: 4 fixing rounds, 8 samples" in out
    assert "  | theorem stage : 1 = 1 := by" in out and "... (67 more lines)" in out
    assert "B. Only v2 solved, in step 1 (same code as the baseline: run-to-run noise): 1" in out
    assert "noise" in out.split("B. Only")[1].split("C. Only")[0]
    assert "C. Only sc solved: 1 problem" in out
    assert "---- lost | v2: timed out: valid sketch, a gap stayed unproved | 5400 s" in out
    assert "failure category: timeout" in out
    assert "Lean output, last 2 lines of 4:" in out and "  >   |- x = x" in out
    assert "sc: 1 whole proof, after 3 fixing rounds, 100 s; its proof:" in out
    assert "  | theorem lost : 2 = 2 := by" in out
    assert "both" not in out.split("A. Only")[1]   # agreed problems are not listed


def test_missing_runs_are_reported(tmp_path, capsys):
    assert dump.main(["--baseline", "sc=%s" % (tmp_path / "none"), "--ids", "hard"]) == 1
    assert "baseline not found" in capsys.readouterr().out
    _, base = _runs(tmp_path)
    assert dump.main(["--run", "v2=%s" % (tmp_path / "gone"), "--baseline", "sc=%s" % base]) == 1
    assert "run not found" in capsys.readouterr().out
