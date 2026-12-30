"""scripts/analysis/component_report.py on small synthetic runs."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "component_report", ROOT / "scripts" / "analysis" / "component_report.py"
)
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)


def _record(key, success, strategy="", wall=100.0, timed_out=False, **components):
    return {
        "problem_key": "test/" + key,
        "benchmark_success": success,
        "pipeline_success": success,
        "planning_strategy": strategy,
        "timed_out": timed_out,
        "wall_time_seconds": wall,
        "total_tokens": 1000,
        "component_metrics": components,
    }


def _write(folder: Path, records):
    folder.mkdir(parents=True)
    with open(folder / "attempts.jsonl", "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
        handle.write('{"problem_key": "test/cut')   # a line cut off by a killed job


def _runs(tmp_path):
    step1 = lambda rounds: {"calls": 1, "revision_rounds": rounds, "samples_generated": 8,
                            "verification_calls": 8, "seconds": 50.0}
    v2 = [
        _record("p1", True, "whole_proof", whole_proof=step1(0)),
        _record("p2", True, "whole_proof", whole_proof=step1(2)),
        _record("p3", True, "sketch_prove", wall=3000.0, whole_proof=step1(4),
                sketch={"calls": 1, "sketches_generated": 4, "sketches_valid": 2, "holes": 3,
                        "holes_proved": 3, "holes_proved_by_search": 1, "holes_searched": 2,
                        "informal_proofs": 1, "gap_proofs": 6, "seconds": 900.0},
                pareto={"calls": 1, "selected_verified": 1}),
        _record("p4", True, "refinement", whole_proof=step1(4),
                sketch={"calls": 1, "sketches_generated": 2, "sketches_valid": 1, "holes": 2, "holes_proved": 1},
                refinement={"calls": 1, "candidates": 2, "model_rounds": 3, "model_verified": 1}),
        _record("p5", False, "sketch_prove", whole_proof=step1(4),
                sketch={"calls": 1, "sketches_generated": 3, "sketches_valid": 0, "refusal_unknown_name": 3}),
        _record("p6", False, "", wall=5400.0, timed_out=True),
        _record("p7", True, "sketch_prove_replan", whole_proof=step1(4),
                sketch={"calls": 2, "sketches_generated": 2, "sketches_valid": 2, "holes": 2, "holes_proved": 2},
                refinement={"calls": 1, "replans": 1, "replan_verified": 1}),
        _record("p8", False, "", wall=5400.0, timed_out=True, whole_proof=step1(4),
                sketch={"calls": 1, "sketches_generated": 2, "sketches_valid": 1, "holes": 3, "holes_proved": 1}),
        _record("p9", True, "sketch_prove", whole_proof=step1(4),
                sketch={"calls": 1, "sketches_generated": 3, "sketches_valid": 0,
                        "complete_proofs_checked": 2, "complete_proofs_verified": 1}),
    ]
    base = [
        _record("p1", True, "prover_only", whole_proof=step1(0)),
        _record("p2", False, "prover_only", whole_proof=step1(4)),
        _record("p3", False, "prover_only", whole_proof=step1(4)),
        _record("p4", False, "prover_only", whole_proof=step1(4)),
        _record("p5", False, "prover_only", whole_proof=step1(4)),
        _record("p6", True, "prover_only", whole_proof=step1(1)),
        _record("p7", False, "prover_only", whole_proof=step1(4)),
    ]
    _write(tmp_path / "v2" / "qedai-kimina", v2)
    _write(tmp_path / "base" / "alone-kimina", base)
    return tmp_path / "v2" / "qedai-kimina", tmp_path / "base" / "alone-kimina"


def test_final_component_and_stuck_labels(tmp_path):
    v2_dir, _ = _runs(tmp_path)
    run = report.load_run("v2=%s" % v2_dir)
    assert run.skipped_lines == 1 and len(run.records) == 9
    labels = {key.split("/")[1]: report.final_component(r) or report.stuck_at(r) for key, r in run.records.items()}
    assert labels == {
        "p1": "1 whole proof, first round",
        "p2": "1 whole proof, after 2 fixing rounds",
        "p3": "2 sketch + gap proofs (gap search used)",
        "p4": "3 refinement: model repair",
        "p5": "no Lean-valid sketch",
        "p6": "timed out (no telemetry)",
        "p7": "3 replan: new sketch",
        "p8": "timed out: valid sketch, a gap stayed unproved",
        "p9": "2 complete proof by the planner",
    }


def test_a_solved_record_is_kept_over_a_later_failure(tmp_path):
    folder = tmp_path / "arm"
    _write(folder, [_record("p1", True, "whole_proof"), _record("p1", False, "")])
    assert report.solved(report.load_run(str(folder)).records["test/p1"])


def test_mcnemar_exact():
    assert report.mcnemar_p(8, 0) == 2 / 256
    assert abs(report.mcnemar_p(4, 1) - 0.375) < 1e-12
    assert report.mcnemar_p(0, 0) == 1.0


def test_full_report_with_baseline(tmp_path, capsys):
    v2_dir, base_dir = _runs(tmp_path)
    code = report.main([
        "--title", "kimina", "--run", "v2=%s" % v2_dir, "--baseline", "selfcorrect=%s" % base_dir,
        "--compare", "missing=%s" % (tmp_path / "nowhere"), "--problems",
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "missing, skipped" in out
    assert "NOTE: unfinished" in out
    # Stage 2 telemetry of the v2 run.
    assert "sketches Lean accepted" in out and "6 / 16 (38%)" in out
    assert "gaps proved" in out and "7 / 10 (70%)" in out
    assert "gap-free replies checked as proofs / verified" in out and "2 / 1" in out
    assert "unknown_name 3" in out
    # Hard subset: the baseline fails p2, p3, p4, p5, p7; v2 solves p2 in step 1 (noise) and three later.
    assert "hard subset (selfcorrect fails it): 5 problems; v2 solves 4 of them:" in out
    assert "1 in step 1" in out and "3 in stages 2-3" in out
    assert "selfcorrect solves but v2 does not: 1 (p6)" in out
    assert "0.375" in out


def _row(out, label):
    return next(line for line in out.splitlines() if line.strip().startswith(label))


def test_scoreboard_puts_the_runs_side_by_side(tmp_path, capsys):
    v2_dir, base_dir = _runs(tmp_path)
    assert report.main(["--title", "kimina", "--scoreboard", "--run", "v2=%s" % v2_dir,
                        "--run", "alone=%s" % base_dir, "--run", "gone=%s" % (tmp_path / "nowhere")]) == 0
    out = capsys.readouterr().out
    assert "gone: not found, skipped" in out and "[1] Overview" not in out
    assert "6 / 9 (67%)" in _row(out, "problems solved") and "2 / 7 (29%)" in _row(out, "problems solved")
    # p6 (no data) and p8 (data kept) timed out
    assert _row(out, "problems timed out").split()[-2:] == ["2", "0"]
    assert _row(out, "problems without component data").split()[-2:] == ["1", "0"]
    # who solved what: p1 | p2 | p3 and p9 | p4 and p7
    assert _row(out, "step 1: prover, first round").split()[-2:] == ["1", "1"]
    assert _row(out, "step 1: prover, Lean-feedback").split()[-2:] == ["1", "1"]
    assert _row(out, "stage 2: sketch").split()[-2:] == ["2", "0"]
    assert _row(out, "stage 3: refinement").split()[-2:] == ["2", "0"]
    assert "6 / 16 (38%)" in _row(out, "sketches Lean accepted") and "not used" in _row(out, "sketches Lean accepted")
    assert "7 / 10 (70%)" in _row(out, "gaps proved")
    assert "1 / 2 (50%)" in _row(out, "gap search") and "1 / 2 (50%)" in _row(out, "gap-free replies")
    assert "1 / 3 (33%)" in _row(out, "model or prover repair") and "1 / 1 (100%)" in _row(out, "replanning")
    assert _row(out, "error repair (SERA)").count("not used") == 2
    assert _row(out, "sketch stage").split()[-2:] == ["6", "0"]


def test_no_run_found(tmp_path, capsys):
    assert report.main(["--run", "x=%s" % (tmp_path / "none")]) == 1
    assert "no run found" in capsys.readouterr().out
