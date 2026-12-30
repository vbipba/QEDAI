"""component_summary.py attributes solved problems to stages and sums component activity."""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("component_summary_under_test", ROOT / "scripts" / "component_summary.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def record(key, success, strategy, rounds=0, used=(), **metrics):
    return {
        "problem_key": key, "attempt": 1, "benchmark_success": success, "planning_strategy": strategy,
        "components_used": list(used), "total_tokens": 1000,
        "component_metrics": {"whole_proof": {"revision_rounds": rounds}, **metrics},
    }


class TestComponentSummary(unittest.TestCase):
    def test_stage_attribution_and_activity(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "benchmark_results" / "minif2f" / "compare-test"
            for arm, records in {
                "qedai-goedel": [
                    record("test/a", True, "whole_proof", 0, ("WholeProofStep",)),
                    record("test/b", True, "whole_proof", 2, ("WholeProofStep",)),
                    record("test/c", True, "sketch_prove", 0, ("WholeProofStep", "SketchProver"),
                           sketch={"sketch_checks": 3, "sketches_valid": 1, "holes": 4, "holes_proved": 4}),
                    record("test/d", False, "", 0, ("WholeProofStep", "ProofPlanningStep"),
                           dpps={"subgoals": 6, "verified_subgoals": 2}, convergence={"calls": 0}),
                    record("test/e", False, "whole_proof", 0, ("WholeProofStep",)),
                ],
                "alone-goedel": [record("test/a", True, "whole_proof")],
                "qedai-glm-crashed": [record("test/a", True, "whole_proof")],
            }.items():
                (stage_dir / arm).mkdir(parents=True)
                (stage_dir / arm / "attempts.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            # The axiom re-check turns test/e into a pass.
            (stage_dir / "qedai-goedel" / "axiom_recheck.json").write_text(
                json.dumps({"results": [{"problem_key": "test/e", "ok": True}]}), encoding="utf-8"
            )
            out = io.StringIO()
            with redirect_stdout(out):
                status = summary.main([str(stage_dir)])
        text = out.getvalue()
        self.assertEqual(status, 0)
        line = next(l for l in text.splitlines() if l.startswith("minif2f/compare-test/qedai-goedel") and "1,000" in l)
        self.assertEqual(line.split()[1:8], ["5", "4", "2", "1", "1", "0", "0"])  # done solved 1st revision sketch completion classic
        self.assertNotIn("alone-goedel", text)       # baselines only with --all-arms
        self.assertNotIn("glm-crashed", text)        # crash records are never shown
        activity = [l for l in text.splitlines() if l.startswith("minif2f/compare-test/qedai-goedel")][1]
        self.assertIn("1/3", activity)   # sketches accepted / checked
        self.assertIn("4/4", activity)   # gaps proved
        self.assertIn("2/6", activity)   # DPPS subgoals

    def test_stage_classification(self):
        self.assertEqual(summary.stage(record("k", True, "partial_completion")), "completion")
        self.assertEqual(summary.stage(record("k", True, "neuro_symbolic", used=("ProofPlanningStep",))), "classic")


if __name__ == "__main__":
    unittest.main()
