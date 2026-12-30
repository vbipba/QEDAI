"""recheck_axioms.py --ids re-checks only the named problems and merges their verdicts."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("recheck_axioms_under_test", ROOT / "scripts" / "recheck_axioms.py")
recheck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recheck)


def record(key, success, failure=""):
    return {
        "problem_key": key, "problem_id": key.split("/", 1)[1], "dataset_id": key.split("/", 1)[1],
        "attempt": 1, "theorem_name": key.split("/", 1)[1], "final_verification_success": True,
        "benchmark_success": success, "failure_category": failure,
    }


class TestPartialRecheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "alone-kimina"
        (self.run / "proofs").mkdir(parents=True)
        records = [
            record("test/amc12_2000_p20", False, "axioms_not_permitted"),
            record("test/amc12a_2002_p13", False, "axioms_not_permitted"),
            record("test/mathd_algebra_10", True),
        ]
        (self.run / "attempts.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        (self.run / "manifest.json").write_text("{}", encoding="utf-8")
        for r in records:
            folder = self.run / "proofs" / r["problem_id"]
            folder.mkdir()
            (folder / "attempt_1.lean").write_text("theorem x : True := trivial\n", encoding="utf-8")
        self.checked = []

    def tearDown(self):
        self.tmp.cleanup()

    def fake_check(self, source, theorem, permitted, cwd, timeout):
        self.checked.append(theorem)
        return SimpleNamespace(axioms=("propext",), ok=True, output="")

    def test_only_named_problems_are_compiled_and_earlier_verdicts_survive(self):
        earlier = {"results": [{"problem_key": "test/mathd_algebra_10", "attempt": 1, "ok": True, "verdict": "pass"}]}
        (self.run / "axiom_recheck.json").write_text(json.dumps(earlier), encoding="utf-8")
        with patch.object(recheck, "check_axioms", self.fake_check):
            status = recheck.main([str(self.run), "--ids", "test/amc12_2000_p20,amc12a_2002_p13", "--workers", "1"])
        self.assertEqual(status, 0)
        self.assertEqual(sorted(self.checked), ["amc12_2000_p20", "amc12a_2002_p13"])
        results = {item["problem_key"]: item for item in json.loads((self.run / "axiom_recheck.json").read_text())["results"]}
        self.assertEqual(sorted(results), ["test/amc12_2000_p20", "test/amc12a_2002_p13", "test/mathd_algebra_10"])
        self.assertTrue(results["test/amc12_2000_p20"]["ok"])
        self.assertEqual(results["test/mathd_algebra_10"]["verdict"], "pass")

    def test_unknown_ids_change_nothing(self):
        with patch.object(recheck, "check_axioms", self.fake_check):
            status = recheck.main([str(self.run), "--ids", "test/nonexistent"])
        self.assertEqual(status, 1)
        self.assertEqual(self.checked, [])
        self.assertFalse((self.run / "axiom_recheck.json").exists())


if __name__ == "__main__":
    unittest.main()
