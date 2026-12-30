"""QED_LEAF as the final gate: the run it prepares, and how its verdicts are read."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import backend.src.verifier.qed_leaf_gate as gate_module
from backend.src.verifier.qed_leaf_gate import (
    GATE_CHECKERS,
    MODULE,
    GateVerdict,
    QEDLeafGate,
    QEDLeafSettings,
    gate_policy,
    protected_source,
    read_checks,
)

STATEMENT = "import Mathlib\n\nnamespace Demo\n\ntheorem two_le (n : ℕ) (hn : 2 ≤ n) : 1 ≤ n := by\n"
PROOF = STATEMENT + "  omega\n\nend Demo\n"
TARGET = "Demo.two_le"


def options(command):
    """``--name value`` pairs of an analyzer command line (flags without a value are skipped)."""
    out = {}
    for index, token in enumerate(command):
        if token.startswith("--") and index + 1 < len(command) and not command[index + 1].startswith("--"):
            out[token] = command[index + 1]
    return out


def pinned_policy(directory: Path) -> Path:
    policy = {
        "schema": 2, "targets": [], "permitted_axioms": ["propext", "Quot.sound", "Classical.choice"],
        "required_checkers": ["lean-build", "target-exists", "axiom-policy", "sorry-free"],
        "track": "completed-proof", "toolchain": "leanprover/lean4:v4.30.0-rc2",
        "limits": {"wall_seconds": 900, "memory_mb": 8192, "max_files": 4, "jobs": 1},
        "dependencies": [{"name": "mathlib", "root": "project/.lake/packages/mathlib/.lake/build/lib/lean", "digest": "ab" * 32}],
    }
    path = directory / "QEDAI.policy.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    return path


class FakeAnalyzer:
    """Stands in for ``python -m qed_leaf analyze``: records the run and writes a report."""

    def __init__(self, status="passed", checks=None, reason=None, stdout_noise=True, raise_timeout=False):
        self.status, self.checks, self.reason = status, checks, reason
        self.stdout_noise, self.raise_timeout = stdout_noise, raise_timeout
        self.calls = []

    def __call__(self, command, cwd, env, timeout):
        self.calls.append({"command": command, "cwd": cwd, "env": env, "timeout": timeout})
        if self.raise_timeout:
            import subprocess
            raise subprocess.TimeoutExpired(command, timeout)
        args = options(command)
        output = Path(args["--output"])
        (output / "reports").mkdir(parents=True, exist_ok=True)
        policy = json.loads(Path(args["--policy"]).read_text(encoding="utf-8"))
        target = policy["targets"][0]
        checks = self.checks if self.checks is not None else {name: "passed" for name in GATE_CHECKERS}
        report = {
            "status": self.status,
            "checks": [{"target": target, "check": name, "status": status,
                        "evidence": {"detail": "type differs from the protected specification"} if status == "failed" else "ok"}
                       for name, status in checks.items()],
            "worker": {"accepted": True},
        }
        if self.reason:
            report["reason"] = self.reason
        report_path = output / "reports" / "deadbeef.json"
        report_path.write_text(json.dumps(report), encoding="utf-8")
        summary = {"status": self.status, "report": "deadbeef", "path": str(report_path)}
        if self.reason:
            summary["reason"] = self.reason
        noise = "some log line\n" if self.stdout_noise else ""
        return (0 if self.status == "passed" else 2), noise + json.dumps(summary) + "\n", ""


class TestPreparation(unittest.TestCase):
    def test_protected_source_leaves_the_proof_open(self):
        self.assertEqual(protected_source("theorem t : True := by"), "theorem t : True := by\n  sorry\n")
        self.assertEqual(protected_source("theorem t : True :="), "theorem t : True := sorry\n")
        self.assertEqual(protected_source("theorem t : True := by\n  sorry\n"), "theorem t : True := by\n  sorry\n")

    def test_run_policy_has_one_target_and_absolute_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            base = json.loads(pinned_policy(base_dir).read_text(encoding="utf-8"))
            policy = gate_policy(base, base_dir, TARGET)
        self.assertEqual(policy["targets"], [TARGET])
        self.assertEqual(policy["required_checkers"], list(GATE_CHECKERS))
        self.assertEqual(policy["toolchain"], "leanprover/lean4:v4.30.0-rc2")
        self.assertTrue(Path(policy["dependencies"][0]["root"]).is_absolute())
        self.assertTrue(policy["dependencies"][0]["root"].replace("\\", "/").endswith("project/.lake/packages/mathlib/.lake/build/lib/lean"))
        self.assertEqual(policy["dependencies"][0]["digest"], "ab" * 32)
        self.assertEqual(policy["protected"], {"required": True})

    def test_checks_are_read_for_the_target_only(self):
        report = {"checks": [
            {"target": TARGET, "check": "statement-match", "status": "failed", "evidence": {"detail": "type differs"}},
            {"target": TARGET, "check": "sorry-free", "status": "passed", "evidence": {}},
            {"target": "Other.thm", "check": "sorry-free", "status": "failed", "evidence": {}},
        ]}
        checks, reasons = read_checks(report, TARGET)
        self.assertEqual(checks, {"statement-match": "failed", "sorry-free": "passed"})
        self.assertEqual(reasons, ["statement-match: failed (type differs)"])

    def test_settings_from_the_environment(self):
        env = {"QEDAI_QED_LEAF_POLICY": "/x/QEDAI.policy.json", "QEDAI_QED_LEAF_DIR": "/x/QED_LEAF",
               "QEDAI_QED_LEAF_TIMEOUT": "120", "QEDAI_QED_LEAF_PYTHON": ""}
        settings = QEDLeafSettings.from_env(env)
        self.assertEqual((str(settings.policy_path).replace("\\", "/"), str(settings.repo_dir).replace("\\", "/")), ("/x/QEDAI.policy.json", "/x/QED_LEAF"))
        self.assertEqual(settings.timeout, 120.0)
        self.assertTrue(settings.python)
        self.assertIsNone(QEDLeafSettings.from_env({}).policy_path)

    def test_the_submodule_is_the_default_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            submodule = Path(tmp) / "external" / "QED_LEAF"
            with patch.object(gate_module, "SUBMODULE_DIR", submodule):
                # not initialised (an empty directory, as git leaves it): no checkout, the package must be installed
                submodule.mkdir(parents=True)
                self.assertIsNone(QEDLeafSettings.from_env({}).repo_dir)
                # initialised: the pinned checkout is used
                (submodule / "qed_leaf").mkdir()
                (submodule / "qed_leaf" / "__init__.py").write_text("", encoding="utf-8")
                self.assertEqual(QEDLeafSettings.from_env({}).repo_dir, submodule)
                # an explicit setting wins
                self.assertEqual(str(QEDLeafSettings.from_env({"QEDAI_QED_LEAF_DIR": "/y/QED_LEAF"}).repo_dir).replace("\\", "/"), "/y/QED_LEAF")
        self.assertEqual(gate_module.SUBMODULE_DIR, gate_module.REPO_ROOT / "external" / "QED_LEAF")
        self.assertTrue((gate_module.REPO_ROOT / "backend" / "src" / "verifier" / "qed_leaf_gate.py").is_file())


class TestGate(unittest.TestCase):
    def gate(self, tmp, analyzer, **overrides):
        policy = pinned_policy(Path(tmp))
        settings = QEDLeafSettings(policy_path=policy, repo_dir=Path(tmp) / "QED_LEAF", python="python3",
                                   output_dir=Path(tmp) / "out", timeout=60.0, **overrides)
        return QEDLeafGate(settings, runner=analyzer)

    def test_a_passing_proof(self):
        analyzer = FakeAnalyzer()
        with tempfile.TemporaryDirectory() as tmp:
            verdict = self.gate(tmp, analyzer).check(PROOF, STATEMENT, TARGET, Path(tmp))
            call = analyzer.calls[0]
            command = call["command"]
            self.assertEqual(command[:4], ["python3", "-m", "qed_leaf", "analyze"])
            args = options(command)
            # the candidate and the protected statement were written as one module each, then removed
            self.assertTrue(args["--source"].endswith("candidate"))
            self.assertTrue(args["--protected"].endswith("protected"))
            self.assertIn("--local-trust", command)
            self.assertEqual(args["--timeout"], "60")
            self.assertTrue(str(Path(tmp) / "QED_LEAF") in call["env"]["PYTHONPATH"])
            self.assertFalse(Path(args["--source"]).exists())
            self.assertTrue((Path(tmp) / "out" / "reports" / "deadbeef.json").is_file())
        self.assertEqual(verdict.status, "passed")
        self.assertTrue(verdict.passed)
        self.assertEqual(verdict.checks["statement-match"], "passed")
        self.assertEqual(verdict.reason, "")
        record = verdict.to_dict()
        self.assertTrue(record["attempted"])
        self.assertEqual(record["status"], "passed")

    def test_the_modules_hold_the_proof_and_the_open_statement(self):
        seen = {}

        def analyzer(command, cwd, env, timeout):
            args = options(command)
            seen["candidate"] = (Path(args["--source"]) / f"{MODULE}.lean").read_text(encoding="utf-8")
            seen["protected"] = (Path(args["--protected"]) / f"{MODULE}.lean").read_text(encoding="utf-8")
            seen["policy"] = json.loads(Path(args["--policy"]).read_text(encoding="utf-8"))
            return 2, json.dumps({"status": "inconclusive", "reason": "stop here"}) + "\n", ""

        with tempfile.TemporaryDirectory() as tmp:
            verdict = self.gate(tmp, analyzer).check(PROOF, STATEMENT, TARGET, Path(tmp))
        self.assertEqual(seen["candidate"], PROOF)
        self.assertEqual(seen["protected"], STATEMENT + "  sorry\n")
        self.assertEqual(seen["policy"]["targets"], [TARGET])
        self.assertEqual((verdict.status, verdict.reason), ("inconclusive", "stop here"))

    def test_a_changed_statement_fails_with_the_reason(self):
        checks = {name: "passed" for name in GATE_CHECKERS}
        checks["statement-match"] = "failed"
        analyzer = FakeAnalyzer(status="failed", checks=checks)
        with tempfile.TemporaryDirectory() as tmp:
            verdict = self.gate(tmp, analyzer).check(PROOF, STATEMENT, TARGET, Path(tmp))
        self.assertEqual(verdict.status, "failed")
        self.assertIn("statement-match: failed (type differs from the protected specification)", verdict.reason)

    def test_without_a_policy_the_gate_is_skipped(self):
        gate = QEDLeafGate(QEDLeafSettings(policy_path=None), runner=FakeAnalyzer())
        verdict = gate.check(PROOF, STATEMENT, TARGET)
        self.assertEqual(verdict.status, "skipped")
        self.assertFalse(verdict.to_dict()["attempted"])
        with tempfile.TemporaryDirectory() as tmp:
            gate = QEDLeafGate(QEDLeafSettings(policy_path=Path(tmp) / "missing.json"), runner=FakeAnalyzer())
            self.assertEqual(gate.check(PROOF, STATEMENT, TARGET).status, "skipped")

    def test_timeouts_and_garbage_are_inconclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            verdict = self.gate(tmp, FakeAnalyzer(raise_timeout=True)).check(PROOF, STATEMENT, TARGET, Path(tmp))
            self.assertEqual((verdict.status, verdict.reason), ("inconclusive", "QED_LEAF did not finish in time"))

            def garbage(command, cwd, env, timeout):
                return 1, "Traceback ...\nModuleNotFoundError: No module named 'qed_leaf'\n", ""
            verdict = self.gate(tmp, garbage).check(PROOF, STATEMENT, TARGET, Path(tmp))
            self.assertEqual(verdict.status, "inconclusive")
            self.assertIn("No module named 'qed_leaf'", verdict.reason)
            self.assertFalse(verdict.passed)

    def test_runner_flag_defaults_to_the_environment(self):
        from unittest import mock

        from benchmarks.minif2f.runner import build_parser

        with mock.patch.dict(os.environ, {"QEDAI_QED_LEAF": "record"}):
            parser = build_parser()
            self.assertEqual(parser.parse_args([]).qed_leaf, "record")
            self.assertEqual(parser.parse_args(["--qed-leaf", "require"]).qed_leaf, "require")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QEDAI_QED_LEAF", None)
            self.assertEqual(build_parser().parse_args([]).qed_leaf, "off")


if __name__ == "__main__":
    unittest.main()
