"""
QED_LEAF as QEDAI's final gate (V2 stage 8, docs/QED_LEAF_GATE.md).

QED_LEAF (github.com/vaibhav-baj/QED_LEAF) is a fail-closed release gate for
Lean 4 proofs.  Lean's own verdict says that a file compiles; the gate adds
what a clean compile does not say:

* ``statement-match``: the proved theorem has the statement of a *protected*
  copy the pipeline never edits (structural equality of the elaborated type);
* ``definition-hole``: every local definition the statement depends on is
  identical in the protected copy;
* ``axiom-policy`` and ``sorry-free``: the axiom closure holds nothing beyond
  the permitted axioms (which also catches ``native_decide``);
* ``protected-audit``: the statement itself rests on nothing unproved.

QEDAI hands it the candidate proof, the trusted statement with ``sorry`` as the
protected specification, and a policy pinned once per Lake project
(``scripts/hpc/prepare_qed_leaf.sh``: the project's Lean toolchain and the
digests of its build trees).  The answer is ``passed``, ``failed`` or
``inconclusive``; anything the gate cannot establish is inconclusive, never a
pass.  Benchmarks record the verdict next to Lean's and, with
``--qed-leaf require``, count a solve only when it is ``passed``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

GATE_CHECKERS = (
    "lean-build", "target-exists", "axiom-policy", "sorry-free",
    "statement-match", "definition-hole", "protected-audit",
)
STANDARD_AXIOMS = ("propext", "Quot.sound", "Classical.choice")
MODULE = "QedaiCandidate"      # one module for the candidate, one for the protected statement

Runner = Callable[[List[str], str, Dict[str, str], float], Tuple[int, str, str]]

REPO_ROOT = Path(__file__).resolve().parents[3]
SUBMODULE_DIR = REPO_ROOT / "external" / "QED_LEAF"   # git submodule: the QED_LEAF commit this tree is pinned to


def default_repo_dir() -> Optional[Path]:
    """The checkout used when ``QEDAI_QED_LEAF_DIR`` is unset: the submodule, once it is
    initialised (``git submodule update --init external/QED_LEAF``).  ``None`` means the
    ``qed_leaf`` package must be installed in the interpreter that runs the analyzer."""

    if (SUBMODULE_DIR / "qed_leaf" / "__init__.py").is_file():
        return SUBMODULE_DIR
    return None


@dataclass
class GateVerdict:
    status: str                       # passed | failed | inconclusive | skipped
    reason: str = ""
    checks: Dict[str, str] = field(default_factory=dict)   # checker -> status for the target
    report_path: str = ""
    seconds: float = 0.0

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempted": self.status != "skipped",
            "status": self.status,
            "reason": self.reason[:600],
            "checks": dict(self.checks),
            "report": self.report_path,
            "seconds": round(self.seconds, 3),
        }


@dataclass
class QEDLeafSettings:
    """Where QED_LEAF is and which policy to use; all from the environment by default."""

    policy_path: Optional[Path] = None   # QEDAI_QED_LEAF_POLICY: pinned policy of the Lake project
    repo_dir: Optional[Path] = None      # QEDAI_QED_LEAF_DIR: checkout; default the submodule external/QED_LEAF
    python: str = sys.executable         # QEDAI_QED_LEAF_PYTHON
    output_dir: Optional[Path] = None    # QEDAI_QED_LEAF_OUTPUT: reports and the digest/olean cache
    timeout: float = 900.0               # QEDAI_QED_LEAF_TIMEOUT: wall seconds per Lean invocation

    @classmethod
    def from_env(cls, environ: Optional[Dict[str, str]] = None) -> "QEDLeafSettings":
        env = os.environ if environ is None else environ

        def path(name: str) -> Optional[Path]:
            value = (env.get(name) or "").strip()
            return Path(value).expanduser() if value else None

        return cls(
            policy_path=path("QEDAI_QED_LEAF_POLICY"),
            repo_dir=path("QEDAI_QED_LEAF_DIR") or default_repo_dir(),
            python=(env.get("QEDAI_QED_LEAF_PYTHON") or "").strip() or sys.executable,
            output_dir=path("QEDAI_QED_LEAF_OUTPUT"),
            timeout=float((env.get("QEDAI_QED_LEAF_TIMEOUT") or "900").strip() or 900),
        )


def _run(command: List[str], cwd: str, env: Dict[str, str], timeout: float) -> Tuple[int, str, str]:
    completed = subprocess.run(
        command, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


def protected_source(statement_source: str) -> str:
    """The trusted statement as a module of its own: the proof is ``sorry``."""

    text = statement_source.rstrip()
    if text.endswith(":= by"):
        return text + "\n  sorry\n"
    if text.endswith(":="):
        return text + " sorry\n"
    return text + "\n"


def gate_policy(base: Dict[str, Any], base_dir: Path, theorem_name: str) -> Dict[str, Any]:
    """The run's policy: the pinned project policy with this one target.

    Dependency roots become absolute, because the policy is written into the
    run's own directory and QED_LEAF resolves relative roots against the
    policy file's directory.
    """

    dependencies = []
    for item in base.get("dependencies", []) or []:
        root = Path(str(item.get("root", "")))
        if not root.is_absolute():
            root = (base_dir / root).resolve()
        dependencies.append({**item, "root": str(root)})
    policy = {
        **{key: value for key, value in base.items() if key not in ("targets", "protected")},
        "schema": 2,
        "targets": [theorem_name],
        "permitted_axioms": list(base.get("permitted_axioms") or STANDARD_AXIOMS),
        "required_checkers": list(GATE_CHECKERS),
        "track": "completed-proof",
        "dependencies": dependencies,
        "protected": {"required": True},
    }
    policy.setdefault("limits", {})
    return policy


def read_checks(report: Dict[str, Any], theorem_name: str) -> Tuple[Dict[str, str], List[str]]:
    """``(checker -> status, reasons of the checks that did not pass)`` for the target."""

    checks: Dict[str, str] = {}
    reasons: List[str] = []
    for row in report.get("checks", []) or []:
        if str(row.get("target", "")) != theorem_name:
            continue
        name, status = str(row.get("check", "")), str(row.get("status", ""))
        checks[name] = status
        if status != "passed":
            evidence = row.get("evidence")
            if isinstance(evidence, dict):
                detail = evidence.get("detail") or evidence.get("forbidden") or evidence.get("reason") or ""
                evidence = detail if detail else json.dumps(evidence)[:160]
            reasons.append(f"{name}: {status}" + (f" ({str(evidence)[:160]})" if evidence else ""))
    return checks, reasons


class QEDLeafGate:
    def __init__(self, settings: Optional[QEDLeafSettings] = None, runner: Runner = _run) -> None:
        self.settings = settings or QEDLeafSettings.from_env()
        self.runner = runner

    def check(
        self,
        proof_source: str,
        statement_source: str,
        theorem_name: str,
        project_dir: Optional[Path] = None,
    ) -> GateVerdict:
        """Run QED_LEAF's analyzer on one proof; never raises."""

        started = time.time()
        settings = self.settings
        if settings.policy_path is None or not settings.policy_path.is_file():
            return GateVerdict("skipped", "no QED_LEAF policy (QEDAI_QED_LEAF_POLICY); run scripts/hpc/prepare_qed_leaf.sh")
        try:
            base = json.loads(settings.policy_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return GateVerdict("inconclusive", f"policy unreadable: {exc}", seconds=time.time() - started)
        output_dir = settings.output_dir or (Path(project_dir) if project_dir else Path.cwd()) / ".qed-leaf"
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix="run_", dir=str(output_dir)))
        except OSError as exc:
            return GateVerdict("inconclusive", f"cannot create the gate's work directory: {exc}", seconds=time.time() - started)
        try:
            candidate_dir, protected_dir = work / "candidate", work / "protected"
            candidate_dir.mkdir()
            protected_dir.mkdir()
            (candidate_dir / f"{MODULE}.lean").write_text(proof_source.rstrip() + "\n", encoding="utf-8", newline="\n")
            (protected_dir / f"{MODULE}.lean").write_text(protected_source(statement_source), encoding="utf-8", newline="\n")
            policy_file = work / "policy.json"
            policy_file.write_text(
                json.dumps(gate_policy(base, settings.policy_path.parent, theorem_name), indent=2) + "\n", encoding="utf-8"
            )
            command = [
                settings.python, "-m", "qed_leaf", "analyze",
                "--source", str(candidate_dir), "--protected", str(protected_dir),
                "--policy", str(policy_file), "--output", str(output_dir),
                "--local-trust", "--format", "json", "--timeout", str(int(settings.timeout)),
            ]
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            if settings.repo_dir is not None:
                env["PYTHONPATH"] = str(settings.repo_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            try:
                returncode, stdout, stderr = self.runner(command, str(work), env, settings.timeout * 3 + 120)
            except subprocess.TimeoutExpired:
                return GateVerdict("inconclusive", "QED_LEAF did not finish in time", seconds=time.time() - started)
            except OSError as exc:
                return GateVerdict("inconclusive", f"QED_LEAF could not be started: {exc}", seconds=time.time() - started)
            summary = _last_json(stdout) or _last_json(stderr)
            if summary is None:
                tail = (stderr or stdout).strip()[-400:]
                return GateVerdict(
                    "inconclusive", f"QED_LEAF returned no verdict (exit {returncode}): {tail}", seconds=time.time() - started
                )
            status = str(summary.get("status", "inconclusive"))
            if status not in ("passed", "failed", "inconclusive"):
                status = "inconclusive"
            report_path = str(summary.get("path", "") or "")
            checks: Dict[str, str] = {}
            reasons: List[str] = []
            if report_path and Path(report_path).is_file():
                try:
                    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
                    checks, reasons = read_checks(report, theorem_name)
                    if status == "inconclusive" and report.get("reason"):
                        reasons.insert(0, str(report["reason"]))
                    worker = report.get("worker") or {}
                    if status != "passed" and worker.get("reason"):
                        reasons.append(f"worker: {worker['reason']}")
                except (OSError, ValueError) as exc:
                    reasons.append(f"report unreadable: {exc}")
            if summary.get("reason") and not reasons:
                reasons.append(str(summary["reason"]))
            return GateVerdict(status, "; ".join(reasons)[:1000], checks, report_path, time.time() - started)
        except Exception as exc:  # the gate must never take a run down
            return GateVerdict("inconclusive", f"{type(exc).__name__}: {exc}", seconds=time.time() - started)
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _last_json(text: str) -> Optional[Dict[str, Any]]:
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return None
