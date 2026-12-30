"""Toolchain agreement and axiom checks for ProofBench runs.

ProofBench pins its own Lean and Mathlib (``lean-toolchain`` in the project
root).  QEDAI's checkers run ``lake env lean`` and ``lake env <repl>`` in the
current directory, so a run must execute inside the ProofBench project with a
REPL built for the same toolchain; the checks here make a mismatch a clear
error before any model is called instead of a stream of import failures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Optional, Sequence

from backend.src.steps.lean_text import strip_comments

_LEAN_VERSION = re.compile(r"Lean \(version ([0-9A-Za-z.\-]+)")
_AXIOMS = re.compile(r"'([^']+)' depends on axioms: \[([^\]]*)\]")
_NO_AXIOMS = re.compile(r"'([^']+)' does not depend on any axioms")


def read_toolchain(path: Path) -> str:
    """``leanprover/lean4:v4.34.1`` -> ``v4.34.1`` (empty when unreadable)."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return text.split(":", 1)[1].strip() if ":" in text else text


def repl_toolchain(repl_binary: str) -> tuple[str, str]:
    """The toolchain the REPL binary was built with, from its repository.

    The binary sits at ``<repo>/.lake/build/bin/repl``; the repository's
    ``lean-toolchain`` file names the version.  Returns ``(version, path)``.
    """

    binary = Path(repl_binary).expanduser().resolve()
    for ancestor in binary.parents:
        candidate = ancestor / "lean-toolchain"
        if candidate.is_file():
            return read_toolchain(candidate), str(candidate)
    return "", ""


def lake_lean_version(cwd: Path, timeout: float = 120.0) -> str:
    """Version string ``lake env lean --version`` reports inside ``cwd``."""
    try:
        completed = subprocess.run(
            ["lake", "env", "lean", "--version"],
            cwd=str(cwd), capture_output=True, text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    match = _LEAN_VERSION.search(completed.stdout + completed.stderr)
    return match.group(1) if match else ""


@dataclass
class ToolchainReport:
    project_toolchain: str
    lake_lean_version: str
    repl_binary: str
    repl_toolchain: str
    repl_toolchain_path: str
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict:
        return {
            "project_toolchain": self.project_toolchain,
            "lake_lean_version": self.lake_lean_version,
            "repl_binary": self.repl_binary,
            "repl_toolchain": self.repl_toolchain,
            "repl_toolchain_path": self.repl_toolchain_path,
            "problems": list(self.problems),
            "ok": self.ok,
        }


def _same_version(left: str, right: str) -> bool:
    return left.lstrip("v") == right.lstrip("v")


def check_toolchain(project_root: Path, repl_binary: Optional[str], *, run_lake: bool = True) -> ToolchainReport:
    project = read_toolchain(project_root / "lean-toolchain")
    report = ToolchainReport(
        project_toolchain=project,
        lake_lean_version=lake_lean_version(project_root) if run_lake else "",
        repl_binary=repl_binary or "",
        repl_toolchain="",
        repl_toolchain_path="",
    )
    if not project:
        report.problems.append(f"{project_root} has no readable lean-toolchain file")
    if run_lake and report.lake_lean_version and project and not _same_version(report.lake_lean_version, project):
        report.problems.append(
            f"lake env lean reports {report.lake_lean_version} but the project pins {project}; "
            "run `lake build` in the ProofBench checkout first"
        )
    if run_lake and not report.lake_lean_version:
        report.problems.append("`lake env lean --version` failed inside the ProofBench project")
    if repl_binary:
        if not Path(repl_binary).expanduser().is_file():
            report.problems.append(f"QEDAI_LEAN_REPL_BIN={repl_binary} does not exist")
        else:
            version, path = repl_toolchain(repl_binary)
            report.repl_toolchain, report.repl_toolchain_path = version, path
            if version and project and not _same_version(version, project):
                report.problems.append(
                    f"the REPL at {repl_binary} was built for {version} but ProofBench pins {project}; "
                    "build leanprover-community/repl at that tag and point QEDAI_LEAN_REPL_BIN at it"
                )
    return report


def built_module_exists(project_root: Path, module: str) -> bool:
    """Whether ``lake build`` produced the .olean for ``module`` (either Lake layout)."""
    relative = Path(*module.split("."))
    candidates = (
        project_root / ".lake" / "build" / "lib" / "lean" / relative.with_suffix(".olean"),
        project_root / ".lake" / "build" / "lib" / relative.with_suffix(".olean"),
    )
    return any(path.is_file() for path in candidates)


@dataclass
class AxiomCheck:
    attempted: bool
    axioms: tuple[str, ...]
    ok: bool
    output: str
    elapsed_seconds: float

    def to_dict(self) -> dict:
        return {
            "attempted": self.attempted,
            "axioms": list(self.axioms),
            "ok": self.ok,
            "output": self.output[-4000:],
            "elapsed_seconds": self.elapsed_seconds,
        }


async def validate_statements(
    problems: Sequence,
    repl_binary: str,
    cwd: Path,
    *,
    pool_size: int = 2,
    timeout: float = 900.0,
) -> dict:
    """``{problem_id: first error}`` for targets whose statement does not elaborate.

    Each trusted source is closed with ``sorry`` and sent through the Lean REPL
    inside the project, so the check sees exactly what the search will see.
    The ``sorry`` is only ever compiled here; it can never become a result.
    Targets that share imports reuse one REPL process.
    """

    from backend.src.verifier.lean_repl import LeanReplPool

    pool = LeanReplPool.from_binary(repl_binary, workspace_dir=str(cwd), size=max(1, int(pool_size)))
    failures: dict = {}

    async def one(problem) -> None:
        check = await pool.check(problem.formal_source + "  sorry\n", timeout=timeout)
        if check.timed_out:
            failures[problem.problem_id] = f"timed out after {timeout:.0f}s"
        elif check.returncode != 0:
            lines = [line for line in check.output.splitlines() if "error" in line]
            failures[problem.problem_id] = (lines[0] if lines else check.output.strip()[:300])[:300]

    try:
        import asyncio

        await asyncio.gather(*(one(problem) for problem in problems))
    finally:
        await pool.close()
    return failures


_NAMESPACE_LINE = re.compile(r"^\s*namespace\s+(\S+)\s*$")
_SECTION_LINE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)?(?:(?:noncomputable|public|private)\s+)*section(?:\s+\S+)?\s*$"
)
_END_LINE = re.compile(r"^\s*end(?:\s+\S+)?\s*$")


def qualified_theorem_name(source: str, theorem_name: str) -> str:
    """The full name Lean gives ``theorem_name`` in ``source``.

    ``#print axioms`` reports the declaration under its namespaced name
    (``'RangeCapturing.P034' depends on axioms: ...``), so the open
    ``namespace``/``section`` scopes in front of the last declaration of the
    theorem are followed.  Without such a declaration the name is unchanged.
    """

    name = str(theorem_name or "").strip()
    if name.startswith("_root_."):
        return name[len("_root_."):]
    text = strip_comments(str(source or ""))
    declaration = re.compile(
        r"(?m)^[ \t]*(?:@\[[^\n]*\][ \t]*)*(?:(?:private|protected|noncomputable)[ \t]+)*"
        r"(?:theorem|lemma)[ \t]+" + re.escape(name) + r"(?=[\s(:\[{])"
    )
    matches = list(declaration.finditer(text))
    if not matches:
        return name
    scopes: list[Optional[str]] = []  # namespace name, or None for a section
    for line in text[: matches[-1].start()].splitlines():
        namespace = _NAMESPACE_LINE.match(line)
        if namespace:
            scopes.append(namespace.group(1))
        elif _SECTION_LINE.match(line):
            scopes.append(None)
        elif _END_LINE.match(line) and scopes:
            scopes.pop()
    prefix = ".".join(item for item in scopes if item)
    return f"{prefix}.{name}" if prefix else name


def parse_axioms(output: str, theorem_name: str, qualified_name: str = "") -> Optional[tuple[str, ...]]:
    """Axioms Lean printed for the theorem, or ``None`` when it printed none for it.

    Lean names the theorem by its full name; ``qualified_name`` (from
    :func:`qualified_theorem_name`) and the bare name are accepted.
    """

    accepted = {name for name in (str(theorem_name or "").strip(), str(qualified_name or "").strip()) if name}
    for match in _AXIOMS.finditer(output):
        if match.group(1) in accepted:
            return tuple(item.strip() for item in match.group(2).split(",") if item.strip())
    for match in _NO_AXIOMS.finditer(output):
        if match.group(1) in accepted:
            return ()
    return None


def check_axioms(
    proof_source: str,
    theorem_name: str,
    permitted: Sequence[str],
    *,
    cwd: Path,
    timeout: float = 600.0,
) -> AxiomCheck:
    """Compile ``proof_source`` with ``#print axioms`` appended and compare.

    Runs the same ``lake env lean`` the verifier uses, inside the project, so
    the answer reflects the proof as checked.  A proof that depends on
    ``sorryAx`` or on any axiom outside ``permitted`` is not a benchmark pass.
    """

    started = time.perf_counter()
    # The full name resolves from inside the theorem's namespace and after it.
    qualified = qualified_theorem_name(proof_source, theorem_name)
    source = proof_source.rstrip() + f"\n\n#print axioms {qualified}\n"
    path: Optional[Path] = None
    try:
        descriptor, filename = tempfile.mkstemp(prefix="qedai_axioms_", suffix=".lean", dir=str(cwd))
        os.close(descriptor)
        path = Path(filename)
        path.write_text(source, encoding="utf-8", newline="\n")
        completed = subprocess.run(
            ["lake", "env", "lean", path.name],
            cwd=str(cwd), capture_output=True, timeout=timeout, check=False,
        )
        output = (completed.stdout + b"\n" + completed.stderr).decode("utf-8", errors="replace")
        axioms = parse_axioms(output, theorem_name, qualified)
        if axioms is None:
            return AxiomCheck(True, (), False, output, time.perf_counter() - started)
        allowed = set(permitted)
        ok = completed.returncode == 0 and all(axiom in allowed for axiom in axioms)
        return AxiomCheck(True, axioms, ok, output, time.perf_counter() - started)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return AxiomCheck(True, (), False, f"{type(exc).__name__}: {exc}", time.perf_counter() - started)
    finally:
        if path is not None:
            path.unlink(missing_ok=True)
