"""ProofBench problem loading and target guards.

ProofBench (published as LPBench) is a Lean 4 project: one folder per problem
under ``ProofBench/PROBLEMS/Pxxx`` holding ``Pxxx.lean`` (the target theorem
``Pxxx`` ending in ``sorry``, preceded by the definitions it needs) and, for
open problems, ``_LB``/``_UB``/``_DISPROVE`` companion files.  Metadata lives
in ``ProofBench/DATABASE/Database.json``.

What a benchmark process receives: the problem file cut at the target's proof
entry (imports, definitions, the root declaration and ``:= by``) plus the
database's informal statement summary.  It never receives the informal proof,
the companion files' proofs, or the hidden ``ProofBench/Mathlib`` sources.

Guards on a candidate proof:

* the root declaration must match the reference exactly (as for miniF2F);
* the preamble's non-theorem commands (definitions, structures, instances,
  variables, notation, ...) must be unchanged, so a proof cannot redefine the
  objects the statement talks about; helper lemmas may be added;
* the final Lean check runs inside the ProofBench project, and ``#print
  axioms`` must report only the permitted axioms.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Optional, Sequence

from benchmarks.minif2f.dataset import (
    DatasetValidationError,
    _find_root_assignment,
    _strip_comments,
    canonical_declaration,
    raw_declaration,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "ProofBench"
DEFAULT_PERMITTED_AXIOMS = ("propext", "Classical.choice", "Quot.sound")

_PROBLEM_DIR = re.compile(r"^P\d{3}$")
_FORBIDDEN = re.compile(r"\b(?:sorry|admit|axiom|unsafe|native_decide)\b")
_DECLARATION_KEYWORDS = (
    "def", "abbrev", "structure", "inductive", "class", "instance", "theorem", "lemma",
    "example", "open", "namespace", "section", "end", "variable", "universe", "set_option",
    "attribute", "notation", "macro", "macro_rules", "syntax", "elab", "axiom", "opaque",
    "import", "noncomputable",
)
_COMMAND_START = re.compile(
    r"(?m)^(?=(?:@\[[^\n]*\][ \t]*)*(?:(?:private|protected|noncomputable|scoped|local)[ \t]+)*(?:"
    + "|".join(_DECLARATION_KEYWORDS)
    + r")\b)"
)
_THEOREM_LIKE = re.compile(
    r"^(?:@\[[^\n]*\][ \t]*)*(?:(?:private|protected|noncomputable)[ \t]+)*(?:theorem|lemma|example)\b"
)
_DOCSTRING = re.compile(r"/--.*?-/", re.DOTALL)


class ProofBenchLayoutError(ValueError):
    """The checkout does not look like a ProofBench project."""


@dataclass(frozen=True)
class ProofBenchProblem:
    problem_id: str                 # "P013"
    name: str                       # database name, e.g. "Beck–Fiala discrepancy theorem"
    difficulty: str                 # database difficulty, verbatim
    difficulty_group: str           # calibration | undergraduate | research | open | other
    theorem_name: str               # "P013"
    natural_language: str
    formal_source: str              # imports + preamble + root declaration + ":= by"
    raw_declaration: str
    reference_declaration: str
    trusted_prefix_commands: tuple[str, ...]
    imports: tuple[str, ...]
    module: str                     # "ProofBench.PROBLEMS.P013.P013"
    source_path: str
    variants: tuple[str, ...] = ()  # ("LB", "UB", "DISPROVE")
    permitted_axioms: tuple[str, ...] = DEFAULT_PERMITTED_AXIOMS
    trailing_declarations: int = 0
    msc: tuple[str, ...] = ()
    # Targets sharing a group_key are alternatives of one problem (ArXivLean
    # 09/2026: prove or disprove); the problem counts as solved if any is.
    group_key: str = ""
    benchmark: str = "proofbench"

    @property
    def key(self) -> str:
        # ProofBench keeps "main/" so earlier runs can still be resumed.
        prefix = "main" if self.benchmark == "proofbench" else self.benchmark
        return f"{prefix}/{self.problem_id}"

    @property
    def category(self) -> str:
        return self.difficulty_group


def difficulty_group(raw: str) -> str:
    text = str(raw or "").strip().lower()
    if text.startswith("calibration"):
        return "calibration"
    if text.startswith("undergraduate"):
        return "undergraduate"
    if text.startswith("open"):
        return "open"
    if text.startswith("research"):
        return "research"
    return "other"


def resolve_root(root: Optional[str | Path] = None) -> Path:
    candidate = Path(root or os.getenv("QEDAI_PROOFBENCH_ROOT") or DEFAULT_ROOT).resolve()
    if not (candidate / "ProofBench" / "PROBLEMS").is_dir():
        raise ProofBenchLayoutError(
            f"{candidate} has no ProofBench/PROBLEMS folder; pass --root or set QEDAI_PROOFBENCH_ROOT"
        )
    return candidate


def load_database(root: Path) -> dict[str, dict[str, Any]]:
    path = root / "ProofBench" / "DATABASE" / "Database.json"
    if not path.is_file():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(rows, Mapping):
        rows = list(rows.values())
    database: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        identifier = str(row.get("id", "")).strip()
        if identifier.isdigit():
            identifier = f"P{int(identifier):03d}"
        if identifier:
            database[identifier] = dict(row)
    return database


def _informal(row: Mapping[str, Any]) -> str:
    summary = str(row.get("informal_statement_summary") or "").strip()
    if summary:
        return summary
    statement = row.get("informal_statement") or ""
    if isinstance(statement, (list, tuple)):
        statement = "\n".join(str(item) for item in statement)
    return str(statement).strip()


def _permitted_axioms(row: Mapping[str, Any]) -> tuple[str, ...]:
    raw = row.get("permitted_axioms")
    if isinstance(raw, (list, tuple)) and raw:
        return tuple(str(item).strip() for item in raw if str(item).strip())
    return DEFAULT_PERMITTED_AXIOMS


def prefix_commands(source_before_root: str) -> tuple[str, ...]:
    """The preamble's commands with theorem-like ones removed, canonicalised.

    Comments and docstrings are stripped and whitespace collapsed, so the guard
    compares what Lean elaborates, not how it was typeset.
    """

    text = _strip_comments(_DOCSTRING.sub(" ", source_before_root))
    chunks = [chunk for chunk in _COMMAND_START.split(text) if chunk.strip()]
    commands: list[str] = []
    for chunk in chunks:
        collapsed = re.sub(r"\s+", " ", chunk).strip()
        if _THEOREM_LIKE.match(collapsed):
            continue
        commands.append(collapsed)
    return tuple(commands)


def _root_start(source: str, theorem_name: str) -> int:
    declaration = raw_declaration(source, theorem_name)
    start = source.find(declaration)
    if start < 0:
        raise DatasetValidationError(f"Cannot locate the declaration of {theorem_name}")
    return start


def _imports(source: str) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            line.strip()[len("import "):].strip()
            for line in source.splitlines()
            if line.strip().startswith("import ")
        )
    )


def problem_from_file(
    path: Path,
    root: Path,
    database: Mapping[str, Mapping[str, Any]],
) -> ProofBenchProblem:
    """Build one benchmark target from ``PROBLEMS/Pxxx/Pxxx.lean``.

    The file is cut at the root theorem's proof entry: everything after the
    ``:=`` (the ``sorry``, a partial proof skeleton, trailing lemmas) is
    dropped, which is safe because nothing after the root can be used by its
    proof.  Files whose preamble itself contains ``sorry`` (auxiliary targets,
    as in P070) are refused: the trusted source must be sorry-free.
    """

    problem_id = path.stem
    source = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    declaration = raw_declaration(source, problem_id)
    start = _root_start(source, problem_id)
    # ``raw_declaration`` ends just before ``:=``; scan on from there for it.
    assignment = _find_root_assignment(source, start + len(declaration))
    prefix = source[:start]
    formal_source = f"{source[:assignment].rstrip()} := by\n"
    executable_prefix = _strip_comments(prefix)
    if _FORBIDDEN.search(executable_prefix):
        raise DatasetValidationError(
            f"{problem_id}: the preamble contains a forbidden construct "
            "(an auxiliary target with sorry?); the trusted source must be sorry-free"
        )
    if _FORBIDDEN.search(_strip_comments(declaration)):
        raise DatasetValidationError(f"{problem_id}: forbidden construct inside the declaration")
    trailing = len(re.findall(r"(?m)^\s*(?:theorem|lemma)\b", source[assignment:]))
    row = database.get(problem_id, {})
    folder = path.parent
    variants = tuple(
        sorted(
            item.stem[len(problem_id) + 1:]
            for item in folder.glob(f"{problem_id}_*.lean")
        )
    )
    relative = path.relative_to(root).with_suffix("")
    module = ".".join(relative.parts)
    msc = row.get("msc") or ()
    if isinstance(msc, str):
        msc = (msc,)
    return ProofBenchProblem(
        problem_id=problem_id,
        name=str(row.get("name") or problem_id),
        difficulty=str(row.get("difficulty") or ""),
        difficulty_group=difficulty_group(str(row.get("difficulty") or "")),
        theorem_name=problem_id,
        natural_language=_informal(row) or f"Prove theorem {problem_id} of ProofBench.",
        formal_source=formal_source,
        raw_declaration=declaration,
        reference_declaration=canonical_declaration(formal_source, problem_id),
        trusted_prefix_commands=prefix_commands(prefix),
        imports=_imports(source),
        module=module,
        source_path=str(path),
        variants=variants,
        permitted_axioms=_permitted_axioms(row),
        trailing_declarations=trailing,
        msc=tuple(str(item) for item in msc),
    )


def target_from_source(
    source: str,
    theorem_name: str,
    *,
    problem_id: str,
    benchmark: str,
    name: str = "",
    difficulty: str = "",
    difficulty_group: str = "other",
    natural_language: str = "",
    module: str = "",
    source_path: str = "",
    permitted_axioms: Iterable[str] = DEFAULT_PERMITTED_AXIOMS,
    group_key: str = "",
    declaration_offset: Optional[int] = None,
    remove_other_targets: bool = False,
) -> ProofBenchProblem:
    """One benchmark target from the full text of the file that states it.

    ``declaration_offset`` (the start of the target's declaration line) picks
    the right one when a local name occurs twice.  With
    ``remove_other_targets`` the other ``sorry`` theorems of the file are
    removed from the preamble (``lean_source.remove_sorry_theorems``).
    """

    from .lean_source import remove_sorry_theorems

    text = source.replace("\r\n", "\n")
    if declaration_offset is None:
        declaration = raw_declaration(text, theorem_name)
        start = _root_start(text, theorem_name)
    else:
        start = declaration_offset
        declaration = raw_declaration(text[start:], theorem_name)
        start += text[start:].find(declaration)
    assignment = _find_root_assignment(text, start + len(declaration))
    prefix = text[:start]
    removed: list[str] = []
    if remove_other_targets:
        prefix, removed = remove_sorry_theorems(prefix)
    formal_source = f"{(prefix + text[start:assignment]).rstrip()} := by\n"
    if _FORBIDDEN.search(_strip_comments(prefix)):
        raise DatasetValidationError(
            f"{problem_id}: the preamble keeps a forbidden construct (a definition or instance "
            "with sorry?); the trusted source must be sorry-free"
        )
    if _FORBIDDEN.search(_strip_comments(declaration)):
        raise DatasetValidationError(f"{problem_id}: forbidden construct inside the declaration")
    return ProofBenchProblem(
        problem_id=problem_id,
        name=name or problem_id,
        difficulty=difficulty,
        difficulty_group=difficulty_group,
        theorem_name=theorem_name,
        natural_language=natural_language or f"Prove the Lean theorem {theorem_name}.",
        formal_source=formal_source,
        raw_declaration=declaration,
        reference_declaration=canonical_declaration(formal_source, theorem_name),
        trusted_prefix_commands=prefix_commands(prefix),
        imports=_imports(prefix),
        module=module,
        source_path=source_path,
        permitted_axioms=tuple(permitted_axioms),
        trailing_declarations=len(re.findall(r"(?m)^\s*(?:theorem|lemma)\b", text[assignment:])),
        group_key=group_key,
        benchmark=benchmark,
    )


def load_problems(
    root: Optional[str | Path] = None,
) -> tuple[list[ProofBenchProblem], list[dict[str, str]]]:
    """Load every main problem file; return ``(problems, skipped)``.

    ``skipped`` lists the files that cannot be benchmark targets and why, so a
    run's manifest records them instead of silently shrinking the set.
    """

    base = resolve_root(root)
    database = load_database(base)
    problems: list[ProofBenchProblem] = []
    skipped: list[dict[str, str]] = []
    problems_dir = base / "ProofBench" / "PROBLEMS"
    for folder in sorted(problems_dir.iterdir()):
        if not folder.is_dir() or not _PROBLEM_DIR.match(folder.name):
            continue
        main_file = folder / f"{folder.name}.lean"
        if not main_file.is_file():
            skipped.append({"problem_id": folder.name, "reason": "no main file"})
            continue
        try:
            problems.append(problem_from_file(main_file, base, database))
        except DatasetValidationError as exc:
            skipped.append({"problem_id": folder.name, "reason": str(exc)})
    return problems, skipped


def declaration_matches_reference(candidate_source: str, problem: ProofBenchProblem) -> bool:
    try:
        return (
            canonical_declaration(candidate_source, problem.theorem_name)
            == problem.reference_declaration
        )
    except DatasetValidationError:
        return False


def prefix_matches_reference(candidate_source: str, problem: ProofBenchProblem) -> bool:
    """True when the candidate's preamble defines exactly what the reference does.

    Added theorems and lemmas are allowed (they are checked by Lean like any
    other proof text); any change to definitions, structures, instances,
    variables, notation or imports is refused.
    """

    try:
        start = _root_start(candidate_source, problem.theorem_name)
    except DatasetValidationError:
        return False
    return prefix_commands(candidate_source[:start]) == problem.trusted_prefix_commands


_MODULE_NAME = re.compile(r"^[A-Za-z_][\w']*(?:\.[A-Za-z_][\w']*)*$")


def with_extra_imports(problem: ProofBenchProblem, modules: Sequence[str]) -> ProofBenchProblem:
    """The target with ``import`` lines for ``modules`` added to its header.

    ProofBench lets a solution import Mathlib proper (README / CLAUDE.md: a
    challenge "may import only Mathlib proper and ProofBench.Mathlib_Problems.*",
    and the statements are audited to compile under ``import Mathlib``).  The
    problem files themselves import narrow modules, so tactics such as
    ``linarith``, ``norm_num`` or ``positivity`` are "unknown" there.  The added
    imports become part of the trusted source: every arm and every check sees
    the same header, and the preamble guard expects it.
    """

    present = set(problem.imports)
    wanted = [item.strip() for item in modules if item.strip() and item.strip() not in present]
    for item in wanted:
        hidden = item == "ProofBench.Mathlib" or item.startswith("ProofBench.Mathlib.")
        if hidden or not _MODULE_NAME.match(item):
            # the proctor library ProofBench.Mathlib stays hidden from test-takers
            raise DatasetValidationError(f"not an allowed extra import: {item!r}")
    if not wanted:
        return problem
    lines = problem.formal_source.split("\n")
    insert_at = 0
    depth = 0
    for index, line in enumerate(lines):
        stripped = line.strip()
        if depth or stripped.startswith("/-"):
            depth = max(0, depth + line.count("/-") - line.count("-/"))
            continue
        if not stripped or stripped.startswith("--"):
            continue
        if stripped.startswith("import "):
            insert_at = index + 1
            continue
        break
    lines[insert_at:insert_at] = [f"import {item}" for item in wanted]
    formal_source = "\n".join(lines)
    start = _root_start(formal_source, problem.theorem_name)
    prefix = formal_source[:start]
    return replace(
        problem,
        formal_source=formal_source,
        trusted_prefix_commands=prefix_commands(prefix),
        imports=_imports(prefix),
    )


def select_problems(
    problems: Sequence[ProofBenchProblem],
    *,
    ids: Iterable[str] = (),
    difficulties: Iterable[str] = (),
) -> list[ProofBenchProblem]:
    selected = list(problems)
    raw = {item.strip() for item in ids if item.strip()}
    if raw:
        # ProofBench ids may be given as 13 or P013; other benchmarks' ids are
        # matched exactly, or by a ProofBench-style normalisation when that fits.
        requested = set()
        for item in raw:
            upper = item.upper()
            if upper.isdigit():
                requested.add(f"P{int(upper):03d}")
            elif re.fullmatch(r"P\d{3}", upper):
                requested.add(upper)
            else:
                requested.add(item)
        selected = [item for item in selected if item.problem_id in requested]
        missing = requested - {item.problem_id for item in selected}
        if missing:
            raise ValueError("Unknown problem ids: " + ", ".join(sorted(missing)))
    groups = {item.strip().lower() for item in difficulties if item.strip()}
    if groups and "all" not in groups:
        selected = [item for item in selected if item.difficulty_group in groups]
    return selected
