"""Pinned miniF2F Lean 4 loading and target-statement guards.

The loader deliberately drops ``nl_proof``.  A benchmark process receives the
natural-language statement and reference Lean theorem, never the dataset's
informal solution.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any, Iterable, Mapping, Optional, Sequence


DATASET_ID = "AI-MO/minif2f_test"
DATASET_REVISION = "5def318348521dfc34875045a9ecddf729a2b49f"
EXPECTED_SPLIT_SIZES = {"test": 244}
# ProofNet# (Lean 4 port of ProofNet with fixed statements, 371 problems of
# undergraduate mathematics): the same harness, another source.  Every problem
# carries its own header (imports, ``open`` lines) and sometimes helper ``def``s.
PROOFNET_DATASET_ID = "PAug/ProofNetSharp"
PROOFNET_DATASET_REVISION = "a8da405fbd1e348a87445c2e562c747b7e26dc8f"
PROOFNET_SPLIT_SIZES = {"test": 186, "valid": 185}
MATHLIB_COMPAT_PROFILE = "qedai-mathlib-v4.30-bigop-complex-norm-v1"


class DatasetValidationError(ValueError):
    """The downloaded row cannot be used as a sound benchmark target."""


@dataclass(frozen=True)
class MiniF2FProblem:
    dataset_id: str
    split: str
    theorem_name: str
    category: str
    natural_language: str
    formal_source: str
    raw_declaration: str
    reference_declaration: str
    compatibility_transforms: tuple[str, ...] = ()
    # True when formal_source starts with the problem's own header (and helper
    # definitions) instead of the shared miniF2F preamble.
    own_preamble: bool = False

    @property
    def key(self) -> str:
        return f"{self.split}/{self.dataset_id}"


@dataclass(frozen=True)
class LeanSignatureValidation:
    success: bool
    declarations: int
    elapsed_seconds: float
    output: str
    # Own-preamble datasets: ids of problems whose reference statement does not
    # elaborate (empty for the shared-preamble miniF2F check).
    failed_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "declarations": self.declarations,
            "elapsed_seconds": self.elapsed_seconds,
            "output": self.output[-8000:],
            "failed_ids": list(self.failed_ids),
        }


_THEOREM_NAME = re.compile(r"\b(?:theorem|lemma)\s+([^\s(:\[{]+)")
_TRAILING_PLACEHOLDER = re.compile(r":=\s*(?:by\s+)?sorry\s*$", re.DOTALL)
_TRAILING_PROOF_ENTRY = re.compile(r":=\s*by\s*$", re.DOTALL)
_LEGACY_BIG_OPERATOR_IN = re.compile(r"([∑∏][^,\n]*?)\s+in\s+")


def _port_mathlib_syntax(source: str) -> tuple[str, tuple[str, ...]]:
    """Apply explicit, semantics-preserving ports for QEDAI's Mathlib pin."""

    output = source
    transforms: list[str] = []
    output, big_operator_count = _LEGACY_BIG_OPERATOR_IN.subn(r"\1 ∈ ", output)
    if big_operator_count:
        transforms.append("legacy_big_operator_in_to_membership")
    output, complex_abs_count = re.subn(r"\bComplex\.abs\b", "norm", output)
    if complex_abs_count:
        transforms.append("complex_abs_to_norm")
    return output, tuple(transforms)


def split_sizes(dataset_id: str = DATASET_ID) -> dict[str, int]:
    return PROOFNET_SPLIT_SIZES if dataset_id == PROOFNET_DATASET_ID else EXPECTED_SPLIT_SIZES


def expected_split_size(dataset_id: str, split: str) -> int:
    sizes = split_sizes(dataset_id)
    return sizes.get(str(split).strip().lower(), 0)


def default_revision(dataset_id: str) -> str:
    return PROOFNET_DATASET_REVISION if dataset_id == PROOFNET_DATASET_ID else DATASET_REVISION


def is_pinned_dataset(dataset_id: str, revision: str) -> bool:
    return (dataset_id, revision) in {
        (DATASET_ID, DATASET_REVISION),
        (PROOFNET_DATASET_ID, PROOFNET_DATASET_REVISION),
    }


def _normalise_split(split: str, dataset_id: str = DATASET_ID) -> str:
    cleaned = str(split).strip().lower()
    sizes = split_sizes(dataset_id)
    if cleaned not in sizes:
        if dataset_id == PROOFNET_DATASET_ID:
            raise DatasetValidationError(
                f"Unsupported ProofNet# split {split!r}; use 'test' (186) or 'valid' (185)"
            )
        raise DatasetValidationError(
            f"Unsupported benchmark split {split!r}; the pinned AI-MO source "
            "contains the 244-problem held-out test set"
        )
    return cleaned


def _proof_entry_source(formal_statement: str) -> str:
    source = str(formal_statement or "").strip()
    if not source:
        raise DatasetValidationError("Empty formal_statement")
    if _TRAILING_PROOF_ENTRY.search(source):
        cleaned = source
    elif _TRAILING_PLACEHOLDER.search(source):
        cleaned = _TRAILING_PLACEHOLDER.sub(":= by", source)
    else:
        raise DatasetValidationError(
            "Expected the dataset theorem to end at an open ':= by' proof entry"
        )
    executable = _strip_comments(cleaned)
    if re.search(r"\b(?:sorry|admit|axiom|unsafe|native_decide)\b", executable):
        raise DatasetValidationError("Forbidden proof construct remains in benchmark root")
    return cleaned


def _theorem_name(formal_statement: str) -> str:
    match = _THEOREM_NAME.search(formal_statement)
    if not match:
        raise DatasetValidationError("No theorem or lemma name found")
    return match.group(1)


def classify_problem(dataset_id: str) -> str:
    name = dataset_id.lower()
    if "algebra" in name:
        return "algebra"
    if "numbertheory" in name or "number_theory" in name:
        return "number_theory"
    if "geometry" in name:
        return "geometry"
    if "induction" in name:
        return "induction"
    if name.startswith("imo"):
        return "imo"
    if name.startswith(("aime", "amc")):
        return "amc_aime"
    return "other"


def _find_root_assignment(source: str, start: int) -> int:
    stack: list[str] = []
    closing = {"(": ")", "[": "]", "{": "}"}
    block_depth = 0
    in_string = False
    escaped = False
    index = start

    while index < len(source) - 1:
        pair = source[index : index + 2]
        char = source[index]

        if block_depth:
            if pair == "/-":
                block_depth += 1
                index += 2
                continue
            if pair == "-/":
                block_depth -= 1
                index += 2
                continue
            index += 1
            continue

        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue

        if pair == "--":
            newline = source.find("\n", index + 2)
            index = len(source) if newline < 0 else newline + 1
            continue
        if pair == "/-":
            block_depth = 1
            index += 2
            continue
        if char == '"':
            in_string = True
            index += 1
            continue
        if char in closing:
            stack.append(closing[char])
        elif char in closing.values():
            if stack and stack[-1] == char:
                stack.pop()
        elif pair == ":=" and not stack:
            return index
        index += 1

    raise DatasetValidationError("Could not locate the root theorem proof assignment")


def _strip_comments(source: str) -> str:
    output: list[str] = []
    block_depth = 0
    index = 0
    while index < len(source):
        pair = source[index : index + 2]
        if block_depth:
            if pair == "/-":
                block_depth += 1
                index += 2
            elif pair == "-/":
                block_depth -= 1
                index += 2
            else:
                index += 1
            continue
        if pair == "--":
            newline = source.find("\n", index + 2)
            output.append(" ")
            index = len(source) if newline < 0 else newline + 1
            continue
        if pair == "/-":
            block_depth = 1
            output.append(" ")
            index += 2
            continue
        output.append(source[index])
        index += 1
    return "".join(output)


def raw_declaration(source: str, theorem_name: str) -> str:
    """Return the root declaration exactly as written, excluding ``:=``.

    Lean notation can be layout-sensitive.  Benchmark execution and signature
    validation therefore retain the source spelling and line breaks, while the
    canonical representation below is used only for equality checks.
    """

    pattern = re.compile(
        rf"(?m)^[ \t]*(?:@\[[^\n]*\][ \t]*)*"
        rf"(?:(?:private|protected|noncomputable)[ \t]+)*"
        rf"(?:theorem|lemma)[ \t]+{re.escape(theorem_name)}"
        rf"(?=[ \t\n(:\[{{])"
    )
    match = pattern.search(source)
    if not match:
        raise DatasetValidationError(
            f"Candidate does not declare the reference theorem {theorem_name!r}"
        )
    assignment = _find_root_assignment(source, match.end())
    return source[match.start() : assignment].rstrip()


def canonical_declaration(source: str, theorem_name: str) -> str:
    declaration = _strip_comments(raw_declaration(source, theorem_name))
    return re.sub(r"\s+", " ", declaration).strip()


def declaration_matches_reference(
    candidate_source: str,
    problem: MiniF2FProblem,
) -> bool:
    try:
        return (
            canonical_declaration(candidate_source, problem.theorem_name)
            == problem.reference_declaration
        )
    except DatasetValidationError:
        return False


def problem_from_row(row: Mapping[str, Any], split: Optional[str] = None) -> MiniF2FProblem:
    selected_split = _normalise_split(split or str(row.get("split", "")))
    dataset_id = str(row.get("id") or row.get("name") or "").strip()
    natural_language = str(
        row.get("nl_statement")
        or row.get("informal_stmt")
        or row.get("informal_prefix")
        or ""
    ).strip()
    if natural_language.startswith("/--") and natural_language.endswith("-/"):
        natural_language = natural_language[3:-2].strip()
    header = str(row.get("header", "")).strip()
    upstream_formal_statement = str(row.get("formal_statement", "")).strip()
    formal_statement, compatibility_transforms = _port_mathlib_syntax(
        upstream_formal_statement
    )
    if not dataset_id:
        raise DatasetValidationError("miniF2F row has no id")
    if not natural_language:
        raise DatasetValidationError(f"{dataset_id}: empty natural-language statement")

    theorem_name = _theorem_name(formal_statement)
    proof_entry = _proof_entry_source(formal_statement)
    formal_source = (
        f"{header}\n\n{proof_entry}".strip() if header else proof_entry
    ) + "\n"
    source_declaration = raw_declaration(formal_source, theorem_name)
    reference = canonical_declaration(formal_source, theorem_name)
    return MiniF2FProblem(
        dataset_id=dataset_id,
        split=selected_split,
        theorem_name=theorem_name,
        category=classify_problem(dataset_id),
        natural_language=natural_language,
        formal_source=formal_source,
        raw_declaration=source_declaration,
        reference_declaration=reference,
        compatibility_transforms=compatibility_transforms,
    )


def proofnet_problem_from_row(row: Mapping[str, Any], split: str) -> MiniF2FProblem:
    """Map one ProofNet# row; ``nl_proof`` is never read.

    The formal statement ends at ``:=``; the open proof entry is ``:= by``.  The
    row's own header (``import Mathlib`` and ``open`` lines) and any helper
    ``def``s before the theorem stay part of the trusted preamble.
    """

    selected_split = _normalise_split(split, PROOFNET_DATASET_ID)
    dataset_id = str(row.get("id") or "").strip()
    if not dataset_id:
        raise DatasetValidationError("ProofNet# row has no id")
    natural_language = str(row.get("nl_statement") or "").strip()
    if not natural_language:
        raise DatasetValidationError(f"{dataset_id}: empty natural-language statement")
    header = str(row.get("lean4_src_header") or "").strip()
    statement = str(row.get("lean4_formalization") or "").strip()
    if not statement:
        raise DatasetValidationError(f"{dataset_id}: empty formal statement")
    # Same explicit ports as for miniF2F (``∑ i in s`` is ``∑ i ∈ s`` in the pinned Mathlib).
    statement, compatibility_transforms = _port_mathlib_syntax(statement)
    if re.search(r":=\s*$", statement) and not _TRAILING_PROOF_ENTRY.search(statement):
        statement = statement + " by"
    theorem_name = _theorem_name(statement)
    proof_entry = _proof_entry_source(statement)
    formal_source = (
        f"{header}\n\n{proof_entry}".strip() if header else proof_entry
    ) + "\n"
    source_declaration = raw_declaration(formal_source, theorem_name)
    reference = canonical_declaration(formal_source, theorem_name)
    book = dataset_id.split("|", 1)[0].strip() or "other"
    return MiniF2FProblem(
        dataset_id=dataset_id,
        split=selected_split,
        theorem_name=theorem_name,
        category=book,
        natural_language=natural_language,
        formal_source=formal_source,
        raw_declaration=source_declaration,
        reference_declaration=reference,
        compatibility_transforms=compatibility_transforms,
        own_preamble=True,
    )


def load_problems(
    split: str,
    *,
    dataset_id: str = DATASET_ID,
    revision: str = DATASET_REVISION,
    cache_dir: Path | str = Path("data/benchmark_cache"),
    offline: bool = False,
    validate_expected_size: bool = True,
) -> list[MiniF2FProblem]:
    """Load one pinned split and immediately discard solution-bearing columns."""

    selected_split = _normalise_split(split, dataset_id)
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    try:
        from datasets import DownloadConfig, load_dataset
    except ImportError as exc:  # pragma: no cover - exercised by base Docker image
        raise RuntimeError(
            "miniF2F benchmarking requires requirements-benchmark.txt"
        ) from exc

    download_config = DownloadConfig(
        cache_dir=str(cache_dir),
        local_files_only=offline,
    )
    physical_split = "train" if dataset_id == DATASET_ID else selected_split
    to_problem = (
        proofnet_problem_from_row if dataset_id == PROOFNET_DATASET_ID else problem_from_row
    )
    dataset = load_dataset(
        dataset_id,
        revision=revision,
        split=physical_split,
        cache_dir=str(cache_dir),
        download_config=download_config,
    )
    solution_columns = [
        name
        for name in ("nl_proof", "informal_proof")
        if name in dataset.column_names
    ]
    if solution_columns:
        dataset = dataset.remove_columns(solution_columns)

    problems = [to_problem(row, selected_split) for row in dataset]
    keys = [problem.key for problem in problems]
    if len(keys) != len(set(keys)):
        raise DatasetValidationError(f"Duplicate problem id inside {selected_split} split")
    expected = expected_split_size(dataset_id, selected_split)
    if (
        validate_expected_size
        and dataset_id in (DATASET_ID, PROOFNET_DATASET_ID)
        and len(problems) != expected
    ):
        raise DatasetValidationError(
            f"Pinned {selected_split} split has {len(problems)} rows; expected {expected}"
        )
    return problems


def validate_reference_signatures(
    problems: Sequence[MiniF2FProblem],
    *,
    timeout_seconds: float = 900.0,
    workspace: Path | str = Path.cwd(),
) -> LeanSignatureValidation:
    """Ask Lean to elaborate every target type without treating it as a proof.

    The temporary file closes each open proof entry with ``sorry`` solely so
    Lean can elaborate the reference target types in one process. It is
    executed directly by Lake, never by QEDAI's strict proof verifier, is
    deleted immediately, and cannot contribute a benchmark pass.
    """

    if any(problem.own_preamble for problem in problems):
        return _validate_own_preamble_signatures(
            problems, timeout_seconds=timeout_seconds, workspace=workspace
        )
    declarations = [f"{problem.raw_declaration} := by\n  sorry" for problem in problems]
    source = (
        "import Mathlib\n"
        "import Aesop\n\n"
        "set_option maxHeartbeats 0\n\n"
        "open BigOperators Real Nat Topology Rat\n\n"
        "open scoped BigOperators\n\n"
        + "\n\n".join(declarations)
        + "\n"
    )
    root = Path(workspace).resolve()
    started = time.perf_counter()
    path: Optional[Path] = None
    try:
        descriptor, filename = tempfile.mkstemp(
            prefix="qedai_minif2f_signatures_", suffix=".lean", dir=str(root)
        )
        os.close(descriptor)
        path = Path(filename)
        path.write_text(source, encoding="utf-8", newline="\n")
        completed = subprocess.run(
            ["lake", "env", "lean", str(path)],
            cwd=str(root),
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
        output = (completed.stdout + b"\n" + completed.stderr).decode(
            "utf-8", errors="replace"
        )
        return LeanSignatureValidation(
            success=completed.returncode == 0 and "error:" not in output.lower(),
            declarations=len(declarations),
            elapsed_seconds=time.perf_counter() - started,
            output=output,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return LeanSignatureValidation(
            success=False,
            declarations=len(declarations),
            elapsed_seconds=time.perf_counter() - started,
            output=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


_LEAN_ERROR_LINE = re.compile(r":(\d+):\d+: error", re.IGNORECASE)


def attribute_lean_errors(output: str, starts: Sequence[int]) -> tuple[set[int], bool]:
    """Map Lean ``file:line:col: error`` lines to the declaration containing them.

    ``starts`` holds the 1-based first line of each declaration, ascending.
    Returns the indexes of declarations with an error and whether some error lies
    before the first declaration (a broken header or helper definition, which
    makes every declaration of the file unusable).
    """

    failed: set[int] = set()
    in_prefix = False
    for match in _LEAN_ERROR_LINE.finditer(output):
        line = int(match.group(1))
        index = -1
        for position, start in enumerate(starts):
            if start <= line:
                index = position
            else:
                break
        if index < 0:
            in_prefix = True
        else:
            failed.add(index)
    return failed, in_prefix


def _validate_own_preamble_signatures(
    problems: Sequence[MiniF2FProblem],
    *,
    timeout_seconds: float,
    workspace: Path | str,
) -> LeanSignatureValidation:
    """Elaborate every target with its own header, one Lean file per distinct header.

    Datasets such as ProofNet# open different namespaces per problem, so the shared
    miniF2F preamble would change what the statements mean.  Problems are grouped
    by the text before the root theorem (header plus helper definitions); each
    group is one file.  A statement that does not elaborate under QEDAI's Lean and
    Mathlib is listed in ``failed_ids`` instead of failing the whole run.
    """

    groups: dict[str, list[MiniF2FProblem]] = {}
    for problem in problems:
        cut = problem.formal_source.find(problem.raw_declaration)
        prefix = problem.formal_source[: max(cut, 0)].rstrip()
        groups.setdefault(prefix, []).append(problem)

    root = Path(workspace).resolve()
    started = time.perf_counter()
    failed_ids: list[str] = []
    notes: list[str] = []
    unattributed = False
    for prefix, members in groups.items():
        lines = prefix.splitlines()
        source_lines = list(lines) + [""]
        starts: list[int] = []
        for problem in members:
            starts.append(len(source_lines) + 1)
            source_lines.extend(f"{problem.raw_declaration} := by\n  sorry".splitlines())
            source_lines.append("")
        source = "\n".join(source_lines) + "\n"
        path: Optional[Path] = None
        try:
            descriptor, filename = tempfile.mkstemp(
                prefix="qedai_signatures_", suffix=".lean", dir=str(root)
            )
            os.close(descriptor)
            path = Path(filename)
            path.write_text(source, encoding="utf-8", newline="\n")
            completed = subprocess.run(
                ["lake", "env", "lean", str(path)],
                cwd=str(root),
                capture_output=True,
                timeout=timeout_seconds,
                check=False,
            )
            output = (completed.stdout + b"\n" + completed.stderr).decode("utf-8", errors="replace")
        except (OSError, subprocess.TimeoutExpired) as exc:
            unattributed = True
            notes.append(f"{type(exc).__name__}: {exc}")
            continue
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
        bad, in_prefix = attribute_lean_errors(output, starts)
        if in_prefix:
            bad = set(range(len(members)))
        failed_ids.extend(members[index].dataset_id for index in sorted(bad))
        if bad or (completed.returncode != 0 and "error:" not in output.lower()):
            notes.append(output[-1500:])
        if completed.returncode != 0 and not bad:
            unattributed = True
    return LeanSignatureValidation(
        success=not unattributed,
        declarations=len(problems),
        elapsed_seconds=time.perf_counter() - started,
        output="\n".join(notes),
        failed_ids=tuple(sorted(set(failed_ids))),
    )
