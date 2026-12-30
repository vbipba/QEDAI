"""Benchmark adapters: Lean Eval, ArXivLean and Formal Conjectures as sorry targets.

Each adapter returns ``(targets, skipped)`` in the ProofBench target format, so
the ProofBench runner, its guards (exact statement, unchanged preamble,
``#print axioms``) and its reports apply unchanged.  What a model sees is the
trusted source up to the target's ``:= by`` plus an informal statement; never
a solution field, a proof sketch or another target's proof.

Sources (all public; FormalProofBench is private and cannot be run locally):

* Lean Eval -- https://github.com/leanprover/lean-eval.  Problem manifests in
  ``manifests/problems/<id>.toml``; the named sets in ``manifests/sets``.  Only
  problems with exactly one theorem hole are targets (definition and
  multi-hole problems need a construction, which the pipeline does not do).
  Official scoring runs Lean's comparator in a sandbox; QEDAI checks the same
  statement with the Lean kernel and ``#print axioms`` against the problem's
  ``config.json`` axioms, which is equivalent in what it accepts but is not the
  official harness.
* ArXivLean -- MathArena's datasets on Hugging Face (pinned revisions below).
  03/2026 and 06/2026 state one theorem each; 09/2026 defines
  ``arxivleanConjecture : Prop`` and asks to prove or disprove it, so each
  problem becomes two alternative targets.
* Formal Conjectures -- https://github.com/google-deepmind/formal-conjectures.
  The curated subsets in ``FormalConjectures/Subsets`` (100 problems each)
  select the targets; the problem's category attribute becomes its group.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from .dataset import (
    DEFAULT_PERMITTED_AXIOMS,
    DatasetValidationError,
    ProofBenchProblem,
    load_problems as load_proofbench,
    target_from_source,
)
from .lean_source import (
    declaration_docstring,
    index_declarations,
    module_name,
    sanitize_module_syntax,
)

BENCHMARKS = ("proofbench", "lean-eval", "arxivlean", "formal-conjectures")

ARXIVLEAN_REVISIONS = {
    "0326": "91c29253c8cc3fcb08392ae93210e3b094134639",
    "0626": "1ced46a1d45d57c6de242d51c0baf574b96022ea",
    "0926": "e346a992a3da17797bc2ea616f5fca0e7d61570b",
}
FC_SUBSETS = ("FC100SolvedSet1", "FC100SolvedSet2", "FC100OpenSet1", "FC100OpenSet2")

Targets = Tuple[List[ProofBenchProblem], List[dict]]


# --------------------------------------------------------------------------- Lean Eval
def load_lean_eval(root: Path, subset: str = "v1") -> Targets:
    import tomllib

    manifests = root / "manifests" / "problems"
    if not manifests.is_dir():
        raise DatasetValidationError(f"{root} has no manifests/problems; is it a lean-eval checkout?")
    entries = {
        path.stem: tomllib.loads(path.read_text(encoding="utf-8"))
        for path in sorted(manifests.glob("*.toml"))
    }
    subset = (subset or "v1").strip()
    if subset in ("active", "all"):
        selected = [key for key, item in entries.items() if subset == "all" or item.get("status") == "active"]
    else:
        set_path = root / "manifests" / "sets" / f"{subset}.toml"
        if not set_path.is_file():
            raise DatasetValidationError(f"lean-eval has no problem set {subset!r} (manifests/sets/{subset}.toml)")
        members = tomllib.loads(set_path.read_text(encoding="utf-8")).get("members", [])
        selected = [str(member["problem_id"]) for member in members]

    targets: List[ProofBenchProblem] = []
    skipped: List[dict] = []
    for problem_id in selected:
        entry = entries.get(problem_id)
        if entry is None:
            skipped.append({"problem_id": problem_id, "reason": "listed in the set but has no manifest"})
            continue
        holes = list(entry.get("holes") or [])
        if len(holes) != 1:
            skipped.append({"problem_id": problem_id, "reason": f"{len(holes)} holes (only single-theorem problems are targets)"})
            continue
        relative = str(entry["module"]).replace(".", "/") + ".lean"
        path = root / relative
        if not path.is_file():
            skipped.append({"problem_id": problem_id, "reason": f"module file {relative} not found"})
            continue
        text = sanitize_module_syntax(path.read_text(encoding="utf-8"))
        sites = [site for site in index_declarations(text) if site.local_name == holes[0]]
        if len(sites) != 1:
            skipped.append({"problem_id": problem_id, "reason": f"hole {holes[0]} found {len(sites)} times in {relative}"})
            continue
        site = sites[0]
        if site.keyword not in ("theorem", "lemma"):
            skipped.append({"problem_id": problem_id, "reason": f"hole {holes[0]} is a {site.keyword} (needs a construction)"})
            continue
        axioms = DEFAULT_PERMITTED_AXIOMS
        config = root / "generated" / problem_id / "config.json"
        if config.is_file():
            configured = json.loads(config.read_text(encoding="utf-8")).get("permitted_axioms")
            if configured:
                axioms = tuple(str(item) for item in configured)
        docstring = declaration_docstring(text[: site.offset])
        title = str(entry.get("title") or problem_id)
        try:
            targets.append(target_from_source(
                text,
                holes[0],
                problem_id=problem_id,
                benchmark="lean-eval",
                name=title,
                difficulty=str(entry.get("status") or ""),
                difficulty_group="annals" if "annals" in (entry.get("tags") or []) else "formalization",
                # The title and the statement's docstring; never informal_solution.
                natural_language=f"{title}. {docstring}".strip(),
                module=str(entry["module"]),
                source_path=str(path),
                permitted_axioms=axioms,
                declaration_offset=site.offset,
                remove_other_targets=True,
            ))
        except DatasetValidationError as exc:
            skipped.append({"problem_id": problem_id, "reason": str(exc)})
    return targets, skipped


# --------------------------------------------------------------------------- ArXivLean
def _arxivlean_rows(data_dir: Path, release: str) -> List[dict]:
    path = data_dir / f"arxivlean-{release}.parquet"
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        data_dir.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id=f"MathArena/arxivlean-{release}",
            filename="data/train-00000-of-00001.parquet",
            repo_type="dataset",
            revision=ARXIVLEAN_REVISIONS[release],
        )
        path.write_bytes(Path(downloaded).read_bytes())
    import pyarrow.parquet as parquet

    return parquet.read_table(path).to_pylist()


def load_arxivlean(data_dir: Path, subset: str = "all") -> Targets:
    releases = list(ARXIVLEAN_REVISIONS) if subset in ("", "all") else [item.strip() for item in subset.split(",")]
    unknown = [item for item in releases if item not in ARXIVLEAN_REVISIONS]
    if unknown:
        raise DatasetValidationError(f"unknown ArXivLean release(s) {unknown}; choose from {list(ARXIVLEAN_REVISIONS)}")
    targets: List[ProofBenchProblem] = []
    skipped: List[dict] = []
    for release in releases:
        for row in _arxivlean_rows(data_dir, release):
            index = int(row["problem_idx"])
            base = f"AL{release}-{index:02d}"
            statement = str(row["formal_statement"]).strip()
            if not re.search(r"(?m)^\s*import\s", statement):
                statement = "import Mathlib\n\n" + statement
            informal = str(row.get("problem") or "").strip()
            common = dict(
                benchmark="arxivlean",
                name=str(row.get("title") or base),
                difficulty=f"ArXivLean {release}",
                difficulty_group=f"arxivlean_{release}",
                source_path=f"MathArena/arxivlean-{release}@{ARXIVLEAN_REVISIONS[release][:8]}#{index}",
            )
            try:
                if re.search(r"(?m)^\s*(?:noncomputable\s+)?def\s+arxivleanConjecture\b", statement):
                    for suffix, theorem, claim, lead in (
                        ("prove", "arxivlean_conjecture_holds", "arxivleanConjecture", "Prove the following statement."),
                        ("disprove", "arxivlean_conjecture_fails", "¬ arxivleanConjecture", "Disprove the following statement (prove its negation)."),
                    ):
                        source = f"{statement}\n\ntheorem {theorem} : {claim} := by\n  sorry\n"
                        targets.append(target_from_source(
                            source, theorem, problem_id=f"{base}-{suffix}", group_key=base,
                            natural_language=f"{lead} {informal}", **common,
                        ))
                    continue
                names = re.findall(r"(?m)^\s*(?:theorem|lemma)\s+([^\s(:\[{]+)", statement)
                if len(names) != 1:
                    skipped.append({"problem_id": base, "reason": f"{len(names)} theorems in the statement"})
                    continue
                targets.append(target_from_source(
                    statement, names[0], problem_id=base, natural_language=informal, **common,
                ))
            except DatasetValidationError as exc:
                skipped.append({"problem_id": base, "reason": str(exc)})
    return targets, skipped


# --------------------------------------------------------------------------- Formal Conjectures
_CATEGORY = re.compile(r"category\s+(research\s+(?:open|solved)|[A-Za-z_]+)")


def _subset_names(root: Path, subset: str) -> List[str]:
    path = root / "FormalConjectures" / "Subsets" / f"{subset}.lean"
    if not path.is_file():
        raise DatasetValidationError(f"formal-conjectures has no subset {subset!r}; choose from {FC_SUBSETS}")
    return re.findall(r"decl_name%\s+([^\s,\]]+)", path.read_text(encoding="utf-8"))


def load_formal_conjectures(root: Path, subset: str = "FC100SolvedSet1") -> Targets:
    folder = root / "FormalConjectures"
    if not folder.is_dir():
        raise DatasetValidationError(f"{root} has no FormalConjectures folder; is it a formal-conjectures checkout?")
    names = _subset_names(root, subset or "FC100SolvedSet1")
    wanted = set(names)
    found: dict = {}
    for path in sorted(folder.rglob("*.lean")):
        if "Subsets" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        if not any(name.rsplit(".", 1)[-1] in text for name in wanted):
            continue
        sanitized = sanitize_module_syntax(text)
        for site in index_declarations(sanitized):
            if site.full_name in wanted and site.full_name not in found:
                found[site.full_name] = (path, sanitized, site)

    targets: List[ProofBenchProblem] = []
    skipped: List[dict] = []
    for name in names:
        if name not in found:
            skipped.append({"problem_id": name, "reason": "declaration not found in FormalConjectures/"})
            continue
        path, text, site = found[name]
        if site.keyword not in ("theorem", "lemma"):
            skipped.append({"problem_id": name, "reason": f"{site.keyword}, not a theorem"})
            continue
        prefix = text[: site.offset]
        from backend.src.steps.lean_text import split_attached_tail

        _head, attached = split_attached_tail(prefix)
        match = _CATEGORY.search(attached)
        category = re.sub(r"\s+", " ", match.group(1)) if match else "uncategorised"
        relative = path.relative_to(root).as_posix()
        answer = re.search(r"(?m)^(?:noncomputable\s+)?def\s+(\S+\.answer)\b[^\n]*:=\s*sorry", prefix)
        if answer:
            skipped.append({"problem_id": name, "reason": f"asks for an answer value ({answer.group(1)} := sorry), a construction task"})
            continue
        try:
            targets.append(target_from_source(
                text,
                site.local_name,
                problem_id=name,
                benchmark="formal-conjectures",
                name=name,
                difficulty=category,
                difficulty_group=category.replace(" ", "_"),
                natural_language=declaration_docstring(prefix) or f"Prove {name}.",
                module=module_name(relative),
                source_path=str(path),
                declaration_offset=site.offset,
                remove_other_targets=True,
            ))
        except DatasetValidationError as exc:
            skipped.append({"problem_id": name, "reason": str(exc)})
    return targets, skipped


# --------------------------------------------------------------------------- dispatch
def load_benchmark(
    benchmark: str,
    root: Path,
    subset: str = "",
    data_dir: Optional[Path] = None,
) -> Targets:
    if benchmark == "proofbench":
        return load_proofbench(root)
    if benchmark == "lean-eval":
        return load_lean_eval(root, subset or "v1")
    if benchmark == "arxivlean":
        return load_arxivlean(data_dir or Path("data/benchmark_cache/arxivlean"), subset or "all")
    if benchmark == "formal-conjectures":
        return load_formal_conjectures(root, subset or "FC100SolvedSet1")
    raise ValueError(f"unknown benchmark {benchmark!r}; choose from {BENCHMARKS}")


def olean_path(root: Path, problem: ProofBenchProblem) -> Optional[Path]:
    """Where ``lake build`` puts the target module's .olean, or None if it has none."""
    if not problem.module or not problem.source_path or "@" in problem.source_path:
        return None
    try:
        relative = Path(problem.source_path).resolve().relative_to(root.resolve())
    except ValueError:
        return None
    return root / ".lake" / "build" / "lib" / "lean" / relative.with_suffix(".olean")
