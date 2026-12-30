"""Lean theorem corpus for PGTM premise retrieval.

PGTM retrieves lemma candidates from the ``mathematical_lemmas`` ChromaDB
collection and hands them to DPPS, which turns every identifier-shaped
candidate id into tactics such as ``exact <id>``. An id that is not a real
declaration in the pinned Lean/Mathlib environment therefore costs a Lean call
and returns ``unknown identifier``. Likewise, PGTM promotes any candidate
``source`` that looks like a ``Mathlib.*`` module into an ``import`` line, so a
module that does not exist at the pin breaks the subgoal preflight.

This module keeps both contracts explicit:

* ``premise_usable`` records carry the exact Lean name as their id and the
  pinned Mathlib module as their source. DPPS may use them as tactic premises.
* context-only records (renamed or removed Mathlib names, ProofBench project
  theorems that QEDAI's Lake project does not import, informal sample lemmas)
  carry a ``context:`` / ``informal:`` id and a non-``Mathlib.`` source. They
  are still retrieved and shown to the LLM, but DPPS's identifier filter and
  PGTM's import filter both reject them.

The source extractor is a deliberately small, dependency-free scanner of Lean
4 command syntax. Exact names are established by an optional environment dump
produced by ``scripts/lean/DumpTheorems.lean`` in the pinned Lake workspace.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

DOC_OPEN = ""
DOC_CLOSE = ""

CONTEXT_PREFIX = "context:"
INFORMAL_PREFIX = "informal:"

KIND_MATHLIB = "mathlib"
KIND_GENERATED = "mathlib_generated"
KIND_CONTEXT = "mathlib_context"
KIND_PROJECT = "project"
KIND_INFORMAL = "informal"

# Lean identifiers DPPS accepts as tactic premises (mirrors dpps._ground_actions).
DPPS_PREMISE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*")

_OPENERS = "([{⦃⟨⟦"
_CLOSERS = ")]}⦄⟩⟧"
_SPECIAL_TOKEN = re.compile(r"\"|--|/-|'\"'")
_MODIFIERS = r"(?:(?:private|protected|noncomputable|nonrec|unsafe|partial|public|meta)\s+)*"
_DECL_RE = re.compile(
    rf"(?P<mods>{_MODIFIERS})(?P<kw>theorem|lemma)\s+(?P<name>[^\s:(){{}}\[\]⦃⦄]+)"
)
_NAMESPACE_RE = re.compile(r"namespace\s+(?P<name>\S+)")
_SECTION_RE = re.compile(
    r"(?:(?:public|private|noncomputable|meta)\s+)*section\b(?:[ \t]+(?P<name>[^\s-]\S*))?"
)
_END_RE = re.compile(r"end\b(?:[ \t]+(?P<name>[^\s-]\S*))?")
_MUTUAL_RE = re.compile(r"mutual\b")
_DOC_TOKEN = re.compile(re.escape(DOC_OPEN) + r"(\d+)" + re.escape(DOC_CLOSE))
_WHERE_RE = re.compile(r"where\b")
_INTERNAL_COMPONENT = re.compile(r"^(?:_|match_\d+$|proof_\d+$|eq_\d+$|eq_def$)")
# Boilerplate the elaborator emits on its own: constructor equations for every
# structure and the congruence lemmas simp realizes internally. Valid names,
# but nobody cites them and they would crowd the index.
_GENERATED_NOISE = re.compile(r"^(?:injEq|sizeOf_spec|congr_simp|hcongr_\d+)$")


@dataclass(frozen=True)
class LeanDeclaration:
    """A theorem or lemma declared in Lean source."""

    name: str
    keyword: str
    signature: str
    docstring: str
    module: str
    path: str
    attributes: Tuple[str, ...] = ()
    private: bool = False
    deprecated: bool = False

    @property
    def statement(self) -> str:
        return f"theorem {self.name} {self.signature}".strip()


@dataclass(frozen=True)
class EnvironmentTheorem:
    """A theorem exported by the pinned Lean environment dump."""

    name: str
    module: str
    type: str
    docstring: str = ""


@dataclass
class CorpusRecord:
    """One ChromaDB document for PGTM retrieval."""

    id: str
    lean_name: str
    statement: str
    embedding_text: str
    source: str
    kind: str
    origin: str
    premise_usable: bool
    module: str = ""
    docstring: str = ""
    tags: List[str] = field(default_factory=list)
    complexity: int = 3
    dependencies: List[str] = field(default_factory=list)
    proof: str = ""

    def metadata(self) -> Dict[str, Any]:
        """Flat metadata compatible with LemmaRetriever and ChromaDB."""

        return {
            "statement": self.statement,
            "tags": ",".join(self.tags),
            "complexity": str(self.complexity),
            "source": self.source,
            "dependencies": ",".join(self.dependencies),
            "proof": self.proof,
            "lean_name": self.lean_name,
            "kind": self.kind,
            "origin": self.origin,
            "premise_usable": bool(self.premise_usable),
            "module": self.module,
            "docstring": self.docstring[:600],
        }


@dataclass
class CorpusStatistics:
    """Counts reported by the index builder."""

    counts: Dict[str, int] = field(default_factory=dict)

    def add(self, key: str, amount: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + amount


# ---------------------------------------------------------------------------
# Lean source scanning
# ---------------------------------------------------------------------------


def strip_comments(text: str) -> Tuple[str, List[str]]:
    """Remove Lean comments, replacing doc comments with indexed placeholders.

    Nested block comments, module docs (``/-! ... -/``) and line comments are
    removed. Doc comments (``/-- ... -/``) become ``DOC_OPEN idx DOC_CLOSE`` so
    a declaration can recover the docstring written immediately before it.
    String literals are copied verbatim so ``--`` inside a string survives.
    """

    output: List[str] = []
    docs: List[str] = []
    position = 0
    length = len(text)
    while position < length:
        match = _SPECIAL_TOKEN.search(text, position)
        if match is None:
            output.append(text[position:])
            break
        start = match.start()
        output.append(text[position:start])
        token = match.group(0)
        if token == "'\"'":
            output.append(token)
            position = start + 3
        elif token == '"':
            end = _string_end(text, start)
            if end is None:
                output.append('"')
                position = start + 1
            else:
                output.append(text[start:end])
                position = end
        elif token == "--":
            newline = text.find("\n", start)
            position = length if newline == -1 else newline
        else:
            end = _block_comment_end(text, start)
            is_doc = text.startswith("/--", start) and not text.startswith("/--/", start)
            if is_doc:
                docs.append(_clean_docstring(text[start + 3:max(start + 3, end - 2)]))
                output.append(f"{DOC_OPEN}{len(docs) - 1}{DOC_CLOSE}")
            else:
                output.append(" ")
            position = end
    return "".join(output), docs


def _string_end(text: str, start: int) -> Optional[int]:
    position = start + 1
    length = len(text)
    while position < length:
        char = text[position]
        if char == "\\":
            position += 2
            continue
        if char == '"':
            return position + 1
        position += 1
    return None


def _block_comment_end(text: str, start: int) -> int:
    depth = 1
    position = start + 2
    length = len(text)
    while position < length and depth:
        if text.startswith("/-", position):
            depth += 1
            position += 2
        elif text.startswith("-/", position):
            depth -= 1
            position += 2
        else:
            position += 1
    return position


def _clean_docstring(raw: str) -> str:
    return " ".join(raw.split())


def _attribute_end(text: str, start: int) -> int:
    """Return the index after the ``]`` closing an ``@[`` block at ``start``."""

    depth = 0
    position = start + 1
    length = len(text)
    while position < length:
        char = text[position]
        if char == '"':
            end = _string_end(text, position)
            position = end if end is not None else position + 1
            continue
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return position + 1
        position += 1
    return length


def _skip_whitespace(text: str, position: int) -> int:
    length = len(text)
    while position < length and text[position] in " \t\r\n":
        position += 1
    return position


def _scan_signature(text: str, start: int, limit: int = 4000) -> Tuple[str, int]:
    """Read binders and type up to the top-level ``:=`` or the next command."""

    depth = 0
    position = start
    length = min(len(text), start + limit)
    while position < length:
        char = text[position]
        if char in _OPENERS:
            depth += 1
        elif char in _CLOSERS:
            depth = max(0, depth - 1)
        elif depth == 0:
            if char == ":" and text.startswith(":=", position):
                return text[start:position], position
            if char == "\n":
                following = position + 1
                if following < len(text) and text[following] not in " \t\r\n" + _CLOSERS:
                    return text[start:position], position
                line_start = following
                while line_start < len(text) and text[line_start] in " \t":
                    line_start += 1
                line_end = text.find("\n", line_start)
                line = text[line_start:line_end if line_end != -1 else len(text)]
                if line.startswith("|") and "=>" in line:
                    return text[start:position], position
                if line.startswith(DOC_OPEN):
                    return text[start:position], position
            if char == "w" and _WHERE_RE.match(text, position) and text[position - 1] in " \t\n":
                return text[start:position], position
        position += 1
    return text[start:position], position


def _namespace_prefix(stack: Sequence[Tuple[str, Tuple[str, ...]]]) -> Tuple[str, ...]:
    components: List[str] = []
    for kind, parts in stack:
        if kind == "namespace":
            components.extend(parts)
    return tuple(components)


def _close_scope(stack: List[Tuple[str, Tuple[str, ...]]], name: Optional[str]) -> None:
    if not stack:
        return
    if not name:
        stack.pop()
        return
    remaining = len(name.split("."))
    while remaining > 0 and stack:
        _, parts = stack.pop()
        remaining -= max(1, len(parts))


def module_name_for(relative_path: str) -> str:
    """``Mathlib/Algebra/Group/Basic.lean`` -> ``Mathlib.Algebra.Group.Basic``."""

    value = relative_path.replace("\\", "/")
    if value.endswith(".lean"):
        value = value[:-5]
    return value.strip("/").replace("/", ".")


def extract_declarations(text: str, module: str, path: str = "") -> List[LeanDeclaration]:
    """Extract ``theorem``/``lemma`` declarations from one Lean source file."""

    stripped, docs = strip_comments(text)
    declarations: List[LeanDeclaration] = []
    stack: List[Tuple[str, Tuple[str, ...]]] = []
    pending_doc: Optional[int] = None
    pending_attrs: List[str] = []
    consumed_until = 0
    line_start = 0
    length = len(stripped)

    while line_start < length:
        newline = stripped.find("\n", line_start)
        line_end = length if newline == -1 else newline
        next_line = line_end + 1
        if line_start < consumed_until:
            line_start = next_line
            continue

        position = line_start
        while position < line_end and stripped[position] in " \t\r":
            position += 1
        if position >= line_end:
            line_start = next_line
            continue

        doc_match = _DOC_TOKEN.match(stripped, position)
        if doc_match:
            pending_doc = int(doc_match.group(1))
            pending_attrs = []
            position = doc_match.end()
            while position < line_end and stripped[position] in " \t\r":
                position += 1
            if position >= line_end:
                line_start = next_line
                continue

        attributes: List[str] = []
        while stripped.startswith("@[", position):
            attribute_end = _attribute_end(stripped, position)
            attributes.append(" ".join(stripped[position:attribute_end].split()))
            position = _skip_whitespace(stripped, attribute_end)
        if attributes:
            pending_attrs.extend(attributes)

        declaration = _DECL_RE.match(stripped, position)
        if declaration:
            raw_name = declaration.group("name")
            modifiers = declaration.group("mods").split()
            signature, signature_end = _scan_signature(stripped, declaration.end())
            if raw_name.startswith("_root_."):
                full_name = raw_name[len("_root_."):]
            else:
                full_name = ".".join((*_namespace_prefix(stack), raw_name))
            attrs = tuple(pending_attrs)
            declarations.append(
                LeanDeclaration(
                    name=full_name,
                    keyword=declaration.group("kw"),
                    signature=" ".join(signature.split()),
                    docstring=docs[pending_doc] if pending_doc is not None else "",
                    module=module,
                    path=path,
                    attributes=attrs,
                    private="private" in modifiers,
                    deprecated=any("deprecated" in item for item in attrs),
                )
            )
            consumed_until = signature_end
            pending_doc = None
            pending_attrs = []
            line_start = next_line
            continue

        # Scope commands may carry attributes, e.g. ``@[expose] public section``.
        namespace = _NAMESPACE_RE.match(stripped, position)
        section = None if namespace else _SECTION_RE.match(stripped, position)
        end = None if (namespace or section) else _END_RE.match(stripped, position)
        if namespace:
            stack.append(("namespace", tuple(namespace.group("name").split("."))))
        elif section:
            name = section.group("name")
            stack.append(("section", tuple(name.split(".")) if name else ()))
        elif end:
            _close_scope(stack, end.group("name"))
        elif _MUTUAL_RE.match(stripped, position):
            stack.append(("mutual", ()))
        if namespace or section or end or not attributes:
            pending_doc = None
            pending_attrs = []
        line_start = next_line

    return declarations


def iter_lean_files(root: Path, subdirectories: Sequence[str] = ()) -> Iterator[Path]:
    roots = [root / item for item in subdirectories] if subdirectories else [root]
    for base in roots:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.lean")):
            if ".lake" in path.relative_to(root).parts:
                continue
            yield path


def extract_tree(
    root: Path,
    subdirectories: Sequence[str] = (),
    module_prefix: str = "",
) -> List[LeanDeclaration]:
    """Extract declarations from every ``.lean`` file under ``root``."""

    declarations: List[LeanDeclaration] = []
    for path in iter_lean_files(root, subdirectories):
        relative = path.relative_to(root).as_posix()
        module = module_name_for(relative)
        if module_prefix:
            module = f"{module_prefix}.{module}"
        text = path.read_text(encoding="utf-8", errors="replace")
        declarations.extend(extract_declarations(text, module, relative))
    return declarations


# ---------------------------------------------------------------------------
# Environment dump
# ---------------------------------------------------------------------------


def load_environment_dump(paths: Iterable[Path]) -> Dict[str, EnvironmentTheorem]:
    """Read JSON-lines files written by ``scripts/lean/DumpTheorems.lean``."""

    theorems: Dict[str, EnvironmentTheorem] = {}
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                name = str(raw["name"])
                theorems[name] = EnvironmentTheorem(
                    name=name,
                    module=str(raw.get("module", "")),
                    type=" ".join(str(raw.get("type", "")).split()),
                    docstring=_clean_docstring(str(raw.get("doc", "") or "")),
                )
    return theorems


def is_internal_name(name: str) -> bool:
    return any(_INTERNAL_COMPONENT.match(part) for part in name.split("."))


# ---------------------------------------------------------------------------
# Corpus assembly
# ---------------------------------------------------------------------------


def humanize_name(name: str) -> str:
    words = re.split(r"[._]+", name.replace("'", " prime "))
    return " ".join(word for word in words if word)


def _tags_for_module(module: str, attributes: Sequence[str] = ()) -> List[str]:
    parts = module.split(".")
    tags = [part for part in parts[1:3] if part]
    if any(re.search(r"\bsimp\b", item) for item in attributes):
        tags.append("simp")
    return tags


def _complexity(signature: str) -> int:
    return max(1, min(5, 1 + len(signature) // 120))


def _embedding_text(name: str, docstring: str, statement: str) -> str:
    pieces = [humanize_name(name)]
    if docstring:
        pieces.append(docstring)
    pieces.append(statement)
    return ". ".join(pieces)[:1200]


def _formal_record(
    *,
    record_id: str,
    lean_name: str,
    statement: str,
    docstring: str,
    source: str,
    module: str,
    kind: str,
    origin: str,
    premise_usable: bool,
    attributes: Sequence[str] = (),
    signature: str = "",
) -> CorpusRecord:
    return CorpusRecord(
        id=record_id,
        lean_name=lean_name,
        statement=statement,
        embedding_text=_embedding_text(lean_name, docstring, statement),
        source=source,
        kind=kind,
        origin=origin,
        premise_usable=premise_usable,
        module=module,
        docstring=docstring,
        tags=_tags_for_module(module, attributes),
        complexity=_complexity(signature or statement),
    )


def build_mathlib_records(
    declarations: Sequence[LeanDeclaration],
    origin: str,
    environment: Optional[Mapping[str, EnvironmentTheorem]] = None,
    environment_source_names: Optional[Set[str]] = None,
    assume_compatible: bool = False,
    include_generated: bool = True,
    statistics: Optional[CorpusStatistics] = None,
) -> List[CorpusRecord]:
    """Turn Mathlib source declarations into premise or context records.

    With ``environment`` (the pinned dump), a source name is premise-usable
    only when the pinned environment contains it, and its import source is the
    pinned module. Names missing at the pin become context-only. When
    ``environment_source_names`` (names declared in the pinned source tree) is
    supplied too, environment theorems that no source declares - additive
    twins from ``@[to_additive]``, ``@[simps]`` projections, ``ext_iff`` and
    similar - are added for every module the given source tree also contains.

    Without an environment, ``assume_compatible`` marks source names usable;
    use it only when the source tree is the pinned Mathlib itself.
    """

    stats = statistics if statistics is not None else CorpusStatistics()
    records: List[CorpusRecord] = []
    seen: Set[str] = set()
    source_modules: Set[str] = set()

    for declaration in declarations:
        source_modules.add(declaration.module)
        stats.add("source_declarations")
        if declaration.private:
            stats.add("skipped_private")
            continue
        if declaration.deprecated:
            stats.add("skipped_deprecated")
            continue
        if is_internal_name(declaration.name):
            stats.add("skipped_internal")
            continue
        if declaration.name in seen:
            stats.add("skipped_duplicate")
            continue
        seen.add(declaration.name)

        pinned = environment.get(declaration.name) if environment is not None else None
        usable = pinned is not None if environment is not None else assume_compatible
        if usable:
            module = pinned.module if pinned is not None else declaration.module
            records.append(
                _formal_record(
                    record_id=declaration.name,
                    lean_name=declaration.name,
                    statement=declaration.statement,
                    docstring=declaration.docstring or (pinned.docstring if pinned else ""),
                    source=module,
                    module=module,
                    kind=KIND_MATHLIB,
                    origin=origin,
                    premise_usable=True,
                    attributes=declaration.attributes,
                    signature=declaration.signature,
                )
            )
            stats.add("premise_usable")
        else:
            records.append(
                _formal_record(
                    record_id=f"{CONTEXT_PREFIX}{declaration.name}",
                    lean_name=declaration.name,
                    statement=declaration.statement,
                    docstring=declaration.docstring,
                    source=f"{origin}:{declaration.module}",
                    module=declaration.module,
                    kind=KIND_CONTEXT,
                    origin=origin,
                    premise_usable=False,
                    attributes=declaration.attributes,
                    signature=declaration.signature,
                )
            )
            stats.add("context_only_missing_at_pin" if environment is not None else "context_only_unverified")

    if environment is not None and environment_source_names is not None and include_generated:
        for name in sorted(environment):
            if name in seen or name in environment_source_names:
                continue
            theorem = environment[name]
            if theorem.module not in source_modules or is_internal_name(name):
                continue
            if _GENERATED_NOISE.match(name.rsplit(".", 1)[-1]):
                stats.add("skipped_generated_boilerplate")
                continue
            seen.add(name)
            statement = f"theorem {name} : {theorem.type}"
            records.append(
                _formal_record(
                    record_id=name,
                    lean_name=name,
                    statement=statement,
                    docstring=theorem.docstring,
                    source=theorem.module,
                    module=theorem.module,
                    kind=KIND_GENERATED,
                    origin=f"{origin}+generated",
                    premise_usable=True,
                    signature=theorem.type,
                )
            )
            stats.add("generated_premise_usable")
    return records


def build_project_records(
    declarations: Sequence[LeanDeclaration],
    origin: str,
    exclude_names: Optional[Set[str]] = None,
    statistics: Optional[CorpusStatistics] = None,
) -> List[CorpusRecord]:
    """Project theorems QEDAI cannot import: retrievable context only."""

    stats = statistics if statistics is not None else CorpusStatistics()
    records: List[CorpusRecord] = []
    seen: Set[str] = set()
    excluded = exclude_names or set()
    for declaration in declarations:
        stats.add("project_source_declarations")
        if declaration.private or declaration.deprecated or is_internal_name(declaration.name):
            stats.add("project_skipped")
            continue
        if declaration.name in seen or declaration.name in excluded:
            stats.add("project_skipped_duplicate")
            continue
        seen.add(declaration.name)
        records.append(
            _formal_record(
                record_id=f"{CONTEXT_PREFIX}{origin}:{declaration.name}",
                lean_name=declaration.name,
                statement=declaration.statement,
                docstring=declaration.docstring,
                source=f"{origin}:{declaration.module}",
                module=declaration.module,
                kind=KIND_PROJECT,
                origin=origin,
                premise_usable=False,
                attributes=declaration.attributes,
                signature=declaration.signature,
            )
        )
        stats.add("project_context_only")
    return records


def informal_records(lemmas: Iterable[Any], origin: str = "qedai-samples") -> List[CorpusRecord]:
    """Wrap natural-language sample lemmas as context-only records."""

    records: List[CorpusRecord] = []
    for lemma in lemmas:
        lemma_id = str(getattr(lemma, "id"))
        statement = str(getattr(lemma, "statement"))
        records.append(
            CorpusRecord(
                id=f"{INFORMAL_PREFIX}{lemma_id}",
                lean_name="",
                statement=statement,
                embedding_text=f"{humanize_name(lemma_id)}. {statement}",
                source=str(getattr(lemma, "source", "")),
                kind=KIND_INFORMAL,
                origin=origin,
                premise_usable=False,
                tags=list(getattr(lemma, "tags", []) or []),
                complexity=int(getattr(lemma, "complexity", 3)),
                dependencies=[f"{INFORMAL_PREFIX}{item}" for item in getattr(lemma, "dependencies", []) or []],
                proof=str(getattr(lemma, "proof", "") or ""),
            )
        )
    return records


def validate_records(records: Sequence[CorpusRecord]) -> None:
    """Fail before ingestion if a record would break the DPPS/PGTM contracts."""

    ids: Set[str] = set()
    for record in records:
        if record.id in ids:
            raise ValueError(f"Duplicate corpus id: {record.id}")
        ids.add(record.id)
        identifier_shaped = DPPS_PREMISE_NAME.fullmatch(record.id) is not None
        if record.premise_usable:
            if record.id != record.lean_name:
                raise ValueError(f"Premise record id must equal its Lean name: {record.id}")
        elif identifier_shaped:
            raise ValueError(f"Context-only record would be used as a DPPS premise: {record.id}")
        if not record.premise_usable and (
            record.source == "Mathlib" or record.source.startswith("Mathlib.")
        ):
            raise ValueError(f"Context-only record would add a Mathlib import: {record.id}")


def write_jsonl(records: Iterable[CorpusRecord], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = {
                "id": record.id,
                "embedding_text": record.embedding_text,
                **record.metadata(),
                "tags": record.tags,
                "dependencies": record.dependencies,
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> List[CorpusRecord]:
    records: List[CorpusRecord] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            records.append(
                CorpusRecord(
                    id=raw["id"],
                    lean_name=raw.get("lean_name", ""),
                    statement=raw["statement"],
                    embedding_text=raw.get("embedding_text", raw["statement"]),
                    source=raw.get("source", ""),
                    kind=raw.get("kind", ""),
                    origin=raw.get("origin", ""),
                    premise_usable=bool(raw.get("premise_usable", False)),
                    module=raw.get("module", ""),
                    docstring=raw.get("docstring", ""),
                    tags=list(raw.get("tags", [])),
                    complexity=int(raw.get("complexity", 3)),
                    dependencies=list(raw.get("dependencies", [])),
                    proof=raw.get("proof", ""),
                )
            )
    return records


def ingest_records(
    collection: Any,
    embed: Any,
    records: Sequence[CorpusRecord],
    batch_size: int = 2048,
    progress: Optional[Any] = None,
) -> int:
    """Upsert records into a ChromaDB collection.

    ``embed`` maps a list of texts to a list of vectors. Upsert keeps a rebuild
    idempotent: re-running the builder replaces records with the same id.
    """

    total = 0
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        vectors = embed([record.embedding_text for record in batch])
        collection.upsert(
            ids=[record.id for record in batch],
            embeddings=[list(map(float, vector)) for vector in vectors],
            documents=[record.statement for record in batch],
            metadatas=[record.metadata() for record in batch],
        )
        total += len(batch)
        if progress is not None:
            progress(total, len(records))
    return total
