"""Grounding: tie what a model writes to names that exist.

Most sketches Lean rejected on ProofBench used names the model invented
(job 11912).  Two remedies, both cheap and both outside the trust boundary
(they only change prompts; Lean still checks everything):

* ``library_context`` lists the declarations of the *project* modules the
  problem imports (for ProofBench the visible statement library
  ``ProofBench/Mathlib_Problems``), ranked by overlap with the statement, so
  the model sees the exact names it may use.  Mathlib is not listed: it is too
  large, and models know most of it.
* ``NameIndex`` holds every declaration name of the project environment
  (built once per project by ``scripts/build_name_index.py``).  When Lean
  reports an unknown identifier, ``name_hints`` adds the closest existing
  names to the revision prompt ("`Finset.card_le_of_subset` does not exist;
  closest: `Finset.card_le_card`, ...").
"""

from __future__ import annotations

import difflib
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .lean_source import _scan_line, index_declarations, sanitize_module_syntax
from .lean_text import strip_comments

# Lean <= 4.2x: unknown identifier 'foo'' (a name may end in primes); newer: `foo'`.
_UNKNOWN = re.compile(
    r"[Uu]nknown (?:identifier|constant)\s*(?:'(\S+)'(?=\s|$)|`([^`\s]+)`|‘([^’\s]+)’)",
    re.MULTILINE,
)
# Field notation on a value whose type has no such field: `s.filter p` where `s`
# is a function gives "Invalid field `filter`: The environment does not contain
# `Function.filter`" (Lean 4.3x; older: "invalid field 'filter', the environment
# does not contain 'Function.filter'").  The qualified name is what the index can
# correct (job 12959: 10 of 92 sketch errors on ProofBench).
_INVALID_FIELD = re.compile(
    r"[Ii]nvalid field\s*(?:'[^']*'|`[^`]*`)[,:]\s*[Tt]he environment does not contain\s*(?:'([^'\s]+)'|`([^`\s]+)`)",
    re.MULTILINE,
)
_PRIVATE = re.compile(r"^(?:@\[[^\]]*\]\s*)*private\b")
_IMPORT = re.compile(r"^\s*import\s+(\S+)", re.MULTILINE)
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9']*")
_SIGNATURE_KEYWORDS = ("theorem", "lemma", "def", "abbrev", "structure", "class", "inductive", "instance")


# --------------------------------------------------------------------------- names


class NameIndex:
    """All declaration names of a Lean environment, with fuzzy lookup."""

    def __init__(self, names: Iterable[str]) -> None:
        self.names: List[str] = sorted({name.strip() for name in names if name.strip()})
        self._set = set(self.names)
        self._by_last: Dict[str, List[str]] = {}
        for name in self.names:
            self._by_last.setdefault(name.rsplit(".", 1)[-1].lower(), []).append(name)

    @classmethod
    def load(cls, path: str | Path) -> "NameIndex":
        return _load_index(str(Path(path).resolve()))

    def __contains__(self, name: str) -> bool:
        return name in self._set

    def __len__(self) -> int:
        return len(self.names)

    def suggest(self, unknown: str, limit: int = 5) -> List[str]:
        """Existing names closest to ``unknown`` (same last component first)."""
        unknown = unknown.strip().lstrip("@")
        if not unknown or unknown in self._set:
            return []
        namespace, _, last = unknown.rpartition(".")
        # Primes are the commonest slip (`foo'` for `foo` and back).
        variants = [variant for variant in (unknown.rstrip("'"), unknown + "'") if variant != unknown and variant in self._set]
        exact_last = variants + [
            name for name in self._by_last.get(last.lower(), []) + self._by_last.get(last.lower().rstrip("'"), [])
            if name != unknown
        ]
        tokens = [token.strip("'") for token in re.split(r"[_.]", last.lower()) if len(token.strip("'")) > 2]
        pool: List[str] = []
        if tokens:
            anchor = max(tokens, key=len)
            pool = [
                name for name in self.names
                if anchor in name.rsplit(".", 1)[-1].lower()
                and (not namespace or name.startswith(namespace.split(".")[0]))
            ][:4000]
        scored = sorted(
            ((difflib.SequenceMatcher(None, unknown.lower(), name.lower()).ratio(), name) for name in pool),
            reverse=True,
        )
        output: List[str] = []
        for name in exact_last + [name for score, name in scored if score >= 0.55]:
            if name not in output:
                output.append(name)
            if len(output) >= limit:
                break
        return output


@lru_cache(maxsize=4)
def _load_index(path: str) -> NameIndex:
    return NameIndex(Path(path).read_text(encoding="utf-8").splitlines())


def unknown_identifiers(lean_output: str) -> List[str]:
    """Names Lean could not find, in order of first mention: unknown identifiers
    and constants, and the qualified name behind an invalid field notation."""
    text = lean_output or ""
    found = sorted(
        [(match.start(), "".join(match.groups(""))) for match in _UNKNOWN.finditer(text)]
        + [(match.start(), "".join(match.groups(""))) for match in _INVALID_FIELD.finditer(text)]
    )
    return list(dict.fromkeys(name for _position, name in found if name))


def name_hints(lean_output: str, index: Optional[NameIndex], limit: int = 6) -> str:
    """A short note for a revision prompt, or ``""`` when nothing applies."""
    if index is None:
        return ""
    lines: List[str] = []
    for name in unknown_identifiers(lean_output)[:limit]:
        if "." not in name and name[:1].islower() and len(name) <= 3:
            continue  # local variable names such as `h` or `x2`: no library name will help
        suggestions = index.suggest(name)
        if suggestions:
            lines.append(f"- `{name}` does not exist. Closest existing names: " + ", ".join(f"`{s}`" for s in suggestions))
        else:
            lines.append(f"- `{name}` does not exist, and nothing with a similar name does; prove it or avoid it.")
    if not lines:
        return ""
    return "These names are not in the environment:\n" + "\n".join(lines)


# --------------------------------------------------------------------------- library


def _module_file(project: Path, module: str) -> Optional[Path]:
    parts = [part.strip("«»") for part in module.split(".")]
    candidate = project.joinpath(*parts).with_suffix(".lean")
    return candidate if candidate.is_file() else None


def _signature(text: str, offset: int) -> str:
    """The declaration starting at ``offset`` up to its ``:=`` or ``where``, one line."""
    lines = text[offset:].split("\n")
    collected: List[str] = []
    state: Tuple[int, int] = (0, 0)
    for number, line in enumerate(lines):
        if number and state == (0, 0) and line and not line[0].isspace():
            break  # the next command
        collected.append(line)
        state = _scan_line(line, state)
        if len(collected) > 12:
            break
    signature = re.sub(r"\s+", " ", strip_comments("\n".join(collected))).strip()
    for marker in (" := ", " :=", " where", " | "):
        position = signature.find(marker)
        if position > 0:
            signature = signature[:position]
    return signature[:240]


def _tokens(text: str) -> set:
    return {token.lower() for token in _TOKEN.findall(text) if len(token) > 2}


def library_context(
    formal_source: str,
    project_root: str | Path,
    *,
    limit: int = 40,
    depth: int = 2,
    exclude_prefixes: Sequence[str] = ("Mathlib", "Init", "Lean", "Std", "Batteries", "Aesop", "Qq", "Plausible"),
) -> str:
    """Declarations of the project modules ``formal_source`` imports, for a prompt.

    Only modules that exist as files under ``project_root`` are read (Mathlib
    and other packages are skipped), following their own project imports up to
    ``depth`` levels.  Returns ``""`` when the problem imports nothing local.
    """

    project = Path(project_root)
    seen: set = set()
    frontier = [module for module in _IMPORT.findall(formal_source)]
    declarations: List[Tuple[str, str, str]] = []  # (full name, keyword, signature)
    for _level in range(depth + 1):
        next_frontier: List[str] = []
        for module in frontier:
            if module in seen or module.split(".")[0] in exclude_prefixes:
                continue
            seen.add(module)
            path = _module_file(project, module)
            if path is None:
                continue
            text = sanitize_module_syntax(path.read_text(encoding="utf-8"))
            next_frontier.extend(_IMPORT.findall(text))
            for site in index_declarations(text):
                if site.keyword in _SIGNATURE_KEYWORDS and not site.local_name.startswith("_"):
                    signature = _signature(text, site.offset)
                    if not _PRIVATE.match(signature):  # not usable from another file
                        declarations.append((site.full_name, site.keyword, signature))
        frontier = next_frontier
    if not declarations:
        return ""
    statement_tokens = _tokens(strip_comments(formal_source))

    def score(item: Tuple[str, str, str]) -> Tuple[int, int]:
        name, keyword, signature = item
        mentioned = int(name.rsplit(".", 1)[-1] in formal_source)
        return (mentioned, len(_tokens(signature) & statement_tokens))

    ranked = sorted(dict.fromkeys(declarations), key=score, reverse=True)[:limit]
    lines = [f"- `{name}` ({keyword}): {signature}" for name, keyword, signature in ranked]
    return (
        "Declarations from the project files this theorem imports (use these exact names; "
        "everything else must come from Mathlib):\n" + "\n".join(lines)
    )
