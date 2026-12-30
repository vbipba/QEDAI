"""Turn files of Lean benchmark repositories into single-target sources.

ProofBench has one target per file.  Lean Eval and Formal Conjectures put
several ``sorry`` targets in one module, and Formal Conjectures uses Lean's
module system (``module``, ``public import``).  For one target the trusted
source is the file up to that target's ``:=`` with

* the module header removed and every ``public``/``meta`` import written as a
  plain ``import`` (the REPL and plain files cannot start with ``module``;
  ``@[expose] public section`` is accepted in a plain file, checked with Lean
  4.30), and the leading licence comment dropped so imports come first;
* every *other* theorem, lemma or example whose proof contains ``sorry``
  removed, together with its docstring and attributes.  Those are other
  benchmark targets: left in, they would make the source contain ``sorry``,
  and a proof could lean on them.  Proved theorems and every definition stay.

Removing declarations can only make a statement fail to elaborate, never make
an invalid proof pass: the result is still checked by Lean, the forbidden-token
guard and ``#print axioms``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .lean_text import split_attached_tail, strip_comments

_IMPORT = re.compile(r"^(?:(?:public|private)[ \t]+)?(?:meta[ \t]+)?import[ \t]+(?:all[ \t]+)?(.+?)[ \t]*$")
# Column-0 lines that continue the previous command rather than start one.
_CONTINUATION = ("|", ")", "]", "}", "-/", "·", "deriving", "where", "with", "termination_by", "decreasing_by", ":=")
_MODIFIERS = r"(?:(?:private|protected|noncomputable|partial|unsafe|nonrec|scoped|local|public|meta)[ \t]+)*"
_DECLARATION = re.compile(
    r"^(?:@\[.*?\][ \t]*)?" + _MODIFIERS + r"(theorem|lemma|example|def|abbrev|instance|structure|class|inductive|opaque|axiom)\b[ \t]*([^\s(:\[{]*)"
)
_IN_COMBINATOR = re.compile(r"^(?:open|set_option|omit|include|variable)\b.*\bin[ \t]*$")
_NAMESPACE = re.compile(r"^namespace[ \t]+(\S+)")
_SECTION = re.compile(r"^(?:@\[[^\]]*\][ \t]*)?(?:(?:public|private|noncomputable)[ \t]+)*section(?:[ \t]+(\S+))?[ \t]*$")
_END = re.compile(r"^end(?:[ \t]+(\S+))?[ \t]*$")
# Proof terms outside the trust boundary.  Theorems that use them are other
# targets (`sorry`) or rely on extra axioms (`native_decide` adds
# Lean.ofReduceBool); either way they leave the preamble.
_SORRY = re.compile(r"\b(?:sorry|admit|native_decide)\b")


_OPENERS = "([{⟨"
_CLOSERS = ")]}⟩"


def _scan_line(line: str, state: Tuple[int, int]) -> Tuple[int, int]:
    """(block-comment depth, bracket depth) after ``line``, given them at its start.

    A line that starts inside a comment or inside an open bracket continues the
    previous command: Formal Conjectures puts the second line of multi-line
    attributes at column 0.
    """
    depth, brackets = state
    index = 0
    in_string = False
    while index < len(line):
        pair = line[index:index + 2]
        if depth:
            if pair == "/-":
                depth += 1
                index += 2
                continue
            if pair == "-/":
                depth -= 1
                index += 2
                continue
            index += 1
            continue
        char = line[index]
        if in_string:
            if char == "\\":
                index += 2
                continue
            if char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
        elif pair == "--":
            return depth, brackets
        elif pair == "/-":
            depth = 1
            index += 2
            continue
        elif char in _OPENERS:
            brackets += 1
        elif char in _CLOSERS:
            brackets = max(0, brackets - 1)
        index += 1
    return depth, brackets


def _comment_depth_after(line: str, depth: int) -> int:
    """Block-comment nesting depth at the end of ``line`` given ``depth`` at its start."""
    return _scan_line(line, (depth, 0))[0]


def sanitize_module_syntax(text: str) -> str:
    """Drop the licence comment and ``module`` header; plain ``import`` lines."""
    source = str(text or "").replace("\r\n", "\n")
    # Leading comments before the header.
    while True:
        stripped = source.lstrip()
        if stripped.startswith("/-"):
            depth = 0
            index = 0
            for index, line in enumerate(stripped.split("\n")):
                depth = _comment_depth_after(line, depth)
                if depth == 0:
                    break
            source = "\n".join(stripped.split("\n")[index + 1:])
            continue
        if stripped.startswith("--"):
            source = stripped.split("\n", 1)[1] if "\n" in stripped else ""
            continue
        source = stripped
        break
    lines = source.split("\n")
    output: List[str] = []
    header = True
    for line in lines:
        if header and line.strip() == "module":
            continue
        match = _IMPORT.match(line) if header else None
        if match:
            output.append(f"import {match.group(1)}")
            continue
        if header and line.strip() and not line.strip().startswith(("--",)):
            header = False
        output.append(line)
    return "\n".join(output)


_COMMAND_WORDS = frozenset("""
theorem lemma def abbrev instance structure class inductive coinductive example axiom opaque
namespace section end open export variable universe set_option attribute notation infix infixl
infixr prefix postfix macro macro_rules syntax elab elab_rules import module public private
protected noncomputable partial unsafe nonrec scoped local meta mutual initialize
builtin_initialize register_option irreducible_def alias add_decl_doc omit include unseal seal
suppress_compilation compile_inductive declare_syntax_cat run_cmd assert_not_exists library_note
""".split())


def _starts_command(line: str) -> bool:
    """Whether a column-0 line begins a command (a statement may continue at column 0)."""
    if line.startswith(("@[", "/-", "--", "#")):
        return True
    match = re.match(r"[A-Za-z_]+", line)
    return bool(match) and match.group(0) in _COMMAND_WORDS


def command_starts(lines: List[str]) -> List[int]:
    """Indices of lines that start a top-level command (column 0, not in a comment)."""
    starts: List[int] = []
    state = (0, 0)
    for index, line in enumerate(lines):
        if state == (0, 0) and line and not line[0].isspace() and _starts_command(line):
            starts.append(index)
        state = _scan_line(line, state)
    return starts


def _strip_prefixes(body: str) -> str:
    """``body`` without leading ``@[…]`` blocks (multi-line) and ``… in`` combinators."""
    text = body.lstrip()
    while text:
        if text.startswith("@["):
            depth = 0
            in_string = False
            end = None
            for position, char in enumerate(text):
                if char == '"' and (position == 0 or text[position - 1] != "\\"):
                    in_string = not in_string
                elif not in_string:
                    if char == "[":
                        depth += 1
                    elif char == "]":
                        depth -= 1
                        if depth == 0:
                            end = position
                            break
            if end is None:
                return ""
            text = text[end + 1:].lstrip()
            continue
        first_line, _, rest = text.partition("\n")
        if _IN_COMBINATOR.match(first_line.strip()):
            text = rest.lstrip()
            continue
        return text
    return ""


def _is_attached_only(chunk: str) -> bool:
    """A chunk that only prefixes the next command: docstring, comment, attribute, `… in`."""
    return not _strip_prefixes(strip_comments(chunk))


def _main_keyword(chunk: str) -> Tuple[str, str]:
    """(keyword, name) of the declaration in ``chunk`` after its prefixes."""
    text = _strip_prefixes(strip_comments(chunk))
    if not text:
        return ("", "")
    match = _DECLARATION.match(text)
    return (match.group(1), match.group(2)) if match else (text.split()[0], "")


def remove_sorry_theorems(prefix: str) -> Tuple[str, List[str]]:
    """Remove theorems/lemmas/examples proved with ``sorry``, ``admit`` or ``native_decide``."""
    lines = prefix.split("\n")
    starts = command_starts(lines)
    if not starts:
        return prefix, []
    if starts[0] != 0:
        starts = [0] + starts
    chunks = ["\n".join(lines[a:b]) for a, b in zip(starts, starts[1:] + [len(lines)])]
    # Attach docstrings, attributes and `… in` combinators to the next command.
    merged: List[str] = []
    pending = ""
    for chunk in chunks:
        if _is_attached_only(chunk):
            pending = f"{pending}\n{chunk}" if pending else chunk
            continue
        merged.append(f"{pending}\n{chunk}" if pending else chunk)
        pending = ""
    kept: List[str] = []
    removed: List[str] = []
    for chunk in merged:
        keyword, name = _main_keyword(chunk)
        if keyword in ("theorem", "lemma", "example") and _SORRY.search(strip_comments(chunk)):
            removed.append(name or keyword)
            continue
        kept.append(chunk)
    if pending:
        kept.append(pending)  # the target's own docstring and attributes
    return "\n".join(kept), removed


@dataclass(frozen=True)
class DeclarationSite:
    full_name: str
    local_name: str
    keyword: str
    offset: int  # character offset of the declaration's first line


def index_declarations(text: str) -> List[DeclarationSite]:
    """Top-level declarations with their fully qualified names (namespace-aware)."""
    lines = str(text or "").replace("\r\n", "\n").split("\n")
    frames: List[Tuple[str, List[str]]] = []
    sites: List[DeclarationSite] = []
    state = (0, 0)
    offset = 0
    for line in lines:
        at_start = state
        state = _scan_line(line, state)
        line_offset = offset
        offset += len(line) + 1
        if at_start != (0, 0) or not line or line[0].isspace():
            continue
        stripped = line.strip()
        match = _NAMESPACE.match(stripped)
        if match:
            frames.append(("namespace", match.group(1).split(".")))
            continue
        match = _SECTION.match(stripped)
        if match:
            frames.append(("section", []))
            continue
        match = _END.match(stripped)
        if match:
            if frames:
                frames.pop()
            continue
        match = _DECLARATION.match(stripped)
        if not match or not match.group(2):
            continue
        local = match.group(2)
        if local.startswith("_root_."):
            full = local[len("_root_."):]
        else:
            namespace = [part for kind, parts in frames for part in parts]
            full = ".".join([*namespace, local])
        sites.append(DeclarationSite(full, local, match.group(1), line_offset))
    return sites


def declaration_docstring(prefix: str) -> str:
    """The ``/-- … -/`` docstring attached to the declaration that follows ``prefix``."""


    _head, tail = split_attached_tail(prefix)
    match = re.search(r"/--(.*?)-/", tail, re.DOTALL)
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else ""


def module_name(relative_path: str) -> str:
    """``FormalConjectures/ErdosProblems/1.lean`` -> ``FormalConjectures.ErdosProblems.«1»``."""
    parts = relative_path.replace("\\", "/").removesuffix(".lean").split("/")
    return ".".join(
        part if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", part) else f"«{part}»"
        for part in parts
    )
