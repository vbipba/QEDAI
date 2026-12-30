"""Small, dependency-free helpers for Lean source text and Lean output.

Two facts about Lean that several pipeline steps must respect:

* A declaration can be prefixed by commands that belong to it: a docstring,
  attributes, comments, and ``open … in`` / ``set_option … in`` combinators.
  Text inserted between them and the declaration either fails to parse
  (``/-- doc -/`` followed by ``set_option … in`` is a parse error) or takes
  the prefix away from the declaration (a helper lemma placed after
  ``open Classical in`` receives the ``open`` instead of the root theorem).
  Both were checked against Lean 4.30.

* Lean's command line names many errors: ``x.lean:2:13:
  error(lean.unknownIdentifier): …``.  Parsers that look for ``error:`` miss
  those lines, so captured output is normalised to the plain form first.
  The REPL renders its JSON messages in the plain form already.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

_NAMED_SEVERITY = re.compile(
    r"\b(error|warning|info)\((?:[A-Za-z_][A-Za-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*\):"
)
# Lines that modify the declaration that follows them.
_ATTACHED_LINE = re.compile(
    r"^[ \t]*(?:(?:open|set_option|omit|include|variable)\b.*\bin[ \t]*$|@\[.*\][ \t]*$|--.*$)"
)
_IN_COMBINATOR = re.compile(r"^[ \t]*(?:open|set_option|omit|include|variable)\b.*\bin[ \t]*$")


def normalize_diagnostics(output: str) -> str:
    """``error(lean.unknownIdentifier):`` -> ``error:`` (same for warning/info)."""
    return _NAMED_SEVERITY.sub(r"\1:", str(output or ""))


def _block_comment_start(text: str) -> Optional[int]:
    """Start index of the (possibly nested) block comment ending ``text``."""
    depth = 0
    index = len(text) - 2
    while index >= 0:
        pair = text[index:index + 2]
        if pair == "-/":
            depth += 1
            index -= 2
            continue
        if pair == "/-":
            depth -= 1
            if depth == 0:
                return index
            index -= 2
            continue
        index -= 1
    return None


def split_attached_tail(text: str) -> Tuple[str, str]:
    """Split ``text`` before the trailing commands attached to what follows it.

    Returns ``(head, tail)`` with ``head + tail == text``.  ``tail`` holds the
    trailing docstrings, block and line comments, attributes and ``… in``
    combinators; anything new must go into ``head`` or after the declaration.
    """

    source = str(text or "")
    cut = len(source)
    while True:
        segment = source[:cut].rstrip()
        if not segment:
            return "", source
        if segment.endswith("-/"):
            start = _block_comment_start(segment)
            if start is None:
                break
            cut = start
            continue
        line_start = segment.rfind("\n") + 1
        if _ATTACHED_LINE.match(segment[line_start:]):
            cut = line_start
            continue
        attribute_start = _attribute_block_start(segment)
        if attribute_start is not None:
            cut = attribute_start
            continue
        break
    return source[:cut], source[cut:]


def _attribute_block_start(segment: str) -> Optional[int]:
    """Line start of a (possibly multi-line) ``@[...]`` block ending ``segment``.

    Formal Conjectures writes attributes over several lines, for example
    ``@[category research solved, AMS 5 11, formal_proof using lean4 at`` with
    the URL on the next line.  Brackets inside string literals are ignored.
    """

    if not segment.endswith("]"):
        return None
    depth = 0
    in_string = False
    index = len(segment) - 1
    while index >= 0:
        char = segment[index]
        if char == '"' and (index == 0 or segment[index - 1] != "\\"):
            in_string = not in_string
        elif not in_string:
            if char == "]":
                depth += 1
            elif char == "[":
                depth -= 1
                if depth == 0:
                    if index == 0 or segment[index - 1] != "@":
                        return None
                    start = index - 1
                    line_start = segment.rfind("\n", 0, start) + 1
                    return line_start if not segment[line_start:start].strip() else None
        index -= 1
    return None


def strip_comments(text: str) -> str:
    """Remove Lean block comments (nested) and line comments; keep newlines."""
    output = []
    depth = 0
    index = 0
    source = str(text or "")
    while index < len(source):
        pair = source[index:index + 2]
        if depth:
            if pair == "/-":
                depth += 1
                index += 2
            elif pair == "-/":
                depth -= 1
                index += 2
            else:
                if source[index] == "\n":
                    output.append("\n")
                index += 1
            continue
        if pair == "/-":
            depth = 1
            index += 2
            continue
        if pair == "--":
            newline = source.find("\n", index)
            index = len(source) if newline < 0 else newline
            continue
        output.append(source[index])
        index += 1
    return "".join(output)


def detach_declaration_prefix(prelude: str) -> str:
    """The prelude without what belongs to the declaration that followed it.

    Docstrings, comments and attributes of the root theorem are dropped; its
    ``open … in`` / ``set_option … in`` combinators are kept, because the
    statement may need them (``open Classical in`` for decidability).  The
    result can be followed by any command, including ``set_option … in``.
    """

    head, tail = split_attached_tail(prelude)
    combinators = [
        line.strip()
        for line in strip_comments(tail).splitlines()
        if _IN_COMBINATOR.match(line)
    ]
    parts = [head.rstrip(), "\n".join(combinators)]
    return "\n\n".join(part for part in parts if part)
