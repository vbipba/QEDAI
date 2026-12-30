"""
Sketch-and-prove: Lean sees a complete proof shape first, the gaps are filled after.

The classic search loop (planner -> PGTM -> DPPS -> convergence) hands Lean a
complete proof only when *every* planner subgoal has been proved, and it learns
that a plan is unsound only after the search budget is spent.  This step turns
the order around:

1. The planner model writes a *sketch*: the root theorem proved from
   intermediate ``have`` steps whose proofs are ``sorry``.
2. Lean compiles the sketch at once.  Every ``sorry`` is instrumented with
   Mathlib's ``extract_goal``, so one Lean call both confirms that the steps
   imply the theorem and returns each gap as a standalone theorem carrying its
   exact context.
3. The whole-proof prover proves each gap as its own small theorem, with its
   usual samples and Lean-error correction rounds.
4. A gap that resists is sketched again (bounded depth).
5. The verified proofs are pasted into the gaps and the complete source goes
   through the strict verifier like every other candidate.

Trust boundary: ``sorry`` exists only in the intermediate sketch checks.  The
sketch is grafted onto the trusted statement with ``assemble_candidate``; the
returned source contains no ``sorry`` and is verified by the caller's strict
verifier (and again by the benchmark runner, with ``#print axioms``).

Input: the root source (ending at ``:= by``), an informal statement, a sketch
generator (planner model), a sketch checker (Lean, ``sorry`` tolerated), a
lemma prover and the strict verifier.
Output: a verified complete Lean source, or failure evidence.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .grounding import NameIndex, name_hints
from .lean_text import detach_declaration_prefix, split_attached_tail, strip_comments
from .whole_proof import (
    CandidateRejected,
    RootTheorem,
    Verifier,
    _find_assignment,
    _last_declaration,
    assemble_candidate,
    extract_candidate,
    format_lean_errors,
    split_root,
)
from ..verifier.lean_verifier import forbidden_trust_tokens

SketchGenerator = Callable[[str], Awaitable[str]]
# ``(returncode, output, timed_out)`` of compiling a source in which ``sorry`` is allowed.
SketchChecker = Callable[[str], Awaitable[Tuple[int, str, bool]]]
# ``prove(lemma_source, time_budget, samples)`` -> an object with ``success``,
# ``proof_source``, ``samples_generated``, ``verification_calls``, ``failure_evidence``.
LemmaProver = Callable[[str, float, int], Awaitable[object]]
# Stage 5 tactic search on one gap the prover left open: (extracted theorem,
# step in words, Lean text before the theorem, seconds) -> the tactic lines of
# a Lean-verified proof, or None.
GapSearcher = Callable[[str, str, str, float], Awaitable[Optional[Sequence[str]]]]

HOLE_NAME = "qedai_hole_"

SKETCH_SYSTEM_PROMPT = (
    "You are an expert in mathematics and in Lean 4 with Mathlib. You plan proofs as "
    "Lean 4 proof sketches that compile."
)

# Stage 2 of the V2 pipeline (docs/ARCHITECTURE_V2.md): the argument is worked
# out in words first; the sketch then follows it step by step.
INFORMAL_PROOF_SYSTEM_PROMPT = (
    "You are a research mathematician. You write complete, rigorous proofs in ordinary "
    "mathematical language."
)

INFORMAL_PROOF_PROMPT = (
    "Prove the following theorem. It is stated in Lean 4 with Mathlib; read the statement, "
    "then write the proof in ordinary mathematical language, not in Lean.\n\n"
    "```lean4\n{statement}```\n"
    "{informal}{library}\n"
    "Requirements:\n"
    "- A complete argument: every case, every inequality and every use of a hypothesis is "
    "justified; nothing is left to the reader.\n"
    "- Number the main steps (Step 1, Step 2, ...). Each step states one precise intermediate "
    "claim, in the variables of the theorem, and proves it.\n"
    "- Name the standard results you use.\n\n"
    "Return only the proof."
)

SKETCH_PROMPT = (
    "Write a proof sketch for the following Lean 4 theorem.\n\n"
    "```lean4\n{statement}```\n"
    "{informal}{library}{proof}\n"
    "Decompose the proof into {min_holes} to {max_holes} intermediate steps. State each step as\n\n"
    "  -- Step k: <the step in words>\n"
    "  have <name> : <precise Lean 4 statement> := by\n"
    "    sorry\n\n"
    "and then derive the goal from the steps with real tactics.\n"
    "Rules:\n"
    "- Each `sorry` is the entire proof of one `have` step. Avoid `sorry` anywhere else.\n"
    "- Each step must be clearly easier than the theorem, and the steps together must imply it.\n"
    "- One comment line `-- Step k: ...` directly above each `have` says what the step claims.\n"
    "- Use only definitions and names that exist in the code above or in Mathlib.\n"
    "- Keep the imports, the definitions and the theorem statement exactly as given.\n"
    "- Lean will compile the sketch: apart from the `sorry` warnings it must have no errors.\n\n"
    "Return the complete Lean 4 code in one ```lean4 block and nothing else."
)

SKETCH_FOLLOWS_PROOF = (
    "\nFollow this informal proof: one `have` step per main step, in the same order, "
    "each stated as the precise Lean 4 claim of that step.\n\nInformal proof:\n\n{proof}\n"
)

# A proof longer than this is cut: the sketch prompt still has to leave room for the reply.
INFORMAL_PROOF_LIMIT = 12000

SKETCH_REVISION_PROMPT = (
    "{first_prompt}\n\nYour previous sketch was:\n\n```lean4\n{previous}```\n\n"
    "It is not usable: {problem}\n\n"
    "Return a corrected sketch as complete Lean 4 code in one ```lean4 block."
)

REFUTED_PROBLEM = (
    "one of its steps is false, so no proof of it exists. The step\n\n"
    "```lean4\n{statement}\n```\n\n"
    "has a counterexample that Lean found:\n\n{counterexample}\n\n"
    "Replace that step by a true statement that still lets the rest of the proof go through."
)


def _add_counts(target: Dict[str, float], counts: Mapping[str, float]) -> None:
    for key, value in counts.items():
        target[key] = target.get(key, 0) + value


# Mirrors PGTM's tactic prior (ParallelGlobalTacticsManager._tactic_prior): a
# model-free reliability of a proof's tactics, read by the Pareto objectives.
_TACTIC_PRIOR = {
    "exact": 0.72, "simp": 0.70, "apply": 0.64, "rw": 0.62,
    "omega": 0.62, "ring": 0.60, "linarith": 0.58, "induction": 0.50,
}
# Body of a gap left open in a prefix the Convergence Matcher checks: Lean
# reports an unsolved goal there, which the matcher accepts; `sorry` it refuses.
OPEN_GAP_BODY = " by\n  skip"


@dataclass
class GapProof:
    """One verified proof of a gap, in the shape the Convergence Matcher and the
    Pareto selector read (``tactics``, ``confidence_score``, ``formal_statement``,
    ``dependencies``, the reliability attributes).  Every gap proof passed Lean, so
    they share one confidence; the objectives (simplicity, tactic reliability,
    diversity) tell them apart."""

    helpers: str                      # helper lemmas, and the verified gap lemma itself when `body` applies it
    body: str                         # what replaces the gap's `sorry`: ` by\n  exact qedai_hole_k h₁ h₂`
    proved_by: str = ""
    script: str = ""                  # the lemma's own proof text (after its `:=`), for the objectives
    lemma_name: str = ""
    formal_statement: str = ""
    natural_language_statement: str = ""
    dependencies: List[int] = field(default_factory=list)
    hypotheses: List[str] = field(default_factory=list)
    verified: bool = True
    confidence_score: float = 1.0
    used_lemma_indices: List[int] = field(default_factory=list)
    repair_distance: float = 0.0
    repeated_error_penalty: float = 0.0
    semantic_faithfulness: float = 0.5
    lemma_relevance: float = 0.5
    repairability: float = 0.5

    @property
    def tactics(self) -> List[str]:
        text = (self.script or self.body).strip()
        if re.match(r"by\b", text):
            text = text[2:]
        return [line.strip() for line in text.splitlines() if line.strip()]

    @property
    def tactic_reliability(self) -> float:
        heads = [line.split()[0] for line in self.tactics if line.split()]
        return sum(_TACTIC_PRIOR.get(head, 0.45) for head in heads) / len(heads) if heads else 0.45

    @property
    def proof_simplicity(self) -> float:
        return 1.0 / (1.0 + len(self.tactics) / 8.0)


@dataclass
class Hole:
    """One ``sorry`` of a sketch and the standalone theorem Lean extracted for it."""

    index: int
    start: int
    end: int
    tactic_position: bool
    statement: str = ""      # "theorem qedai_hole_k ... : goal", without ":="  (s′)
    informal: str = ""       # the step in words, from the sketch's comment      (s)
    helpers: str = ""        # helper lemmas of the verified proof
    body: str = ""           # proof text after ":=" of the verified proof
    proved_by: str = ""      # "prover", "search" (PGTM + DPPS) or "sketch" (nested)
    proofs: List[GapProof] = field(default_factory=list)   # every verified proof, the pasted one first


@dataclass
class Sketch:
    source: str              # trusted statement + the model's sketch body, with ``sorry``
    holes: List[Hole]


@dataclass
class SketchProveResult:
    success: bool
    proof_source: str = ""
    sketches_generated: int = 0
    sketches_valid: int = 0
    sketch_checks: int = 0
    sketch_rejections: Dict[str, int] = field(default_factory=dict)
    holes: int = 0
    holes_proved: int = 0
    lemma_samples: int = 0
    lemma_lean_checks: int = 0
    recursive_sketches: int = 0
    final_checks: int = 0
    refutation_checks: int = 0
    holes_refuted: int = 0           # a counterexample was found (plausible or decide)
    holes_refuted_certified: int = 0  # the negation was proved by `decide` / `norm_num`
    resketches: int = 0               # sketches redone because a step was refuted
    name_hints_given: int = 0
    informal_proofs: int = 0          # proofs in words written before sketching
    steps_described: int = 0          # gaps whose sketch carries the step in words
    holes_searched: int = 0           # gaps sent to the tactic search after the prover failed
    holes_proved_by_search: int = 0   # ... and proved there
    gap_proofs: int = 0               # verified gap proofs collected (several per gap when asked)
    assemblies_built: int = 0         # complete assemblies the Convergence Matcher verified
    assembly_rank: int = 0            # rank of the assembly the final check accepted (1 = first)
    complete_proofs_checked: int = 0  # replies without a gap, sent to the verifier as proofs
    complete_proofs_verified: int = 0 # ... and accepted
    convergence: Dict[str, float] = field(default_factory=dict)   # stage 6 on the gaps: calls, chains, checks, seconds
    pareto: Dict[str, float] = field(default_factory=dict)        # stage 7 on the assemblies: calls, evaluated, frontier
    seconds: float = 0.0
    # The planner's output: one entry per gap of every attempted sketch, with
    # the step in words (s), the Lean statement Lean extracted (s′) and its fate.
    subgoals: List[Dict[str, Any]] = field(default_factory=list)
    # What the refinement loop (stage 9) can start from: a compiled sketch with
    # its proved gaps filled and the open ones left as `sorry`, or an assembled
    # proof Lean rejected.  {"source", "lean_output", "origin": "sketch", "errors"}.
    partial_candidates: List[Dict[str, Any]] = field(default_factory=list)
    failure_evidence: List[str] = field(default_factory=list)
    error_message: Optional[str] = None

    def absorb(self, other: "SketchProveResult") -> None:
        """Add a nested call's counters to this result."""
        self.informal_proofs += other.informal_proofs
        self.steps_described += other.steps_described
        self.holes_searched += other.holes_searched
        self.holes_proved_by_search += other.holes_proved_by_search
        self.gap_proofs += other.gap_proofs
        self.assemblies_built += other.assemblies_built
        self.complete_proofs_checked += other.complete_proofs_checked
        self.complete_proofs_verified += other.complete_proofs_verified
        _add_counts(self.convergence, other.convergence)
        _add_counts(self.pareto, other.pareto)
        self.subgoals.extend(other.subgoals)
        self.partial_candidates.extend(other.partial_candidates)
        self.sketches_generated += other.sketches_generated
        self.sketches_valid += other.sketches_valid
        self.sketch_checks += other.sketch_checks
        for key, value in other.sketch_rejections.items():
            self.sketch_rejections[key] = self.sketch_rejections.get(key, 0) + value
        self.holes += other.holes
        self.holes_proved += other.holes_proved
        self.lemma_samples += other.lemma_samples
        self.lemma_lean_checks += other.lemma_lean_checks
        self.recursive_sketches += other.recursive_sketches
        self.final_checks += other.final_checks
        self.refutation_checks += other.refutation_checks
        self.holes_refuted += other.holes_refuted
        self.holes_refuted_certified += other.holes_refuted_certified
        self.resketches += other.resketches
        self.name_hints_given += other.name_hints_given


# --------------------------------------------------------------------------- text


def find_sorries(source: str) -> List[Tuple[int, int]]:
    """Spans of every ``sorry`` token in executable Lean text (not comments or strings)."""

    spans: List[Tuple[int, int]] = []
    index, depth, length = 0, 0, len(source)
    while index < length:
        pair = source[index:index + 2]
        if depth:
            if pair == "/-":
                depth += 1
                index += 2
            elif pair == "-/":
                depth -= 1
                index += 2
            else:
                index += 1
            continue
        if pair == "/-":
            depth = 1
            index += 2
            continue
        if pair == "--":
            newline = source.find("\n", index)
            index = length if newline < 0 else newline
            continue
        char = source[index]
        if char == '"':
            index += 1
            while index < length and source[index] != '"':
                index += 2 if source[index] == "\\" else 1
            index += 1
            continue
        if source.startswith("sorry", index):
            before = source[index - 1] if index else " "
            after = source[index + 5] if index + 5 < length else " "
            if not (before.isalnum() or before in "_'.") and not (after.isalnum() or after in "_'"):
                spans.append((index, index + 5))
                index += 5
                continue
        index += 1
    return spans


_TACTIC_BEFORE = re.compile(r"(?:\bby|;|<;>|·|=>|\bdo|\bthen|\belse)$")


def _tactic_position(source: str, start: int) -> bool:
    """Whether the ``sorry`` at ``start`` stands where a tactic is expected."""

    before = source[:start].rstrip()
    if before.endswith(":="):
        return False
    if _TACTIC_BEFORE.search(before):
        return True
    line_start = source.rfind("\n", 0, start) + 1
    return not source[line_start:start].strip()  # first token of its line


def locate_holes(source: str, first_index: int = 1) -> List[Hole]:
    """The gaps of a sketch, numbered from ``first_index`` (unique across nested sketches)."""
    return [
        Hole(index, start, end, _tactic_position(source, start))
        for index, (start, end) in enumerate(find_sorries(source), start=first_index)
    ]


_STEP_COMMENT = re.compile(r"^\s*--\s*(?:[Ss]tep\s*\d+\s*[:.)\-–]\s*)?(.*\S)\s*$")
_STEP_HEAD = re.compile(r"\b(?:have|suffices|obtain|show)\b")


def describe_holes(source: str, holes: Sequence[Hole]) -> int:
    """Set each hole's ``informal`` from the comment of its step; returns how many got one.

    The step's comment lines stand directly above its ``have`` (as the prompt
    asks) or, as models also write them, inside the ``by`` block before the
    ``sorry``.  Nothing is inferred: a step without a comment stays blank.
    """

    lines = source.split("\n")
    described = 0
    for hole in holes:
        row = source.count("\n", 0, hole.start)
        head = row
        for candidate in range(row, max(-1, row - 8), -1):
            if candidate < row and "sorry" in lines[candidate]:
                break                      # another step's proof: this sorry owns no `have`
            if _STEP_HEAD.search(lines[candidate]):
                head = candidate
                break
        comments: List[str] = []
        above = head - 1
        while above >= 0:
            match = _STEP_COMMENT.match(lines[above])
            if match is None:
                break
            comments.insert(0, match.group(1).strip())
            above -= 1
        for inner in range(head + 1, row + 1):
            match = _STEP_COMMENT.match(lines[inner])
            if match is not None:
                comments.append(match.group(1).strip())
        hole.informal = " ".join(comments).strip()
        described += int(bool(hole.informal))
    return described


def instrument(source: str, holes: Sequence[Hole]) -> str:
    """The sketch with every hole reporting its goal as a named standalone theorem.

    Replacements stay on one line, so Lean's line numbers still fit the sketch.
    """

    output: List[str] = []
    cursor = 0
    for hole in holes:
        output.append(source[cursor:hole.start])
        probe = f"extract_goal using {HOLE_NAME}{hole.index}; sorry"
        output.append(f"({probe})" if hole.tactic_position else f"(by {probe})")
        cursor = hole.end
    output.append(source[cursor:])
    return "".join(output)


_EXTRACTED_START = re.compile(r"theorem\s+(?:[\w.'«»]*\.)?" + HOLE_NAME + r"(\d+)\b")
_DIAGNOSTIC_LINE = re.compile(r"^\S*?:\d+:\d+:\s*(?:info|warning|error):", re.MULTILINE)
_SORRY_END = re.compile(r":=\s*sorry\s*$")


def parse_extracted(output: str) -> Dict[int, str]:
    """``{hole index: "theorem qedai_hole_k <binders> : <goal>"}`` from Lean's output.

    A message runs to the next message; its statement ends at the *last*
    ``:= sorry``, because the goal itself may contain ``:=`` (a ``let``) or even
    ``sorry`` (a value another gap left open; the caller rejects those).
    """

    text = output or ""
    starts = list(_EXTRACTED_START.finditer(text))
    boundaries = sorted(
        [match.start() for match in starts]
        + [match.start() for match in _DIAGNOSTIC_LINE.finditer(text)]
    )
    statements: Dict[int, str] = {}
    for match in starts:
        end = next((position for position in boundaries if position > match.start()), len(text))
        chunk = text[match.end():end].rstrip()
        tail = _SORRY_END.search(chunk)
        if tail is None:
            continue
        index = int(match.group(1))
        statements.setdefault(index, f"theorem {HOLE_NAME}{index}{chunk[:tail.start()].rstrip()}")
    return statements


def _error_lines(output: str) -> List[str]:
    return [line for line in (output or "").splitlines() if re.search(r"(?:^|:\s)error:", line)]


def _bare_sorry(root: RootTheorem, source: str) -> bool:
    """True when the candidate's whole proof is one ``sorry``: the statement
    handed back, not a decomposition.  Its single gap would be the problem itself."""

    index = source.rfind(root.declaration)
    if index < 0:
        return False
    tail = source[index + len(root.declaration):]
    return re.fullmatch(r"\s*:=\s*(?:by\s+)?sorry\s*", tail) is not None


def lemma_source(root: RootTheorem, statement: str) -> str:
    """A standalone source for one gap: the root's context, then the extracted theorem."""

    # The root's docstring and attributes stay behind; its `open … in` comes
    # along, since the goal may need it (`open Classical in` for decidability).
    return f"{detach_declaration_prefix(root.preamble)}\n\n{statement} := by\n"


# A command at the start of a line ends the proof of the declaration before it.
_NEXT_COMMAND = re.compile(
    r"^(?:(?:private|protected|noncomputable)\s+)*"
    r"(?:theorem|lemma|def|example|abbrev|instance|structure|inductive|class|namespace|section"
    r"|end|open|set_option|variable|universe|attribute|@\[|#|/--|/-!)",
    re.MULTILINE,
)


def split_proof(proof_source: str, context: str, name: str) -> Tuple[str, str]:
    """``(helper lemmas, proof text after ':=')`` of a verified lemma source.

    The proof text stops at the next top-level command: a prover may write
    lemmas, an ``end`` or an ``#eval`` after its theorem, which compile at top
    level but break the ``have`` block the proof is pasted into (job 11912).
    Nothing declared after the theorem can be used by its proof.
    """

    match = _last_declaration(proof_source, name)
    assignment = _find_assignment(proof_source, match.end())
    # What is attached to the lemma (its `open … in`) is not a helper.
    head, _attached = split_attached_tail(proof_source[:match.start()])
    context = context.strip()
    head = head.lstrip()
    # A source that does not start with the given context keeps no helpers:
    # better none than a guess at which commands are helper lemmas.
    helpers = head[len(context):] if context and head.startswith(context) else ""
    body = proof_source[assignment + 2:]
    following = _NEXT_COMMAND.search(body)
    if following is not None:
        body = body[:following.start()]
    return helpers.strip(), body.rstrip()


def lemma_block(proof_source: str, context: str, name: str) -> Tuple[str, str, str]:
    """``(helper lemmas, the verified lemma verbatim, its proof text)`` of a gap's source.

    The lemma keeps what is attached to it (``open … in``) and ends at the next
    top-level command, like ``split_proof``'s body.
    """

    match = _last_declaration(proof_source, name)
    assignment = _find_assignment(proof_source, match.end())
    head, attached = split_attached_tail(proof_source[:match.start()])
    context = context.strip()
    head = head.lstrip()
    helpers = head[len(context):] if context and head.startswith(context) else ""
    following = _NEXT_COMMAND.search(proof_source, assignment)
    end = following.start() if following is not None else len(proof_source)
    lemma = (attached + proof_source[match.start():end]).strip()
    return helpers.strip(), lemma, proof_source[assignment + 2:end].rstrip()


_BINDER_CLOSE = {"(": ")", "{": "}", "[": "]", "⦃": "⦄", "⟨": "⟩"}
_BINDER_NAME = re.compile(r"(?!\d)[^\s()\[\]{}⦃⦄⟨⟩:,«»]+")
_BINDS_IN_TYPE = re.compile(r"(?<![\w.'])(?:let|have)\b")
_STATEMENT_HEAD = re.compile(r"\s*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+\S+")


def _matching_bracket(text: str, index: int) -> int:
    stack: List[str] = []
    for position in range(index, len(text)):
        char = text[position]
        if char in _BINDER_CLOSE:
            stack.append(_BINDER_CLOSE[char])
        elif stack and char == stack[-1]:
            stack.pop()
            if not stack:
                return position
    return -1


def explicit_arguments(statement: str) -> Optional[Tuple[List[str], bool]]:
    """``(names of the explicit binders, whether the type binds with let/have)`` of an
    extracted theorem, or ``None`` when its binders cannot be read.

    ``theorem qedai_hole_3 (n : ℕ) {α : Type} [Fintype α] (h₁ h₂ : P n) : goal`` gives
    ``(["n", "h₁", "h₂"], False)``: implicit and instance binders are left to Lean.
    """

    text = strip_comments(statement)
    head = _STATEMENT_HEAD.match(text)
    if head is None:
        return None
    names: List[str] = []
    index = head.end()
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if char == ":" and text[index:index + 2] != ":=":
            return names, bool(_BINDS_IN_TYPE.search(text[index + 1:]))
        if char not in _BINDER_CLOSE:
            return None
        close = _matching_bracket(text, index)
        if close < 0:
            return None
        if char == "(":
            inner = text[index + 1:close]
            depth = 0
            colon = -1
            for position, inner_char in enumerate(inner):
                if inner_char in _BINDER_CLOSE:
                    depth += 1
                elif inner_char in _BINDER_CLOSE.values():
                    depth -= 1
                elif inner_char == ":" and depth == 0 and inner[position:position + 2] != ":=":
                    colon = position
                    break
            tokens = (inner if colon < 0 else inner[:colon]).split()
            if not tokens or any(not _BINDER_NAME.fullmatch(token) for token in tokens):
                return None
            names.extend(tokens)
        index = close + 1
    return None


def gap_filling(lemma_name: str, statement: str) -> Optional[str]:
    """The text that closes a gap with its verified lemma, or ``None``.

    The lemma's explicit binders are the hypotheses in scope at the gap, under
    the names Lean printed, so ``exact qedai_hole_k h₁ h₂`` closes the gap.  When
    the lemma's type binds a ``let`` (a ``set`` variable of the sketch), the
    hypotheses after it are arrows in the type, so the lemma is applied and the
    arrows are discharged by ``assumption``.
    """

    parsed = explicit_arguments(statement)
    if parsed is None:
        return None
    arguments, binds = parsed
    call = " ".join([lemma_name, *arguments])
    if binds:
        return f" by\n  apply ({call}) <;> assumption"
    return f" by\n  exact {call}"


def _dedent(lines: List[str]) -> List[str]:
    margins = [len(line) - len(line.lstrip()) for line in lines if line.strip()]
    margin = min(margins) if margins else 0
    return [line[margin:] if line.strip() else "" for line in lines]


def _filling(body: str, tactic_position: bool, indent: int) -> str:
    """The text that replaces one ``sorry``: the proof as a parenthesised block."""

    text = body.strip("\n")
    stripped = text.strip()
    if re.match(r"by\b", stripped):
        tactics = stripped[2:]
        lines = tactics.split("\n")
        first = lines[0].strip()
        rest = _dedent(lines[1:])
        tactic_lines = ([first] if first else []) + rest
    else:
        term = _dedent(stripped.split("\n"))
        tactic_lines = ["exact (" + term[0]] + ["  " + line for line in term[1:]]
        tactic_lines[-1] += ")"
    tactic_lines = [line for line in tactic_lines if line.strip()] or ["skip"]
    inner = " " * (indent + 4)
    block = "\n".join(inner + line if line else line for line in tactic_lines)
    closing = " " * (indent + 2) + ")"
    opener = "(" if tactic_position else "(by"
    return f"{opener}\n{block}\n{closing}"


def fill_holes(source: str, holes: Sequence[Hole]) -> str:
    """The sketch with every hole replaced by its verified proof."""

    output: List[str] = []
    cursor = 0
    for hole in holes:
        output.append(source[cursor:hole.start])
        line_start = source.rfind("\n", 0, hole.start) + 1
        line = source[line_start:hole.start]
        indent = len(line) - len(line.lstrip())
        output.append(_filling(hole.body, hole.tactic_position, indent))
        cursor = hole.end
    output.append(source[cursor:])
    return "".join(output)


_STATEMENT_HEAD = re.compile(r"^\s*theorem\s+\S+")
_OPEN_BRACKETS = {"(": ")", "[": "]", "{": "}", "⦃": "⦄", "⟨": "⟩"}
REFUTATION_NAME = "qedai_refutation"
REFUTATION_HEARTBEATS = 100000  # half of Lean's default per declaration
_REFUTATION_AXIOMS = re.compile(
    r"'(?:[^'\s]*\.)?" + REFUTATION_NAME + r"'\s+(?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)"
)


def _canonical_goal(statement: str) -> str:
    """A gap's statement without its theorem name, whitespace collapsed (cache key)."""
    return re.sub(r"\s+", " ", statement.split(None, 2)[-1])


def statement_closure(statement: str) -> str:
    """``theorem n (x : ℕ) (h : P x) : Q x`` -> ``∀ (x : ℕ) (h : P x), Q x``."""

    text = _STATEMENT_HEAD.sub("", statement, count=1).strip()
    stack: List[str] = []
    for index, char in enumerate(text):
        if char in _OPEN_BRACKETS:
            stack.append(_OPEN_BRACKETS[char])
        elif stack and char == stack[-1]:
            stack.pop()
        elif char == ":" and not stack and text[index + 1:index + 2] != "=":
            binders, goal = text[:index].strip(), text[index + 1:].strip()
            return f"∀ {binders}, {goal}" if binders else goal
    return text


def refutation_source(context: str, statement: str) -> str:
    """A source that tests a gap for counterexamples and tries to prove it false.

    ``plausible`` evaluates the statement on random small values (ℕ, ℤ, lists,
    finite types, ...) and reports "Found a counter-example!".  The negation is
    then attempted with ``decide`` / ``norm_num`` as a named theorem followed by
    ``#print axioms``, so a certified refutation is a positive report from Lean
    (axioms without ``sorryAx``), never just the absence of errors.  Checked
    with Lean 4.30 and Mathlib: ``plausible`` finds counterexamples over ℕ,
    ``decide`` proves negations of bounded statements, and on goals over ℝ
    ``plausible`` answers "Failed to create a testable instance" (no verdict).
    Both commands run under a lower heartbeat limit, so a hard statement fails
    inside Lean instead of running into the wall-clock timeout, which costs a
    REPL restart.
    """

    closure = statement_closure(statement)
    limit = f"set_option maxHeartbeats {REFUTATION_HEARTBEATS} in\n"
    return (
        f"{context.rstrip()}\n\n"
        f"{limit}example : {closure} := by\n  plausible\n\n"
        f"{limit}theorem {REFUTATION_NAME} : ¬ ({closure}) := by\n  first | decide | norm_num\n\n"
        f"#print axioms {REFUTATION_NAME}\n"
    )


def read_refutation(output: str) -> Tuple[bool, bool, str]:
    """``(refuted, certified, counterexample text)`` from the refutation check."""

    text = output or ""
    match = _REFUTATION_AXIOMS.search(text)
    certified = bool(match) and "sorryAx" not in (match.group(1) or "")
    tested = "Found a counter-example!" in text
    counterexample = ""
    if tested:
        tail = text.split("Found a counter-example!", 1)[1]
        counterexample = "\n".join(
            line for line in tail.split("-------------------", 1)[0].splitlines() if line.strip()
        )[:800]
    if certified and not counterexample:
        counterexample = "Lean proved the negation of the step (`decide` / `norm_num`)."
    return tested or certified, certified, counterexample


_DOC_OR_ATTRIBUTE = re.compile(r"^\s*(?:/-[-!].*?-/|@\[.*?\])\s*$", re.DOTALL)


def _commands(block: str) -> List[str]:
    """The top-level commands of a helper block; a docstring or attribute stays with
    the declaration it precedes."""

    text = block.strip()
    if not text:
        return []
    starts = [match.start() for match in _NEXT_COMMAND.finditer(text)]
    if not starts or starts[0] != 0:
        starts.insert(0, 0)
    pieces = [text[begin:end].strip() for begin, end in zip(starts, starts[1:] + [len(text)])]
    merged: List[str] = []
    for piece in pieces:
        if merged and _DOC_OR_ATTRIBUTE.match(merged[-1]):
            merged[-1] = f"{merged[-1]}\n{piece}"
        else:
            merged.append(piece)
    return [piece for piece in merged if piece]


def insert_helpers(source: str, root_name: Optional[str], helpers: Sequence[str]) -> str:
    """Put helper lemmas before the root theorem (and before what is attached to it).

    A declaration that several gaps brought along (the same prover helper, or
    one gap lemma reused for two identical gaps) is written once.
    """

    blocks: List[str] = []
    seen: set = set()
    for block in helpers:
        for command in _commands(block):
            key = re.sub(r"\s+", " ", command)
            if key not in seen:
                seen.add(key)
                blocks.append(command)
    if not blocks:
        return source
    match = _last_declaration(source, root_name)
    head, attached = split_attached_tail(source[:match.start()])
    return f"{head.rstrip()}\n\n" + "\n\n".join(blocks) + f"\n\n{attached}{source[match.start():]}"


class SketchAssemblyBuilder:
    """Writes a Lean-checked sketch with chosen gap proofs for the Convergence Matcher.

    ``prefix``: the chosen proofs in their gaps, every other gap left open as an
    unsolved goal (``skip``, never ``sorry``, which the matcher's verifier refuses),
    so Lean accepts the prefix exactly when the chosen proofs fit together and
    with the sketch.  ``complete``: every gap filled.  Helper lemmas of the chosen
    proofs go before the root theorem.
    """

    def __init__(self, root: RootTheorem, sketch: Sketch) -> None:
        self.root = root
        self.sketch = sketch

    def build(self, selection: Mapping[int, int], candidates: Mapping[int, Sequence[Any]]) -> str:
        filled: List[Hole] = []
        helpers: List[str] = []
        for hole in self.sketch.holes:
            choices = candidates.get(hole.index, ())
            index = selection.get(hole.index)
            if index is None or not (0 <= int(index) < len(choices)):
                filled.append(replace(hole, helpers="", body=OPEN_GAP_BODY))
                continue
            proof = choices[int(index)]
            helper, body = str(getattr(proof, "helpers", "") or ""), str(getattr(proof, "body", "") or "")
            filled.append(replace(hole, helpers=helper, body=body))
            helpers.append(helper)
        return insert_helpers(fill_holes(self.sketch.source, filled), self.root.name, helpers)

    def prefix(self, order: Sequence[int], selection: Mapping[int, int], candidates: Mapping[int, Sequence[Any]]) -> str:
        return self.build(selection, candidates)

    def complete(
        self, order: Sequence[int], selection: Mapping[int, int], candidates: Mapping[int, Sequence[Any]]
    ) -> List[str]:
        return [self.build(selection, candidates)]


# --------------------------------------------------------------------------- step


class SketchProver:
    """Sketch a proof, let Lean check the sketch, prove the gaps, verify the whole."""

    def __init__(
        self,
        generate: SketchGenerator,
        check_sketch: SketchChecker,
        prove_lemma: LemmaProver,
        verifier: Verifier,
        *,
        sketch_samples: int = 4,
        sketch_revisions: int = 1,
        max_sketches: int = 2,
        min_holes: int = 1,
        max_holes: int = 8,
        max_depth: int = 1,
        time_budget: float = 1500.0,
        hole_samples: int = 4,
        hole_time_budget: float = 600.0,
        hole_parallelism: int = 3,
        name_index: Optional[NameIndex] = None,
        refute: Optional[SketchChecker] = None,
        resketch_after_refutation: bool = True,
        informal_prover: Optional[SketchGenerator] = None,
        search_gap: Optional[GapSearcher] = None,
        search_time_budget: float = 300.0,
        gap_proofs: int = 1,
        matcher: Any = None,
        selector: Any = None,
        assembly_calls: int = 16,
        assembly_beam: int = 2,
        assembly_chains: int = 3,
        assembly_checks: int = 3,
        assembly_time_budget: float = 240.0,
    ) -> None:
        self.generate = generate
        self.check_sketch = check_sketch
        self.prove_lemma = prove_lemma
        self.verifier = verifier
        # Stage 5: the tactic search (PGTM retrieval, then DPPS) for a gap the
        # prover leaves open, before the gap is sketched again (None: off).
        self.search_gap = search_gap
        self.search_time_budget = float(search_time_budget)
        # Stage 2: a model that writes the proof in words before the sketch
        # (None: sketch straight from the statement, as before).
        self.informal_prover = informal_prover
        # The gap prover may take the step in words (`informal=`); older
        # callables with three positional parameters still work.
        try:
            parameters = inspect.signature(prove_lemma).parameters.values()
        except (TypeError, ValueError):
            parameters = ()
        self._prover_takes_informal = any(
            parameter.name == "informal" or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )
        # ... and may return several verified proofs of a gap (`collect=`).
        self._prover_collects = any(
            parameter.name == "collect" or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )
        # Stages 6 and 7 on the gaps: up to `gap_proofs` verified proofs per gap;
        # the Convergence Matcher (`matcher.match_and_stitch`) assembles their
        # combinations with Lean checking every prefix, and the Pareto selector
        # (`selector.filter_proofs`) orders the complete assemblies for the final
        # check.  matcher None: the first proof of every gap is pasted in.
        self.gap_proofs = max(1, int(gap_proofs))
        self.matcher = matcher
        self.selector = selector
        self.assembly_calls = max(1, int(assembly_calls))
        self.assembly_beam = max(1, int(assembly_beam))
        self.assembly_chains = max(1, int(assembly_chains))
        self.assembly_checks = max(1, int(assembly_checks))
        self.assembly_time_budget = float(assembly_time_budget)
        # Grounding: closest existing names for every unknown identifier in a
        # rejected sketch (None: no hints).
        self.name_index = name_index
        # Refutation: a Lean checker with a short timeout that tests each gap
        # for counterexamples before the prover spends samples on it (None: off).
        self.refute = refute
        self.resketch_after_refutation = bool(resketch_after_refutation)
        self.sketch_samples = max(1, int(sketch_samples))
        self.sketch_revisions = max(0, int(sketch_revisions))
        self.max_sketches = max(1, int(max_sketches))
        self.min_holes = max(1, int(min_holes))
        self.max_holes = max(self.min_holes, int(max_holes))
        self.max_depth = max(0, int(max_depth))
        self.time_budget = float(time_budget)
        self.hole_samples = max(1, int(hole_samples))
        self.hole_time_budget = float(hole_time_budget)
        self.hole_parallelism = max(1, int(hole_parallelism))
        self.logger = logging.getLogger(__name__)
        self._proof_ids = 0
        self._hole_ids = 0

    async def solve(
        self,
        formal_source: str,
        informal: str = "",
        fallback_imports: Sequence[str] = (),
        library: str = "",
    ) -> SketchProveResult:
        started = time.time()
        result = await self._solve(
            formal_source, informal, fallback_imports, started + self.time_budget, depth=0, library=library
        )
        result.seconds = time.time() - started
        return result

    # -- one level -----------------------------------------------------------

    async def _solve(
        self,
        formal_source: str,
        informal: str,
        fallback_imports: Sequence[str],
        deadline: float,
        depth: int,
        library: str = "",
    ) -> SketchProveResult:
        result = SketchProveResult(success=False)
        try:
            root = split_root(formal_source, fallback_imports)
        except ValueError as exc:
            result.error_message = f"Sketch-and-prove skipped: {exc}"
            return result

        min_holes = self.min_holes if depth == 0 else 1
        note = str(informal or "").strip()
        informal_text = f"\nInformal statement: {note}\n" if note else ""
        library_text = f"\n{library.strip()}\n" if library and library.strip() else ""
        proof_text = ""
        if depth == 0:
            proof_text = await self._informal_proof(root, informal_text, library_text, result)
        first_prompt = SKETCH_PROMPT.format(
            statement=root.prompt_statement,
            informal=informal_text,
            library=library_text,
            proof=SKETCH_FOLLOWS_PROOF.format(proof=proof_text) if proof_text else "",
            min_holes=min_holes,
            max_holes=self.max_holes,
        )
        sketches = await self._sketches(root, first_prompt, min_holes, deadline, result, depth=depth)
        if result.success:
            return result   # a reply without gaps was a complete proof, and the verifier accepted it
        if not sketches:
            result.error_message = (
                f"Sketch-and-prove: no sketch compiled ({result.sketches_generated} written, "
                f"{result.sketch_checks} checked by Lean)"
            )
            return result

        proved: Dict[str, List[GapProof]] = {}    # canonical statement -> its verified proofs
        failed: set = set()
        refuted: Dict[str, str] = {}               # canonical statement -> counterexample
        revisions: List[str] = []                  # re-sketch prompts after refutations
        queue = list(sketches[: self.max_sketches])
        resketched = False
        while queue:
            sketch = queue.pop(0)
            if time.time() >= deadline:
                break
            result.holes += len(sketch.holes)
            complete = await self._prove_holes(
                root, sketch, proved, failed, deadline, depth, result, refuted, library
            )
            if not complete:
                filled = [hole for hole in sketch.holes if hole.body]
                if filled and depth == 0:
                    # The best the sketch got: proved steps in place, open steps as `sorry`.
                    open_steps = [hole for hole in sketch.holes if not hole.body]
                    result.partial_candidates.append({
                        "source": insert_helpers(
                            fill_holes(sketch.source, filled), root.name, [hole.helpers for hole in filled]
                        ),
                        "lean_output": "".join(
                            f"error: step left open, no proof found: {hole.statement[:300]}\n" for hole in open_steps
                        ),
                        "origin": "sketch",
                        "errors": len(open_steps),
                    })
                false_step = next(
                    (hole for hole in sketch.holes if _canonical_goal(hole.statement) in refuted), None
                )
                if false_step is not None:
                    revisions.append(SKETCH_REVISION_PROMPT.format(
                        first_prompt=first_prompt,
                        previous=sketch.source.rstrip() + "\n",
                        problem=REFUTED_PROBLEM.format(
                            statement=false_step.statement,
                            counterexample=refuted[_canonical_goal(false_step.statement)],
                        ),
                    ))
                if not queue and revisions and not resketched and self.resketch_after_refutation \
                        and time.time() < deadline:
                    # One more round: the sketches whose steps Lean refuted, with the counterexample.
                    resketched = True
                    result.resketches += len(revisions)
                    queue = (await self._sketches(
                        root, first_prompt, min_holes, deadline, result, prompts=revisions, depth=depth
                    ))[: self.max_sketches]
                    if result.success:
                        return result
                continue
            assemblies = await self._assemblies(root, sketch, deadline, result)
            for rank, source in enumerate(assemblies[: self.assembly_checks], start=1):
                forbidden = forbidden_trust_tokens(source)
                if forbidden:
                    result.failure_evidence.append(
                        "[Sketch:assembly] forbidden construct after filling: " + ", ".join(forbidden)
                    )
                    continue
                result.final_checks += 1
                self._proof_ids += 1
                try:
                    outcome = await self.verifier(900000 + self._proof_ids, source)
                except Exception as exc:  # verifier boundary
                    result.failure_evidence.append(f"[Sketch:assembly] verifier_error: {type(exc).__name__}: {exc}")
                    continue
                if getattr(outcome, "is_valid", False):
                    result.success = True
                    result.proof_source = source
                    result.assembly_rank = rank
                    return result
                lean_output = str(getattr(outcome, "lean_output", "") or "")
                result.failure_evidence.append(
                    "[Sketch:assembly] every gap was proved but the assembled proof failed:\n"
                    + format_lean_errors(source, lean_output)[:1500]
                )
                if depth == 0:
                    result.partial_candidates.append({
                        "source": source, "lean_output": lean_output, "origin": "sketch",
                        "errors": len(_error_lines(lean_output)),
                    })
        if not result.error_message:
            result.error_message = (
                f"Sketch-and-prove: {result.holes_proved} of {result.holes} gaps proved in "
                f"{result.sketches_valid} compiled sketch(es); no complete proof"
            )
        return result

    # -- informal proof ------------------------------------------------------

    async def _informal_proof(
        self, root: RootTheorem, informal_text: str, library_text: str, result: SketchProveResult
    ) -> str:
        """The proof in words (stage 2), or an empty string when there is none."""

        if self.informal_prover is None:
            return ""
        prompt = INFORMAL_PROOF_PROMPT.format(
            statement=root.prompt_statement, informal=informal_text, library=library_text
        )
        try:
            reply = await self.informal_prover(prompt)
        except Exception as exc:  # model client boundary: sketch without it
            result.failure_evidence.append(f"[Sketch:informal] {type(exc).__name__}: {exc}")
            return ""
        text = str(reply or "").strip()
        if not text:
            result.failure_evidence.append("[Sketch:informal] the model returned no proof")
            return ""
        result.informal_proofs += 1
        if len(text) > INFORMAL_PROOF_LIMIT:
            text = text[:INFORMAL_PROOF_LIMIT].rstrip() + "\n[cut]"
        return text

    # -- sketches ------------------------------------------------------------

    async def _sketches(
        self,
        root: RootTheorem,
        first_prompt: str,
        min_holes: int,
        deadline: float,
        result: SketchProveResult,
        prompts: Optional[List[str]] = None,
        depth: int = 0,
    ) -> List[Sketch]:
        """Sketches that Lean accepted, each with its gaps extracted.

        Stops early, with ``result.success`` set, when a reply had no gap and the
        verifier accepted it as a complete proof."""

        valid: List[Sketch] = []
        seen: set = set()
        prompts = list(prompts) if prompts else [first_prompt] * self.sketch_samples
        for _round in range(self.sketch_revisions + 1):
            if not prompts or time.time() >= deadline:
                break
            outcomes = await asyncio.gather(
                *(self._one_sketch(root, prompt, min_holes, seen, result, depth) for prompt in prompts)
            )
            if result.success:
                break
            prompts = []
            for sketch, previous, problem in outcomes:
                if sketch is not None:
                    valid.append(sketch)
                elif previous and problem:
                    prompts.append(
                        SKETCH_REVISION_PROMPT.format(
                            first_prompt=first_prompt, previous=previous.rstrip() + "\n", problem=problem
                        )
                    )
            if len(valid) >= self.max_sketches:
                break
        result.sketches_valid += len(valid)
        # Fewer gaps first: each gap is one more theorem that has to be proved.
        valid.sort(key=lambda sketch: len(sketch.holes))
        return valid

    def _reject(self, result: SketchProveResult, reason: str) -> None:
        result.sketch_rejections[reason] = result.sketch_rejections.get(reason, 0) + 1

    async def _one_sketch(
        self,
        root: RootTheorem,
        prompt: str,
        min_holes: int,
        seen: set,
        result: SketchProveResult,
        depth: int = 0,
    ) -> Tuple[Optional[Sketch], str, str]:
        """``(sketch, source for a revision, what was wrong)``.

        A reply without any ``sorry`` is not a sketch but a proof: it goes to the
        verifier (``_complete_proof``), and on success ``result.success`` is set."""

        try:
            reply = await self.generate(prompt)
        except Exception as exc:  # model client boundary
            self._reject(result, "model_error")
            result.failure_evidence.append(f"[Sketch:model] {type(exc).__name__}: {exc}")
            return None, "", ""
        result.sketches_generated += 1
        try:
            source = assemble_candidate(
                root, extract_candidate(reply, root.name), strict=False, allow_sorry=True
            )
        except CandidateRejected as exc:
            reason = str(exc).split(":", 1)[0]
            self._reject(result, reason)
            return None, "", ""
        if source in seen:
            self._reject(result, "duplicate")
            return None, "", ""
        seen.add(source)
        holes = locate_holes(source, self._hole_ids + 1)
        self._hole_ids += len(holes)
        if not holes:
            return await self._complete_proof(source, min_holes, result, depth)
        if _bare_sorry(root, source):
            self._reject(result, "bare_sorry")
            return None, source, (
                "its whole proof is a single `sorry`; decompose the proof into `have` steps, "
                "each ending in `sorry`."
            )
        if len(holes) < min_holes:
            self._reject(result, "too_few_gaps")
            return None, source, (
                f"it has {len(holes)} `sorry` step(s); decompose the proof into at least {min_holes} "
                "`have` steps, each ending in `sorry`."
            )
        if len(holes) > self.max_holes:
            self._reject(result, "too_many_gaps")
            return None, source, f"it has {len(holes)} `sorry` steps; use at most {self.max_holes}."

        result.sketch_checks += 1
        try:
            returncode, output, timed_out = await self.check_sketch(instrument(source, holes))
        except Exception as exc:  # Lean boundary
            self._reject(result, "check_error")
            result.failure_evidence.append(f"[Sketch:check] {type(exc).__name__}: {exc}")
            return None, "", ""
        if timed_out:
            self._reject(result, "check_timeout")
            return None, "", ""
        errors = _error_lines(output)
        if returncode != 0 or errors:
            self._reject(result, "lean_error")
            evidence = format_lean_errors(source, output)[:1500] or "\n".join(errors[:5])
            result.failure_evidence.append(f"[Sketch:lean] {evidence[:600]}")
            hints = name_hints(output, self.name_index)
            if hints:
                result.name_hints_given += 1
                evidence = f"{evidence}\n\n{hints}"
            return None, source, "Lean reported:\n\n" + evidence
        statements = parse_extracted(output)
        for hole in holes:
            hole.statement = statements.get(hole.index, "")
        if any(not hole.statement for hole in holes):
            self._reject(result, "gap_not_extracted")
            return None, "", ""
        if any(find_sorries(hole.statement) for hole in holes):
            # The goal mentions a value that another gap left open.
            self._reject(result, "gap_depends_on_gap")
            return None, source, (
                "a step depends on a value that is itself `sorry`; use `sorry` only as the proof "
                "of a `have` step whose statement is a proposition, never as a value or definition."
            )
        if any("✝" in hole.statement for hole in holes):
            # Inaccessible names cannot be written back as a theorem statement.
            self._reject(result, "inaccessible_names")
            return None, source, (
                "a step depends on a hypothesis without a name; name every hypothesis "
                "(`intro h`, `rcases … with ⟨x, hx⟩`, `fun x hx => …`)."
            )
        result.steps_described += describe_holes(source, holes)
        return Sketch(source, holes), "", ""

    async def _complete_proof(
        self, source: str, min_holes: int, result: SketchProveResult, depth: int
    ) -> Tuple[None, str, str]:
        """A reply without gaps, checked as a proof by the same verifier as an assembly.

        Before this, such replies were discarded unseen as ``too_few_gaps``
        (238 of 709 sketches in the first Qwen run).  Rejected, the proof comes
        back for one revision with Lean's errors, and at the top level it is
        kept for the refinement loop like a failed assembly."""

        forbidden = forbidden_trust_tokens(source)
        if forbidden:
            self._reject(result, "forbidden")
            return None, "", ""
        result.complete_proofs_checked += 1
        result.final_checks += 1
        self._proof_ids += 1
        try:
            outcome = await self.verifier(900000 + self._proof_ids, source)
        except Exception as exc:  # verifier boundary
            self._reject(result, "check_error")
            result.failure_evidence.append(f"[Sketch:complete] verifier_error: {type(exc).__name__}: {exc}")
            return None, "", ""
        if getattr(outcome, "is_valid", False):
            result.complete_proofs_verified += 1
            result.success = True
            result.proof_source = source
            return None, "", ""
        self._reject(result, "complete_proof_rejected")
        lean_output = str(getattr(outcome, "lean_output", "") or "")
        evidence = format_lean_errors(source, lean_output)[:1500] or "\n".join(_error_lines(lean_output)[:5])
        result.failure_evidence.append(f"[Sketch:complete] Lean rejected the complete proof:\n{evidence[:600]}")
        if depth == 0:
            result.partial_candidates.append({
                "source": source, "lean_output": lean_output, "origin": "sketch",
                "errors": len(_error_lines(lean_output)),
            })
        hints = name_hints(lean_output, self.name_index)
        if hints:
            result.name_hints_given += 1
            evidence = f"{evidence}\n\n{hints}"
        return None, source, (
            "it has no `sorry` step, and Lean rejected it as a complete proof:\n\n" + evidence
            + f"\n\nEither correct the proof, or decompose it into at least {min_holes} `have` "
            "step(s), each ending in `sorry`."
        )

    # -- gaps ----------------------------------------------------------------

    async def _refute_gap(self, root: RootTheorem, hole: Hole, result: SketchProveResult) -> Optional[str]:
        """The counterexample text when Lean shows the gap is false, else ``None``."""

        if self.refute is None:
            return None
        result.refutation_checks += 1
        source = refutation_source(detach_declaration_prefix(root.preamble), hole.statement)
        try:
            _returncode, output, timed_out = await self.refute(source)
        except Exception as exc:  # Lean boundary: no verdict
            result.failure_evidence.append(f"[Sketch:refute] {type(exc).__name__}: {exc}")
            return None
        if timed_out:
            return None
        refuted, certified, counterexample = read_refutation(output)
        if not refuted:
            return None
        result.holes_refuted += 1
        result.holes_refuted_certified += int(certified)
        result.failure_evidence.append(
            f"[Sketch:refuted{' (certified)' if certified else ''}] {hole.statement[:200]}: {counterexample[:300]}"
        )
        return counterexample

    async def _prove_holes(
        self,
        root: RootTheorem,
        sketch: Sketch,
        proved: Dict[str, List[GapProof]],
        failed: set,
        deadline: float,
        depth: int,
        result: SketchProveResult,
        refuted: Optional[Dict[str, str]] = None,
        library: str = "",
    ) -> bool:
        """Prove every gap of ``sketch``; ``True`` when all are proved."""

        context, _attached = split_attached_tail(root.preamble)
        semaphore = asyncio.Semaphore(self.hole_parallelism)
        abandon = asyncio.Event()
        refuted = refuted if refuted is not None else {}

        async def one(hole: Hole) -> bool:
            key = _canonical_goal(hole.statement)
            if key in proved:
                hole.proofs = list(proved[key])
                hole.helpers, hole.body = hole.proofs[0].helpers, hole.proofs[0].body
                hole.proved_by = hole.proofs[0].proved_by
                return True
            if key in failed:
                return False
            async with semaphore:
                if abandon.is_set() or time.time() >= deadline:
                    return False
                counterexample = await self._refute_gap(root, hole, result)
                if counterexample is not None:
                    # A false step has no proof: no prover samples, no nested sketch.
                    refuted[key] = counterexample
                    failed.add(key)
                    abandon.set()
                    return False
                source = lemma_source(root, hole.statement)
                name = f"{HOLE_NAME}{hole.index}"
                budget = max(1.0, min(self.hole_time_budget, deadline - time.time()))
                proof_source = ""
                proofs: List[GapProof] = []
                try:
                    words: Dict[str, Any] = {}
                    if self._prover_takes_informal and hole.informal:
                        words["informal"] = hole.informal
                    if self._prover_collects and self.gap_proofs > 1:
                        words["collect"] = self.gap_proofs   # several verified proofs for stages 6 and 7
                    attempt = await self.prove_lemma(source, budget, self.hole_samples, **words)
                    result.lemma_samples += int(getattr(attempt, "samples_generated", 0) or 0)
                    result.lemma_lean_checks += int(getattr(attempt, "verification_calls", 0) or 0)
                    if getattr(attempt, "success", False):
                        proof_source = str(getattr(attempt, "proof_source", "") or "")
                        hole.proved_by = "prover" if proof_source else ""
                        sources = [proof_source] + [
                            str(item) for item in (getattr(attempt, "verified_sources", None) or ())
                        ]
                        proofs = self._gap_proofs(hole, [item for item in sources if item], "prover", context, name, result)
                        if not proofs:
                            proof_source = ""   # proved, but not in a form the sketch can take
                    else:
                        evidence = list(getattr(attempt, "failure_evidence", None) or [])
                        if evidence:
                            result.failure_evidence.append(
                                f"[Sketch:gap {hole.statement[:160]}] {str(evidence[-1])[:500]}"
                            )
                except Exception as exc:  # prover boundary
                    result.failure_evidence.append(f"[Sketch:gap] prover_error: {type(exc).__name__}: {exc}")
                if not proof_source and self.search_gap is not None and time.time() < deadline \
                        and not abandon.is_set():
                    proof_source = await self._search_hole(root, hole, source, deadline, result)
                if not proof_source and depth < self.max_depth and time.time() < deadline and not abandon.is_set():
                    result.recursive_sketches += 1
                    nested = await self._solve(source, hole.informal, (), deadline, depth + 1, library=library)
                    result.absorb(nested)
                    result.failure_evidence.extend(nested.failure_evidence[-2:])
                    if nested.success:
                        proof_source = nested.proof_source
                        hole.proved_by = "sketch"
                if not proof_source:
                    failed.add(key)
                    abandon.set()   # one unprovable gap sinks this sketch
                    return False
                if not proofs:
                    proofs = self._gap_proofs(hole, [proof_source], hole.proved_by, context, name, result)
                if not proofs:
                    failed.add(key)
                    abandon.set()
                    return False
                hole.proofs = proofs
                hole.helpers, hole.body = proofs[0].helpers, proofs[0].body
                proved[key] = proofs
                result.holes_proved += 1
                result.gap_proofs += len(proofs)
                return True

        outcomes = await asyncio.gather(*(one(hole) for hole in sketch.holes))
        for hole, outcome in zip(sketch.holes, outcomes):
            key = _canonical_goal(hole.statement)
            result.subgoals.append({
                "id": f"{HOLE_NAME}{hole.index}",
                "depth": depth,
                "informal": hole.informal,
                "formal": hole.statement,
                "proved": bool(outcome),
                "proved_by": hole.proved_by if outcome else "",
                "proofs": len(hole.proofs) if outcome else 0,
                "refuted": key in refuted,
                "attempted": key in proved or key in failed,
            })
        return all(outcomes)

    def _gap_proofs(
        self, hole: Hole, sources: Sequence[str], proved_by: str, context: str, name: str, result: SketchProveResult
    ) -> List[GapProof]:
        """A ``GapProof`` for every verified source the sketch can take, duplicates dropped.

        The verified lemma goes into the sketch verbatim, as a helper theorem before
        the root, and the gap is closed by applying it (``gap_filling``); its text is
        never re-indented or cut.  Only when the lemma's binders cannot be read is
        the proof text itself pasted in, as before.
        """

        proofs: List[GapProof] = []
        seen: set = set()
        for source in sources:
            try:
                helpers, lemma, script = lemma_block(source, context, name)
            except ValueError as exc:
                result.failure_evidence.append(f"[Sketch:gap] cannot reuse the proof: {exc}")
                continue
            filling = gap_filling(name, hole.statement)
            if filling is None:
                result.failure_evidence.append(
                    f"[Sketch:gap] binders of {name} not readable; its proof text is pasted in: {hole.statement[:120]}"
                )
                block, body = helpers, script
            else:
                block, body = f"{helpers}\n\n{lemma}".strip(), filling
            if (block, body) in seen:
                continue
            seen.add((block, body))
            proofs.append(GapProof(
                helpers=block, body=body, proved_by=proved_by, script=script, lemma_name=name,
                formal_statement=hole.statement, natural_language_statement=hole.informal,
            ))
        return proofs

    async def _search_hole(
        self, root: RootTheorem, hole: Hole, source: str, deadline: float, result: SketchProveResult
    ) -> str:
        """Stage 5 on one gap: the tactic search's proof as a verified lemma source, or ``""``.

        The search verifies its tactics under its own declaration of the gap; the
        lemma that is pasted into the sketch is checked once more by the verifier,
        exactly as a prover's proof of the same gap would be.
        """

        result.holes_searched += 1
        budget = max(10.0, min(self.search_time_budget, deadline - time.time()))
        context = detach_declaration_prefix(root.preamble)
        try:
            tactics = await self.search_gap(hole.statement, hole.informal, context, budget)
        except Exception as exc:  # search boundary
            result.failure_evidence.append(f"[Sketch:search] {type(exc).__name__}: {exc}")
            return ""
        lines = [part for action in (tactics or ()) for part in str(action).split("\n") if part.strip()]
        if not lines:
            return ""
        candidate = source + "".join(f"  {line.rstrip()}\n" for line in lines)
        forbidden = forbidden_trust_tokens(candidate)
        if forbidden:
            result.failure_evidence.append("[Sketch:search] forbidden construct in the searched proof: " + ", ".join(forbidden))
            return ""
        result.lemma_lean_checks += 1
        self._proof_ids += 1
        try:
            outcome = await self.verifier(800000 + self._proof_ids, candidate)
        except Exception as exc:  # verifier boundary
            result.failure_evidence.append(f"[Sketch:search] verifier_error: {type(exc).__name__}: {exc}")
            return ""
        if not getattr(outcome, "is_valid", False):
            result.failure_evidence.append(
                "[Sketch:search] the searched tactics did not verify as a lemma:\n"
                + format_lean_errors(candidate, str(getattr(outcome, "lean_output", "") or ""))[:800]
            )
            return ""
        result.holes_proved_by_search += 1
        hole.proved_by = "search"
        return candidate

    # -- assembly: stages 6 and 7 on the gaps -------------------------------------

    async def _assemblies(
        self, root: RootTheorem, sketch: Sketch, deadline: float, result: SketchProveResult
    ) -> List[str]:
        """Complete sources for the final check, best first.

        With one proof per gap there is one assembly: the proofs pasted into the
        sketch.  With several, the Convergence Matcher (stage 6) tries their
        combinations gap by gap, Lean checking every prefix, and the Pareto
        selector (stage 7) orders the complete assemblies it verified; the plain
        first-proof assembly comes last, as the fallback.
        """

        candidates: Dict[int, List[GapProof]] = {hole.index: list(hole.proofs) for hole in sketch.holes}
        builder = SketchAssemblyBuilder(root, sketch)
        direct = builder.build({hole.index: 0 for hole in sketch.holes}, candidates)
        if self.matcher is None or all(len(proofs) <= 1 for proofs in candidates.values()):
            return [direct]

        # The sketch's steps are a chain: a later `have` may use every earlier one.
        specs: Dict[int, Dict[str, Any]] = {}
        previous: Optional[int] = None
        per_gap = max(1, int(getattr(self.matcher, "max_candidates_per_subgoal", 4) or 4))
        for hole in sketch.holes:
            dependencies = [previous] if previous is not None else []
            candidates[hole.index] = candidates[hole.index][:per_gap]
            for proof in candidates[hole.index]:
                proof.formal_statement = hole.statement
                proof.natural_language_statement = hole.informal
                proof.dependencies = list(dependencies)
            specs[hole.index] = {
                "formal_statement": hole.statement, "natural_language_statement": hole.informal,
                "dependencies": dependencies, "hypotheses": [],
            }
            previous = hole.index
        imports = re.findall(r"^\s*import\s+(\S+)", root.preamble, re.MULTILINE)
        timeout = max(5.0, min(self.assembly_time_budget, deadline - time.time()))
        started = time.time()
        try:
            convergence = await asyncio.wait_for(
                self.matcher.match_and_stitch(
                    root.prompt_statement, candidates, imports, subgoal_specs=specs, builder=builder,
                    beam_size=self.assembly_beam, max_verification_calls=self.assembly_calls,
                    max_chains_to_generate=self.assembly_chains,
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            _add_counts(result.convergence, {"calls": 1, "timeouts": 1, "seconds": time.time() - started})
            result.failure_evidence.append(f"[Sketch:assembly] the Convergence Matcher ran out of time ({timeout:.0f} s)")
            return [direct]
        except Exception as exc:  # matcher boundary: the plain assembly still gets its check
            _add_counts(result.convergence, {"calls": 1, "errors": 1, "seconds": time.time() - started})
            result.failure_evidence.append(f"[Sketch:assembly] convergence_error: {type(exc).__name__}: {exc}")
            return [direct]
        chains = list(getattr(convergence, "proof_chains", None) or [])
        _add_counts(result.convergence, {
            "calls": 1,
            "chains": len(chains),
            "combinations": int(getattr(convergence, "total_combinations_explored", 0) or 0),
            "prefix_checks": int(getattr(convergence, "prefix_verification_calls", 0) or 0),
            "full_checks": int(getattr(convergence, "full_verification_calls", 0) or 0),
            "pruned": int(getattr(convergence, "pruned_prefixes", 0) or 0),
            "seconds": float(getattr(convergence, "matching_time", 0.0) or 0.0),
        })
        result.assemblies_built += len(chains)
        if not chains:
            why = str(getattr(convergence, "error_message", "") or "") or "; ".join(
                str(item) for item in (getattr(convergence, "structured_failures", None) or [])[-3:]
            )
            result.failure_evidence.append(f"[Sketch:assembly] no combination passed the Convergence Matcher: {why}"[:600])
            return [direct]

        ordered = chains
        if self.selector is not None:
            prepared = getattr(convergence, "prepared_candidates", None) or candidates
            try:
                pareto = self.selector.filter_proofs(chains, prepared)
            except Exception as exc:  # selector boundary: the matcher's order stands
                result.failure_evidence.append(f"[Sketch:assembly] pareto_error: {type(exc).__name__}: {exc}")
                pareto = None
            if pareto is not None:
                _add_counts(result.pareto, {
                    "calls": 1,
                    "evaluated": int(getattr(pareto, "total_candidates_evaluated", 0) or 0),
                    "frontier": len(getattr(pareto, "pareto_optimal_proofs", None) or []),
                    "filtered": int(getattr(pareto, "filtered_count", 0) or 0),
                    "dominated": int(getattr(pareto, "dominated_count", 0) or 0),
                    "hard_rejected": int(getattr(pareto, "hard_rejected_count", 0) or 0),
                    "deduplicated": int(getattr(pareto, "deduplicated_count", 0) or 0),
                    "seconds": float(getattr(pareto, "filtering_time", 0.0) or 0.0),
                })
                by_id = {chain.chain_id: chain for chain in chains}
                chosen = [by_id[chain_id] for chain_id, _metrics in pareto.pareto_optimal_proofs if chain_id in by_id]
                if chosen:
                    ordered = chosen + [chain for chain in chains if chain not in chosen]
        return list(dict.fromkeys([str(chain.complete_proof) for chain in ordered] + [direct]))
