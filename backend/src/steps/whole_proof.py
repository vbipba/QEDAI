"""
Whole-Proof Prover Step

Runs a specialised whole-proof model (Goedel-Prover-V2) on the root theorem
before the planner / PGTM / DPPS search. The model reasons at length and then
writes a complete proof, so it gets its own client, prompt format, token limit
and output parsing instead of the shared 4000-token tactic interface.

Trust boundary: the model's output is never compiled as written. Only its
proof body (and helper lemmas, if any) is taken; the theorem statement and the
preamble always come from the trusted root source. Every assembled candidate
then goes through the same Lean verification as the rest of the pipeline.

Input: the root Lean source (preamble + theorem ending at its proof entry)
Output: a verified complete Lean source, or failure evidence
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from ..utils.llm_usage import LLMUsageTracker
from ..utils.model_text import ModelText, cut_off_note, reply_text
from ..verifier.lean_verifier import _lean_code_only, forbidden_trust_tokens
from .lean_text import normalize_diagnostics, split_attached_tail


# Prompt wording follows the Goedel-Prover-V2 model card and its reference
# pipeline (src/utils.py in Goedel-LM/Goedel-Prover-V2). The model was trained
# on exactly this text, so do not reword it.
FIRST_ROUND_PROMPT = (
    "Complete the following Lean 4 code:\n\n```lean4\n{statement}```\n\n"
    "Before producing the Lean 4 code to formally prove the given theorem, "
    "provide a detailed proof plan outlining the main proof steps and strategies.\n"
    "The plan should highlight key ideas, intermediate lemmas, and proof "
    "structures that will guide the construction of the final formal proof."
)
REVISION_PROMPT = (
    "The proof (Round {previous_round}) is not correct. Following is the "
    "compilation error message, where we use <error></error> to signal the "
    "position of the error.\n\n{errors}\n\n"
    "Before producing the Lean 4 code to formally prove the given theorem, "
    "provide a detailed analysis of the error message."
)

# Kimina-Prover, from the AI-MO/Kimina-Prover-72B model card (MIT).  The card
# appends the informal problem directly after "# Problem:" and closes the
# formal statement at ":= by".  Corrections follow the Kimina demo
# (kimina_prover_demo/error_fix.py): the formatted Lean errors alone, as a
# user turn, at most three of them (see format_lean_errors_kimina).
KIMINA_SYSTEM_PROMPT = "You are an expert in mathematics and proving theorems in Lean 4."
KIMINA_FIRST_ROUND_PROMPT = (
    "Think about and solve the following problem step by step in Lean 4."
    "\n# Problem:{informal}"
    "\n# Formal statement:\n```lean4\n{statement}\n```\n"
)

# General chat models (GLM, Qwen, ...) have no published prover format, so the
# instruction is spelled out: same statement, one final code block, and the
# constructs the verifier refuses.  Corrections use Goedel's error layout.
GENERIC_SYSTEM_PROMPT = (
    "You are an expert in mathematics and in proving theorems with Lean 4 and Mathlib."
)
GENERIC_FIRST_ROUND_PROMPT = (
    "Prove the following theorem in Lean 4 with Mathlib.\n\n"
    "Informal statement: {informal}\n\n"
    "```lean4\n{statement}```\n\n"
    "Replace `sorry` with a complete proof. Keep the imports, the definitions and the "
    "theorem statement exactly as given. Do not use sorry, admit, axiom, unsafe, "
    "native_decide or stop. Think it through first, then end your answer with the "
    "complete Lean 4 code, theorem statement included, in a single ```lean4 code block."
)
GENERIC_REVISION_PROMPT = (
    "The proof (Round {previous_round}) does not compile. These are Lean's errors; "
    "<error></error> marks the failing position.\n\n{errors}\n\n"
    "Analyse the errors, then give the corrected complete Lean 4 code in a single "
    "```lean4 code block."
)


@dataclass(frozen=True)
class PromptProfile:
    """How one prover family is prompted, corrected and given its statement."""

    name: str
    system: str
    first_round: str            # fields: statement, informal
    revision: Optional[str]     # fields: previous_round, errors; None = errors alone
    error_format: str           # "goedel" | "kimina"
    statement_form: str         # "sorry" (`:= by\n  sorry`) | "by" (`:= by`)


GOEDEL_PROFILE = PromptProfile(
    "goedel", "", FIRST_ROUND_PROMPT, REVISION_PROMPT, "goedel", "sorry"
)
KIMINA_PROFILE = PromptProfile(
    "kimina", KIMINA_SYSTEM_PROMPT, KIMINA_FIRST_ROUND_PROMPT, None, "kimina", "by"
)
GENERIC_PROFILE = PromptProfile(
    "generic", GENERIC_SYSTEM_PROMPT, GENERIC_FIRST_ROUND_PROMPT, GENERIC_REVISION_PROMPT,
    "goedel", "sorry",
)
PROMPT_PROFILES = {
    profile.name: profile for profile in (GOEDEL_PROFILE, KIMINA_PROFILE, GENERIC_PROFILE)
}
# Model-name fragments of general chat models that get the generic profile.
_GENERIC_MODEL_HINTS = ("glm", "qwen", "gpt", "claude", "gemini", "llama", "mistral")


def resolve_prompt_profile(model_name: str, explicit: str = "") -> PromptProfile:
    """Explicit ``QEDAI_PROVER_PROMPT_PROFILE`` first, then the model name."""
    key = str(explicit or "").strip().lower()
    if key:
        if key not in PROMPT_PROFILES:
            raise ValueError(
                f"Unknown prover prompt profile {explicit!r}; choose one of {sorted(PROMPT_PROFILES)}"
            )
        return PROMPT_PROFILES[key]
    name = str(model_name or "").lower()
    if "kimina" in name:
        return KIMINA_PROFILE
    if "prover" not in name and any(hint in name for hint in _GENERIC_MODEL_HINTS):
        return GENERIC_PROFILE
    return GOEDEL_PROFILE


MAX_ERRORS_IN_FEEDBACK = 8
KIMINA_MAX_ERRORS = 3
_CHARS_PER_TOKEN = 3.0  # deliberately low: Lean unicode tokenises poorly
_MIN_REVISION_TOKENS = 2048

_ROOT_DECLARATION = re.compile(
    r"(?m)^[ \t]*(?:@\[[^\n]*\][ \t]*)*"
    r"(?:(?:private|protected|noncomputable)[ \t]+)*"
    r"(?:(?:theorem|lemma)[ \t]+(?P<name>[^\s(:\[{]+)|example\b)"
)
_CODE_BLOCK = re.compile(r"```lean4?[ \t]*\r?\n(.*?)```", re.DOTALL)
# Non-greedy path match: Windows paths carry a drive-letter colon.
_DIAGNOSTIC = re.compile(r"^.*?\.lean:(\d+):(\d+): error:[ \t]*(.*)$")
_ANY_DIAGNOSTIC = re.compile(r"^.*?\.lean:\d+:\d+: (?:error|warning|info):")
# Lines the model may repeat ahead of its proof; dropping them cannot make an
# invalid proof pass, it can only make a candidate fail to compile.
_DROPPED_PRELUDE = re.compile(r"^(?:import|open|set_option)\b")
_HELPER_START = re.compile(r"^(?:private[ \t]+)?(?:theorem|lemma)\b")


class CandidateRejected(ValueError):
    """A model output that cannot be turned into a trusted Lean source."""


@dataclass(frozen=True)
class RootTheorem:
    """The trusted root source, split at the theorem's proof assignment."""

    preamble: str
    declaration: str  # from the theorem keyword up to, excluding, ``:=``
    name: Optional[str]

    @property
    def canonical(self) -> str:
        return _canonical(self.declaration)

    @property
    def prompt_statement(self) -> str:
        parts = [self.preamble.strip(), f"{self.declaration} := by\n  sorry"]
        return "\n\n".join(part for part in parts if part) + "\n"

    @property
    def entry_statement(self) -> str:
        """The statement ending at its open proof entry, as Kimina is prompted."""
        parts = [self.preamble.strip(), f"{self.declaration} := by"]
        return "\n\n".join(part for part in parts if part)


@dataclass
class WholeProofAttempt:
    round_index: int
    sample_index: int
    raw_output: str = ""
    source: str = ""
    verified: bool = False
    error: str = ""
    lean_output: str = ""     # Lean's raw messages for a checked, rejected source
    messages: List[Tuple[str, str]] = field(default_factory=list)
    truncated: bool = False   # the provider cut the reply off at the token limit
    output_tokens: int = 0


@dataclass
class WholeProofResult:
    success: bool
    proof_source: str = ""
    samples_generated: int = 0
    verification_calls: int = 0
    rejected_candidates: int = 0
    # Replies the provider cut off at the token limit (a reasoning model that
    # spent the budget thinking); these are not refusals by the statement guard.
    truncated_replies: int = 0
    revision_rounds: int = 0
    verification_time: float = 0.0
    seconds: float = 0.0
    failure_evidence: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    # The rejected sources closest to compiling (fewest Lean errors), for the
    # refinement loop: {"source", "lean_output", "origin": "prover", "errors"}.
    failed_candidates: List[Dict[str, Any]] = field(default_factory=list)
    # Every source Lean accepted in the winning round, ``proof_source`` first.
    # More than one only when the caller asked for several (``collect``).
    verified_sources: List[str] = field(default_factory=list)


FAILED_CANDIDATES_KEPT = 3
_ERROR_LINE = re.compile(r"^\S*?:\d+:\d+:\s*error:", re.MULTILINE)


def _canonical(declaration: str) -> str:
    return re.sub(r"\s+", " ", _strip_comments(declaration)).strip()


def _strip_comments(source: str) -> str:
    output: List[str] = []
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
            index = len(source) if newline < 0 else newline
            continue
        if pair == "/-":
            block_depth = 1
            output.append(" ")
            index += 2
            continue
        output.append(source[index])
        index += 1
    return "".join(output)


_LET_LIKE = re.compile(r"(?:let|have)\b")


def _find_assignment(source: str, start: int) -> int:
    """Index of the ``:=`` that opens the proof of the declaration at ``start``.

    Brackets, comments and strings are skipped so binder defaults such as
    ``(n : ℕ := 2)`` are not mistaken for the proof assignment.  So is the
    ``:=`` of a ``let`` or ``have`` inside the statement: ``extract_goal``
    prints a ``set`` variable of the context as ``: let T := E.erase p; goal``
    (job 12964, P035), and cutting there would hand the prover a truncated
    statement and let it choose the goal after the ``let``.
    """

    closing = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
    stack: List[str] = []
    block_depth = 0
    in_string = False
    escaped = False
    pending_bindings = 0   # `let` / `have` seen at top level whose `:=` is still to come
    index = start
    while index < len(source) - 1:
        pair = source[index : index + 2]
        char = source[index]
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
        elif char in closing:
            stack.append(closing[char])
        elif stack and char == stack[-1]:
            stack.pop()
        elif pair == ":=" and not stack:
            if pending_bindings:
                pending_bindings -= 1
                index += 2
                continue
            return index
        elif (
            not stack and char in "lh" and _LET_LIKE.match(source, index)
            and not (source[index - 1].isalnum() or source[index - 1] in "_.'")
        ):
            pending_bindings += 1
            index += 3 if char == "l" else 4
            continue
        index += 1
    raise ValueError("Could not locate the theorem's proof assignment")


def _last_declaration(source: str, name: Optional[str] = None) -> "re.Match[str]":
    matches = [
        match
        for match in _ROOT_DECLARATION.finditer(source)
        if name is None or match.group("name") == name
    ]
    if not matches:
        raise ValueError(
            "No theorem declaration found"
            if name is None
            else f"Theorem {name!r} is not declared"
        )
    return matches[-1]


def split_root(formal_source: str, fallback_imports: Sequence[str] = ()) -> RootTheorem:
    """Split the trusted root source into preamble and theorem declaration."""

    source = str(formal_source or "").strip()
    match = _last_declaration(source)
    assignment = _find_assignment(source, match.end())
    preamble = source[: match.start()].rstrip()
    if not re.search(r"(?m)^\s*import\s", preamble):
        imports = [f"import {item}" for item in fallback_imports] or ["import Mathlib"]
        preamble = "\n".join(imports) + ("\n\n" + preamble if preamble else "")
    return RootTheorem(
        preamble=preamble,
        declaration=source[match.start() : assignment].rstrip(),
        name=match.group("name"),
    )


def extract_candidate(response: str, theorem_name: Optional[str] = None) -> str:
    """Return the model's final Lean block, ignoring reasoning drafts.

    With ``theorem_name`` the last block that declares that theorem wins over
    trailing snippets (models think aloud in small ```lean4 fragments); when no
    block declares it but the plain text does, the text from that declaration
    on is taken.  Both fall back to the last block, which the statement guard
    then judges.
    """

    text = str(response or "")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    blocks = _CODE_BLOCK.findall(text)
    if theorem_name:
        declares = re.compile(
            r"(?m)^[ \t]*(?:(?:private|protected|noncomputable)[ \t]+)*(?:theorem|lemma)[ \t]+"
            + re.escape(theorem_name) + r"(?=[\s(:\[{])"
        )
        for block in reversed(blocks):
            if declares.search(block):
                return block.strip()
        match = declares.search(text)
        if match:
            tail = text[match.start():]
            fence = tail.find("```")
            return (tail[:fence] if fence > 0 else tail).strip()
    if not blocks:
        raise CandidateRejected(
            "no_code_block: the reply has no complete ```lean4 block "
            "(it was probably cut off by the token limit)"
        )
    return blocks[-1].strip()


def assemble_candidate(
    root: RootTheorem, candidate: str, strict: bool = True, allow_sorry: bool = False
) -> str:
    """Graft the model's proof onto the trusted statement.

    The returned source is ``root.preamble`` + accepted helper lemmas +
    ``root.declaration`` + the model's proof body, so the theorem that Lean
    checks is the root theorem whatever the model wrote.  With ``strict`` the
    reply must restate the theorem exactly; otherwise a reformatted statement
    is tolerated, since the declaration Lean sees is the root's in any case.
    ``allow_sorry`` is for proof sketches only (``sketch_prove``): their
    ``sorry`` holes are filled and the result is checked again without it.
    """

    try:
        match = _last_declaration(candidate, root.name)
        assignment = _find_assignment(candidate, match.end())
    except ValueError as exc:
        raise CandidateRejected(f"missing_root_theorem: {exc}") from exc
    if strict and _canonical(candidate[match.start() : assignment]) != root.canonical:
        raise CandidateRejected(
            "statement_changed: the reply does not restate the theorem exactly"
        )
    body = candidate[assignment + 2 :].rstrip()
    if not body.strip():
        raise CandidateRejected("empty_proof: nothing follows ':='")

    root_lines = {line.strip() for line in root.preamble.splitlines() if line.strip()}
    helper_lines = [
        line
        for line in candidate[: match.start()].splitlines()
        if line.strip() not in root_lines and not _DROPPED_PRELUDE.match(line.strip())
    ]
    helpers = "\n".join(helper_lines).strip()
    # Anything but plain lemmas ahead of the theorem (definitions, notation,
    # instances, namespaces, attributes, ...) could change what the trusted
    # statement means, so such candidates are refused rather than compiled.
    for line in _lean_code_only(helpers).splitlines():
        if line[:1].strip() and not _HELPER_START.match(line):
            raise CandidateRejected(
                f"unsupported_helper_command: {line.split()[0]!r} before the theorem"
            )

    declaration = f"{root.declaration} :={body}"
    preamble = root.preamble
    if helpers:
        # Helpers go before the root's docstring, attributes and `open … in`:
        # placed after them they would take those away from the root theorem.
        preamble, attached = split_attached_tail(root.preamble)
        if attached.strip():
            declaration = f"{attached.strip()}\n{declaration}"
    parts = [preamble.strip(), helpers, declaration]
    source = "\n\n".join(part for part in parts if part) + "\n"
    forbidden = [
        token for token in forbidden_trust_tokens(source)
        if not (allow_sorry and token == "sorry")
    ]
    if forbidden:
        raise CandidateRejected("forbidden_construct: " + ", ".join(forbidden))
    return source


def _parse_diagnostics(lean_output: str) -> List[Tuple[int, int, List[str]]]:
    """``(line, column, message lines)`` for every error in Lean CLI output."""

    errors: List[Tuple[int, int, List[str]]] = []
    current: Optional[List[str]] = None
    for raw in normalize_diagnostics(lean_output).splitlines():
        match = _DIAGNOSTIC.match(raw)
        if match:
            current = [match.group(3)]
            errors.append((int(match.group(1)), int(match.group(2)), current))
        elif _ANY_DIAGNOSTIC.match(raw):
            current = None
        elif current is not None:
            current.append(raw)
    return errors


def format_lean_errors_kimina(source: str, lean_output: str) -> str:
    """Render Lean errors in the layout of Kimina's ``create_tool_message``.

    Per error (at most three): ``# Error i:``, the message, and a five-line
    numbered snippet with ``>`` on the failing line.  Kimina's demo also
    prints the goal state from the REPL infotree; the command-line verifier
    has no infotree, but Lean's own "unsolved goals" messages carry the goals.
    """

    lines = source.splitlines()
    errors = _parse_diagnostics(lean_output)
    if not errors:
        text = normalize_diagnostics(lean_output).strip()[-3000:]
        return f"# System Error:\nError message: \n{text}\n" if text else ""
    rendered: List[str] = []
    for index, (line_number, _column, message) in enumerate(errors[:KIMINA_MAX_ERRORS], start=1):
        row = line_number - 1
        snippet = [
            f"{number + 1:03d}{' >' if number == row else '  '} {lines[number]}"
            for number in range(max(0, row - 2), min(len(lines), row + 3))
        ]
        rendered.append(
            f"# Error {index}:\nError message: \n" + "\n".join(message).strip() + "\n"
            + "Lean 4 code snippet with error:\n```lean4\n" + "\n".join(snippet) + "\n```\n"
        )
    return "\n".join(rendered)


def format_lean_errors(source: str, lean_output: str) -> str:
    """Render Lean CLI diagnostics the way Goedel-Prover-V2 was trained on."""

    lines = source.splitlines()
    errors = _parse_diagnostics(lean_output)
    if not errors:
        return normalize_diagnostics(lean_output).strip()[-3000:]

    rendered: List[str] = []
    for index, (line_number, column, message) in enumerate(errors[:MAX_ERRORS_IN_FEEDBACK]):
        row = line_number - 1
        context = lines[max(0, row - 4) : row]
        if 0 <= row < len(lines):
            failing = lines[row]
            context.append(f"{failing[:column]}<error>{failing[column:]}</error>")
            context.extend(lines[row + 1 : row + 2])
        if len(message) > 12:
            message = message[:6] + ["... --[Truncated]-- ..."] + message[-5:]
        rendered.append(
            f"\nError {index + 1}:\n\nCorresponding Code:\n```lean4\n"
            + "\n".join(context)
            + "\n```\n\nError Message: "
            + "\n".join(message).strip()
            + "\n"
        )
    omitted = len(errors) - MAX_ERRORS_IN_FEEDBACK
    if omitted > 0:
        rendered.append(f"\n... [Omitted {omitted} more errors] ...\n")
    return "".join(rendered)


Verifier = Callable[[int, str], Awaitable[Any]]


class WholeProofStep:
    """Sample complete proofs from a prover model and verify them with Lean."""

    def __init__(
        self,
        config: Any,
        llm: Optional[Any] = None,
    ):
        self.logger = logging.getLogger(__name__)
        self.model_name = str(config.prover_model_name or "")
        self.samples = max(1, int(config.prover_samples))
        self.revisions = max(0, int(config.prover_revisions))
        self.max_tokens = max(256, int(config.prover_max_tokens))
        self.context_tokens = max(self.max_tokens, int(config.prover_context_tokens))
        self.time_budget = float(config.prover_time_budget)
        self.verify_parallelism = max(1, int(config.prover_verify_parallelism))
        self.profile = resolve_prompt_profile(
            self.model_name, getattr(config, "prover_prompt_profile", "")
        )
        self.usage_tracker = LLMUsageTracker()
        self.llm = llm if llm is not None else self._initialize_llm(config)

    def _initialize_llm(self, config: Any) -> Any:
        from langchain_openai import ChatOpenAI

        from ..utils.config import api_key_headers

        endpoint = config.prover_endpoint or config.model_endpoint
        self.logger.info(
            "Initializing whole-proof prover %s at %s", self.model_name, endpoint
        )
        key = config.prover_key or config.model_key
        if str(getattr(config, "prover_api_format", "openai") or "openai").lower() == "anthropic":
            from ..utils.anthropic_chat import AnthropicMessagesChat

            # No top_p: Kimi's is fixed (0.95) and Anthropic-format endpoints
            # may refuse temperature and top_p together.
            return AnthropicMessagesChat(
                model=self.model_name,
                base_url=endpoint,
                api_key=key or "",
                temperature=self._temperature(config),
                max_tokens=self.max_tokens,
                timeout=max(60.0, self.time_budget),
                max_retries=max(0, int(getattr(config, "prover_max_retries", 1) or 0)),
                extra_body=self._extra_body(config).get("extra_body", {}),
            )
        headers = api_key_headers(key)
        return ChatOpenAI(
            model=self.model_name,
            api_key=key,
            **({"default_headers": headers} if headers else {}),
            base_url=endpoint,
            temperature=self._temperature(config),
            top_p=0.95,
            max_tokens=self.max_tokens,
            timeout=max(60.0, self.time_budget),
            max_retries=max(0, int(getattr(config, "prover_max_retries", 1) or 0)),
            **self._extra_body(config),
        )

    @staticmethod
    def _temperature(config: Any) -> Optional[float]:
        """QEDAI_PROVER_TEMPERATURE; ``none`` (None) sends no temperature field."""
        value = getattr(config, "prover_temperature", 1.0)
        return None if value is None else float(value)

    @staticmethod
    def _extra_body(config: Any) -> Dict[str, Any]:
        """``extra_body`` from QEDAI_PROVER_EXTRA_BODY (e.g. GLM's thinking switch)."""
        parse = getattr(config, "prover_extra_body_dict", None)
        body = parse() if callable(parse) else {}
        return {"extra_body": body} if body else {}

    async def prove(
        self,
        formal_source: str,
        verifier: Verifier,
        fallback_imports: Sequence[str] = (),
        informal: str = "",
        time_budget: Optional[float] = None,
        samples: Optional[int] = None,
        collect: int = 1,
    ) -> WholeProofResult:
        """Try to prove the root theorem of ``formal_source`` in one piece.

        ``verifier(proof_id, source)`` must return an object with ``is_valid``
        and ``lean_output``; the orchestrator passes its Lean verification step.
        ``time_budget`` and ``samples`` override the configured values for one
        call (sketch-and-prove gives each lemma a smaller budget).  ``collect``
        asks for up to that many verified proofs from the winning round
        (``verified_sources``); the round still ends as soon as it has them.
        """

        started = time.time()
        deadline = started + (self.time_budget if time_budget is None else max(1.0, float(time_budget)))
        first_round_samples = self.samples if samples is None else max(1, int(samples))
        result = WholeProofResult(success=False)
        try:
            root = split_root(formal_source, fallback_imports)
        except ValueError as exc:
            result.error_message = f"Whole-proof step skipped: {exc}"
            return result

        statement = root.entry_statement if self.profile.statement_form == "by" else root.prompt_statement
        first_prompt = self.profile.first_round.format(
            statement=statement, informal=str(informal or "").strip()
        )
        seen_sources: set[str] = set()
        pending = [
            WholeProofAttempt(0, index, messages=[("user", first_prompt)])
            for index in range(first_round_samples)
        ]
        every: List[WholeProofAttempt] = []

        for round_index in range(self.revisions + 1):
            if not pending or time.time() >= deadline:
                break
            result.revision_rounds = round_index
            attempts = pending
            every.extend(attempts)
            verified = await self._run_round(
                attempts, root, verifier, deadline, result, seen_sources, collect
            )
            if verified:
                result.success = True
                result.proof_source = verified[0].source
                result.verified_sources = [attempt.source for attempt in verified]
                break

            for attempt in attempts:
                if attempt.error and attempt.error != "duplicate_candidate":
                    result.failure_evidence.append(
                        f"[WholeProof:round{attempt.round_index}:"
                        f"sample{attempt.sample_index}] {attempt.error[:1000]}"
                    )
            pending = [
                revision
                for revision in (
                    self._revision(attempt, round_index + 1) for attempt in attempts
                )
                if revision is not None
            ]

        result.seconds = time.time() - started
        if not result.success:
            rejected = [
                attempt for attempt in every
                if attempt.source and attempt.lean_output and not attempt.verified
            ]
            rejected.sort(key=lambda attempt: len(_ERROR_LINE.findall(attempt.lean_output)))
            result.failed_candidates = [
                {
                    "source": attempt.source,
                    "lean_output": attempt.lean_output,
                    "origin": "prover",
                    "errors": len(_ERROR_LINE.findall(attempt.lean_output)),
                }
                for attempt in rejected[:FAILED_CANDIDATES_KEPT]
            ]
        if not result.success and not result.error_message:
            result.error_message = (
                "Whole-proof prover produced no verified proof "
                f"({result.samples_generated} samples, "
                f"{result.verification_calls} Lean checks)"
            )
        return result

    async def _run_round(
        self,
        attempts: List[WholeProofAttempt],
        root: RootTheorem,
        verifier: Verifier,
        deadline: float,
        result: WholeProofResult,
        seen_sources: set,
        collect: int = 1,
    ) -> List[WholeProofAttempt]:
        """Generate all samples at once and verify each as soon as it arrives.

        The round ends at the first sample Lean accepts, or at the ``collect``-th
        when several proofs are wanted; samples still being generated or checked
        at that point are abandoned.  Returns the accepted attempts in order.
        """

        semaphore = asyncio.Semaphore(self.verify_parallelism)

        async def one(attempt: WholeProofAttempt) -> WholeProofAttempt:
            await self._generate_one(attempt, result)
            if attempt.error:
                return attempt
            try:
                attempt.source = assemble_candidate(
                    root, extract_candidate(attempt.raw_output, root.name)
                )
            except CandidateRejected as exc:
                if attempt.truncated and str(exc).startswith("no_code_block"):
                    # Not the model's answer: the budget ran out before the code.
                    attempt.error = f"cut_off: the reply was {cut_off_note(attempt)} before a complete code block"
                    return attempt
                attempt.error = str(exc)
                result.rejected_candidates += 1
                return attempt
            if attempt.source in seen_sources:
                attempt.error = "duplicate_candidate"
                return attempt
            seen_sources.add(attempt.source)
            async with semaphore:
                if time.time() >= deadline:
                    attempt.error = "not_verified: prover time budget exhausted"
                    return attempt
                await self._verify_one(attempt, verifier, result)
            return attempt

        tasks = [asyncio.ensure_future(one(attempt)) for attempt in attempts]
        winners: List[WholeProofAttempt] = []
        wanted = max(1, int(collect))
        try:
            for finished in asyncio.as_completed(
                tasks, timeout=max(1.0, deadline - time.time())
            ):
                attempt = await finished
                if attempt.verified:
                    winners.append(attempt)
                    if len(winners) >= wanted:
                        break
        except asyncio.TimeoutError:
            pass
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        for attempt, task in zip(attempts, tasks):
            if task.cancelled() and not attempt.verified and not attempt.error:
                attempt.error = "model_error: abandoned (round ended or time budget exhausted)"
        return winners

    async def _generate_one(
        self, attempt: WholeProofAttempt, result: WholeProofResult
    ) -> None:
        messages = (
            [("system", self.profile.system)] if self.profile.system else []
        ) + list(attempt.messages)
        prompt_tokens = sum(len(text) for _, text in messages) / _CHARS_PER_TOKEN
        max_tokens = max(
            256,
            int(min(self.max_tokens, self.context_tokens - prompt_tokens - 256)),
        )
        try:
            response = await self.llm.ainvoke(
                messages,
                config={"callbacks": [self.usage_tracker]},
                max_tokens=max_tokens,
            )
            reply = reply_text(response)
            attempt.raw_output = str(reply)
            attempt.truncated = reply.truncated
            attempt.output_tokens = reply.output_tokens
            result.samples_generated += 1
            if reply.truncated:
                result.truncated_replies += 1
            if not attempt.raw_output.strip():
                attempt.error = (
                    f"cut_off: the reply was {cut_off_note(reply)} while reasoning; no text came back"
                    if reply.truncated else "empty_reply: the prover returned no text"
                )
        except Exception as exc:  # external model client boundary
            attempt.error = f"model_error: {type(exc).__name__}: {exc}"

    async def _verify_one(
        self,
        attempt: WholeProofAttempt,
        verifier: Verifier,
        result: WholeProofResult,
    ) -> None:
        result.verification_calls += 1
        try:
            outcome = await verifier(
                attempt.round_index * 1000 + attempt.sample_index, attempt.source
            )
        except Exception as exc:  # verifier boundary
            attempt.error = f"verifier_error: {type(exc).__name__}: {exc}"
            return
        result.verification_time += float(
            getattr(outcome, "verification_time", 0.0) or 0.0
        )
        if getattr(outcome, "is_valid", False):
            attempt.verified = True
            return
        details = getattr(outcome, "error_details", None) or {}
        formatter = (
            format_lean_errors_kimina if self.profile.error_format == "kimina" else format_lean_errors
        )
        attempt.lean_output = (
            str(getattr(outcome, "lean_output", "") or "")
            or str(details.get("error", "Lean rejected the proof"))
        )
        attempt.error = formatter(attempt.source, attempt.lean_output)

    async def repair(
        self,
        formal_source: str,
        source: str,
        lean_output: str,
        fallback_imports: Sequence[str] = (),
        informal: str = "",
    ) -> ModelText:
        """One self-correction turn on a candidate that failed, for the refinement loop.

        The conversation is the one the prover's own revision rounds use: its
        first-round prompt, the failed code as its answer, and Lean's errors in
        its error format.  Returns the reply (text, truncation, output tokens).
        """

        root = split_root(formal_source, fallback_imports)
        statement = root.entry_statement if self.profile.statement_form == "by" else root.prompt_statement
        first_prompt = self.profile.first_round.format(
            statement=statement, informal=str(informal or "").strip()
        )
        formatter = (
            format_lean_errors_kimina if self.profile.error_format == "kimina" else format_lean_errors
        )
        errors = (formatter(source, lean_output) or lean_output or "Lean rejected the proof")[:6000]
        feedback = (
            errors if self.profile.revision is None
            else self.profile.revision.format(previous_round=0, errors=errors)
        )
        messages = ([("system", self.profile.system)] if self.profile.system else []) + [
            ("user", first_prompt),
            ("assistant", f"```lean4\n{source.rstrip()}\n```"),
            ("user", feedback),
        ]
        prompt_tokens = sum(len(text) for _, text in messages) / _CHARS_PER_TOKEN
        max_tokens = max(256, int(min(self.max_tokens, self.context_tokens - prompt_tokens - 256)))
        response = await self.llm.ainvoke(
            messages, config={"callbacks": [self.usage_tracker]}, max_tokens=max_tokens
        )
        return reply_text(response)

    def _revision(
        self, attempt: WholeProofAttempt, next_round: int
    ) -> Optional[WholeProofAttempt]:
        """Build the self-correction turn for one failed attempt."""

        if next_round > self.revisions or not attempt.raw_output.strip():
            return None
        if attempt.error.startswith(("duplicate_candidate", "model_error", "verifier_error")):
            return None
        if self.profile.revision is None:
            feedback = attempt.error[:6000]
        else:
            feedback = self.profile.revision.format(
                previous_round=next_round - 1, errors=attempt.error[:6000]
            )
        first_prompt = attempt.messages[0]
        previous = attempt.raw_output
        if "</think>" in previous:
            previous = previous.rsplit("</think>", 1)[1].strip()

        def fits(messages: List[Tuple[str, str]]) -> bool:
            prompt_tokens = (
                sum(len(text) for _, text in messages) + len(self.profile.system)
            ) / _CHARS_PER_TOKEN
            return self.context_tokens - prompt_tokens - 256 >= _MIN_REVISION_TOKENS

        # Goedel's pipeline replays the whole conversation. When that leaves no
        # room to answer, fall back to the first prompt plus the latest attempt,
        # and finally to the latest attempt's code alone.
        history = attempt.messages + [("assistant", previous), ("user", feedback)]
        if not fits(history):
            history = [first_prompt, ("assistant", previous), ("user", feedback)]
        if not fits(history) and attempt.source:
            history = [
                first_prompt,
                ("assistant", f"```lean4\n{attempt.source}```"),
                ("user", feedback),
            ]
        if not fits(history):
            return None
        return WholeProofAttempt(next_round, attempt.sample_index, messages=history)
