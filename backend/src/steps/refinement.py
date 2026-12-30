"""
V2 stage 9: the refinement loop (SERA-VGP in three levels, docs/ARCHITECTURE_V2.md).

A candidate proof that the final gate rejected arrives here with Lean's
messages.  Three levels, cheapest first:

1. **Rule-based repair, no model.**  SERA's deterministic local repairs of the
   failing tactic (replace it by a closer, add a closing tactic), each checked
   by Lean, at most ``rule_repairs`` checks per candidate.
2. **Model repair with notes.**  The reasoning model edits the proof, Lean
   checks the result, and a note of what was changed and what Lean said is
   carried into the next round, so the loop does not repeat itself.  The loop
   climbs: the next round starts from the attempt with the fewest errors.
3. **Replan.**  When both fail, the notes go back to stage 2: the caller writes
   a new informal proof and sketch with them.  This module only returns them.

Trust boundary: every repaired source is grafted onto the trusted statement
(``assemble_candidate``, strict: no ``sorry``) and checked by the caller's
verifier before it is returned as a proof.
"""

from __future__ import annotations

import difflib
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from ..utils.model_text import cut_off_note, is_truncated
from .whole_proof import (
    CandidateRejected,
    RootTheorem,
    assemble_candidate,
    extract_candidate,
    format_lean_errors,
    split_root,
)

RepairModel = Callable[[str], Awaitable[str]]
RepairTurn = Callable[[str, str], Awaitable[str]]   # (failed source, Lean's output) -> reply
Verifier = Callable[[int, str], Awaitable[object]]

REFINE_SYSTEM_PROMPT = (
    "You are an expert in Lean 4 with Mathlib. You repair proofs that do not compile, "
    "guided by Lean's messages and by the record of earlier repairs that failed."
)

REFINE_PROMPT = (
    "Repair the following Lean 4 proof so that it compiles.\n"
    "{informal}\n"
    "```lean4\n{source}```\n\n"
    "Lean reports:\n\n{errors}\n"
    "{notes}\n"
    "Rules:\n"
    "- Keep the imports, the definitions and the theorem statement exactly as given; change the proof only.\n"
    "- Replace every `sorry` by a real proof. Do not use sorry, admit, axiom, unsafe, native_decide or stop.\n"
    "- Do not repeat a repair listed above as failed; try something different.\n\n"
    "Think the repair through, then return the complete corrected Lean 4 code in one ```lean4 block."
)

NOTES_HEADER = "Earlier repairs that failed (do not repeat them):\n"
_ERROR_LINE = re.compile(r"^\S*?:(\d+):\d+:\s*error:\s*(.*)$", re.MULTILINE)


@dataclass
class FailedCandidate:
    """A complete source the gate rejected, with Lean's messages for it."""

    source: str
    lean_output: str
    origin: str = ""        # "prover", "sketch", "search", "refine"
    errors: int = 0         # Lean error messages (ranking: fewer first)

    @property
    def has_sorry(self) -> bool:
        return bool(re.search(r"\bsorry\b", self.source))


@dataclass
class RefinementResult:
    success: bool
    proof_source: str = ""
    candidates_in: int = 0
    rule_repairs: int = 0       # level 1: repaired sources checked by Lean
    rule_verified: int = 0
    model_rounds: int = 0       # level 2: rounds of the reasoning model
    model_verified: int = 0
    truncated: int = 0          # level 2 replies cut off at the token limit
    lean_checks: int = 0
    seconds: float = 0.0
    notes: List[str] = field(default_factory=list)   # for level 3
    failure_evidence: List[str] = field(default_factory=list)
    error_message: Optional[str] = None


def error_count(lean_output: str) -> int:
    return len(_ERROR_LINE.findall(lean_output or ""))


def first_error(lean_output: str, limit: int = 160) -> str:
    match = _ERROR_LINE.search(lean_output or "")
    if match is None:
        text = (lean_output or "").strip().splitlines()
        return (text[0] if text else "no message")[:limit]
    return f"line {match.group(1)}: {match.group(2).strip()}"[:limit]


def describe_change(before: str, after: str, limit: int = 90) -> str:
    """One line on what a repair changed: the first changed line and how many."""

    old_lines, new_lines = before.splitlines(), after.splitlines()
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    changed = 0
    first = ""
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        changed += max(i2 - i1, j2 - j1)
        if not first:
            old = old_lines[i1].strip() if i1 < i2 else ""
            new = new_lines[j1].strip() if j1 < j2 else ""
            if old and new:
                first = f"replaced `{old[:limit]}` by `{new[:limit]}`"
            elif new:
                first = f"added `{new[:limit]}`"
            else:
                first = f"removed `{old[:limit]}`"
    if not changed:
        return "returned the proof unchanged"
    return f"{first} ({changed} line{'s' if changed != 1 else ''} changed)"


def candidate_from(source: str, lean_output: str, origin: str) -> FailedCandidate:
    return FailedCandidate(source, lean_output or "", origin, error_count(lean_output))


def as_candidates(items: Sequence[Any]) -> List[FailedCandidate]:
    """Accept ``FailedCandidate`` objects or the dicts the stages record."""

    output: List[FailedCandidate] = []
    for item in items or ():
        if isinstance(item, FailedCandidate):
            output.append(item)
        elif isinstance(item, dict) and str(item.get("source", "")).strip():
            output.append(FailedCandidate(
                str(item["source"]), str(item.get("lean_output", "") or ""), str(item.get("origin", "") or ""),
                int(item.get("errors", 0) or 0),
            ))
    return output


class RefinementLoop:
    def __init__(
        self,
        repair_model: Optional[RepairModel],
        verifier: Verifier,
        rule_repair: Optional[Any] = None,
        *,
        rule_repairs: int = 4,
        rounds: int = 6,
        candidates: int = 2,
        time_budget: float = 600.0,
        notes_kept: int = 8,
        repair_turn: Optional[RepairTurn] = None,
    ) -> None:
        # Level 2's model (None: levels 1 and 3 only).
        self.repair_model = repair_model
        # Level 2 by the whole-proof prover instead: ``repair_turn(source,
        # lean_output)`` asks it for one correction in its own trained format
        # (QEDAI_REFINE_MODEL=prover).  The notes still steer the hill climb and
        # go to the replan, but the prover's prompt does not carry them.
        self.repair_turn = repair_turn
        self.verifier = verifier
        # Level 1: the SERA controller (RobustSERAVGPController) whose
        # deterministic repairs are reused; None skips the level.
        self.rule_repair = rule_repair
        self.rule_repairs = max(0, int(rule_repairs))
        self.rounds = max(0, int(rounds))
        self.candidates = max(1, int(candidates))
        self.time_budget = float(time_budget)
        self.notes_kept = max(1, int(notes_kept))
        self.logger = logging.getLogger(__name__)
        self._proof_ids = 0

    async def refine(
        self,
        root_source: str,
        candidates: Sequence[Any],
        informal: str = "",
        fallback_imports: Sequence[str] = (),
        prior_notes: Sequence[str] = (),
        time_budget: Optional[float] = None,
    ) -> RefinementResult:
        started = time.time()
        deadline = started + (self.time_budget if time_budget is None else max(1.0, float(time_budget)))
        result = RefinementResult(success=False)
        pool = as_candidates(candidates)
        result.candidates_in = len(pool)
        notes: List[str] = [str(note) for note in prior_notes if str(note).strip()]
        try:
            root = split_root(root_source, fallback_imports)
        except ValueError as exc:
            result.error_message = f"Refinement skipped: {exc}"
            return result
        if not pool:
            result.error_message = "Refinement: no candidate to repair"
            return result
        # Fewest errors first; a source with `sorry` holes ranks after complete ones.
        ranked = sorted(pool, key=lambda item: (item.has_sorry, item.errors))[: self.candidates]

        # ---- level 1: rule-based repair (no model) --------------------------
        if self.rule_repair is not None and self.rule_repairs:
            for candidate in ranked:
                if candidate.has_sorry or time.time() >= deadline:
                    continue
                repaired = await self._rule_repair(root, candidate, notes, result, deadline)
                if repaired:
                    result.success = True
                    result.proof_source = repaired
                    result.notes = notes[-self.notes_kept:]
                    result.seconds = time.time() - started
                    return result

        # ---- level 2: the model repairs, with notes ------------------------
        if (self.repair_model is not None or self.repair_turn is not None) and self.rounds:
            current = ranked[0]
            informal_text = f"\nInformal statement: {informal.strip()}\n" if informal and informal.strip() else ""
            for round_index in range(1, self.rounds + 1):
                if time.time() >= deadline:
                    break
                try:
                    if self.repair_turn is not None:
                        reply = await self.repair_turn(current.source, current.lean_output)
                    else:
                        errors = format_lean_errors(current.source, current.lean_output)[:4000] or current.lean_output[:4000]
                        prompt = REFINE_PROMPT.format(
                            informal=informal_text,
                            source=current.source.rstrip() + "\n",
                            errors=errors or "(no message: the proof was rejected before Lean ran)",
                            notes=(NOTES_HEADER + "".join(f"- {note}\n" for note in notes[-self.notes_kept:])) if notes else "",
                        )
                        reply = await self.repair_model(prompt)
                except Exception as exc:  # model client boundary
                    result.failure_evidence.append(f"[Refine:model] {type(exc).__name__}: {exc}")
                    break
                result.model_rounds += 1
                if is_truncated(reply):
                    result.truncated += 1
                try:
                    source = assemble_candidate(root, extract_candidate(str(reply or ""), root.name))
                except CandidateRejected as exc:
                    reason = str(exc).split(":", 1)[0]
                    if is_truncated(reply) and reason == "no_code_block":
                        notes.append(f"Round {round_index}: the reply was {cut_off_note(reply)} before the code")
                    else:
                        notes.append(f"Round {round_index}: the reply was refused before Lean ({reason})")
                    continue
                if source == current.source:
                    notes.append(f"Round {round_index}: the proof came back unchanged")
                    continue
                outcome, lean_output = await self._verify(source, result)
                if outcome is None:
                    continue
                if getattr(outcome, "is_valid", False):
                    result.success = True
                    result.proof_source = source
                    result.model_verified += 1
                    break
                count = error_count(lean_output)
                notes.append(
                    f"Round {round_index}: {describe_change(current.source, source)}; Lean: {first_error(lean_output)}"
                )
                if count <= current.errors or current.has_sorry:
                    # No more errors than before: climb from here.
                    current = FailedCandidate(source, lean_output, "refine", count)

        result.notes = notes[-self.notes_kept:]
        result.seconds = time.time() - started
        if not result.success:
            result.error_message = (
                f"Refinement: {result.rule_repairs} rule repairs and {result.model_rounds} model rounds "
                f"on {len(ranked)} candidate(s); no verified proof"
            )
        return result

    # -- helpers --------------------------------------------------------------

    async def _rule_repair(
        self,
        root: RootTheorem,
        candidate: FailedCandidate,
        notes: List[str],
        result: RefinementResult,
        deadline: float,
    ) -> str:
        controller = self.rule_repair
        try:
            analysis = controller.analyze_error(candidate.lean_output, candidate.source)
            actions = controller._generate_local_repairs(candidate.source, analysis, {}, 1)
        except Exception as exc:  # the controller is a convenience here, never a failure
            result.failure_evidence.append(f"[Refine:rules] {type(exc).__name__}: {exc}")
            return ""
        for action in list(actions)[: self.rule_repairs]:
            if time.time() >= deadline:
                break
            repaired = str(getattr(action, "repaired_proof", "") or "")
            if not repaired:
                continue
            try:
                source = assemble_candidate(root, extract_candidate(repaired, root.name))
            except CandidateRejected:
                continue
            result.rule_repairs += 1
            outcome, lean_output = await self._verify(source, result)
            if outcome is None:
                continue
            if getattr(outcome, "is_valid", False):
                result.rule_verified += 1
                return source
            notes.append(f"Rule repair: {getattr(action, 'explanation', 'local edit')}; Lean: {first_error(lean_output)}")
        return ""

    async def _verify(self, source: str, result: RefinementResult):
        result.lean_checks += 1
        self._proof_ids += 1
        try:
            outcome = await self.verifier(950000 + self._proof_ids, source)
        except Exception as exc:  # verifier boundary
            result.failure_evidence.append(f"[Refine:verify] {type(exc).__name__}: {exc}")
            return None, ""
        details = getattr(outcome, "error_details", None) or {}
        lean_output = str(getattr(outcome, "lean_output", "") or "") or str(details.get("error", "") or "")
        return outcome, lean_output


LOOP_SYSTEM_PROMPT = (
    "You are an expert in mathematics and in proving theorems with Lean 4 and Mathlib."
)

LOOP_FIRST_PROMPT = (
    "Prove the following theorem in Lean 4 with Mathlib.\n"
    "{informal}\n"
    "```lean4\n{statement}```\n\n"
    "Work out the mathematical argument first, then write the Lean proof. Replace `sorry` by a "
    "complete proof. Keep the imports, the definitions and the theorem statement exactly as given. "
    "Do not use sorry, admit, axiom, unsafe, native_decide or stop. End your answer with the complete "
    "Lean 4 code, theorem statement included, in a single ```lean4 code block."
)


@dataclass
class PlainLoopResult:
    success: bool
    proof_source: str = ""
    drafts: int = 0             # first-draft requests (a refused reply is asked again)
    truncated: int = 0          # replies the provider cut off at the token limit
    rounds: int = 0             # repair rounds after the first draft
    lean_checks: int = 0
    seconds: float = 0.0
    notes: List[str] = field(default_factory=list)
    failure_evidence: List[str] = field(default_factory=list)
    error_message: Optional[str] = None


class PlainLoop:
    """The baseline QEDAI has to beat: one model, one file, edit and recompile.

    The reasoning model writes a proof, Lean checks it, and the model repairs
    it round after round with Lean's messages and notes on what it already
    tried, until the proof verifies or the budget ends.  No prover, no sketch,
    no search, no planner: this is DeepMind's basic agent in QEDAI's clothes,
    and ``QEDAI_PIPELINE_MODE=loop`` runs it with the same model and budget as
    the QEDAI arm it is compared with.
    """

    def __init__(
        self,
        model: RepairModel,
        verifier: Verifier,
        *,
        rounds: int = 30,
        time_budget: float = 3000.0,
        draft_attempts: int = 3,
    ) -> None:
        self.model = model
        self.verifier = verifier
        self.rounds = max(0, int(rounds))
        self.time_budget = float(time_budget)
        self.draft_attempts = max(1, int(draft_attempts))

    async def run(self, root_source: str, informal: str = "", fallback_imports: Sequence[str] = ()) -> PlainLoopResult:
        started = time.time()
        deadline = started + self.time_budget
        result = PlainLoopResult(success=False)
        try:
            root = split_root(root_source, fallback_imports)
        except ValueError as exc:
            result.error_message = f"Plain loop skipped: {exc}"
            return result
        informal_text = f"\nInformal statement: {informal.strip()}\n" if informal and informal.strip() else ""
        prompt = LOOP_FIRST_PROMPT.format(informal=informal_text, statement=root.prompt_statement)
        first: Optional[FailedCandidate] = None
        # A reply the provider cut off at the token limit is not a draft the model
        # chose to give: it is asked again without using up a draft attempt (at
        # most draft_attempts + 1 such replies, and always within the time budget).
        attempts_used = 0
        cut_offs = 0
        while attempts_used < self.draft_attempts and cut_offs <= self.draft_attempts:
            if time.time() >= deadline:
                break
            try:
                reply = await self.model(prompt)
            except Exception as exc:  # model client boundary
                result.failure_evidence.append(f"[Loop:model] {type(exc).__name__}: {exc}")
                break
            result.drafts += 1
            request = result.drafts
            if is_truncated(reply):
                result.truncated += 1
            try:
                source = assemble_candidate(root, extract_candidate(str(reply or ""), root.name))
            except CandidateRejected as exc:
                if is_truncated(reply) and str(exc).startswith("no_code_block"):
                    cut_offs += 1
                    result.failure_evidence.append(f"[Loop:draft {request}] {cut_off_note(reply)}; asked again")
                    continue
                attempts_used += 1
                result.failure_evidence.append(f"[Loop:draft {request}] refused before Lean: {str(exc)[:200]}")
                continue
            attempts_used += 1
            result.lean_checks += 1
            try:
                outcome = await self.verifier(960000 + request - 1, source)
            except Exception as exc:  # verifier boundary
                result.failure_evidence.append(f"[Loop:verify] {type(exc).__name__}: {exc}")
                continue
            if getattr(outcome, "is_valid", False):
                result.success = True
                result.proof_source = source
                result.seconds = time.time() - started
                return result
            details = getattr(outcome, "error_details", None) or {}
            lean_output = str(getattr(outcome, "lean_output", "") or "") or str(details.get("error", "") or "")
            first = candidate_from(source, lean_output, "draft")
            break
        if first is None:
            result.seconds = time.time() - started
            cut = f", {result.truncated} cut off at the token limit" if result.truncated else ""
            result.error_message = f"Plain loop: no compilable first draft in {result.drafts} request(s){cut}"
            return result
        repair = RefinementLoop(
            self.model, self.verifier, None, rounds=self.rounds, candidates=1,
            time_budget=max(1.0, deadline - time.time()), notes_kept=12,
        )
        refined = await repair.refine(root_source, [first], informal, fallback_imports)
        result.rounds = refined.model_rounds
        result.truncated += refined.truncated
        result.lean_checks += refined.lean_checks
        result.notes = refined.notes
        result.failure_evidence.extend(refined.failure_evidence)
        result.success = refined.success
        result.proof_source = refined.proof_source
        result.seconds = time.time() - started
        if not result.success:
            result.error_message = (
                f"Plain loop: no verified proof after {result.drafts} draft(s) and {result.rounds} repair round(s)"
            )
        return result


def notes_for_replan(notes: Sequence[str]) -> str:
    """The text stage 2 receives when the loop hands the problem back (level 3)."""

    kept = [str(note).strip() for note in notes if str(note).strip()]
    if not kept:
        return ""
    return (
        "\n\nEarlier attempts at this theorem failed. What was tried and what Lean said:\n"
        + "".join(f"- {note}\n" for note in kept)
        + "Plan the proof differently where these attempts went wrong."
    )
