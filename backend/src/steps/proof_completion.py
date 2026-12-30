"""
Partial-closure proof completion ("verified islands").

Convergence stitches a complete proof only when every planner subgoal has a
Lean-verified candidate.  When DPPS proves some subgoals but not all, this
step keeps the verified work instead of discarding it: the proved subgoals
are written into the root theorem as

    have qedai_sg_k : <proposition> := by
      <verified tactics>

blocks, the unproved subgoals and the final goal become ``sorry`` holes, and
a proof model is asked to complete the code.  Lean then checks the whole
theorem exactly as it checks every other candidate.

Trust boundary (same as the whole-proof step): the model's reply is grafted
onto the trusted statement with :func:`assemble_candidate`, which refuses a
changed statement, non-lemma helper commands and every forbidden construct
(sorry, admit, axiom, unsafe, native_decide).

Input: the partial scaffold from :func:`build_partial_scaffold`, the root
source and the imports.
Output: a verified complete Lean source, or failure evidence.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional, Sequence

from .convergence_matcher import PartialScaffold
from .whole_proof import (
    CandidateRejected,
    Verifier,
    assemble_candidate,
    extract_candidate,
    format_lean_errors,
    split_root,
)

Generator = Callable[[str], Awaitable[str]]

COMPLETION_SYSTEM_PROMPT = (
    "You are the QEDAI proof completer for Lean 4 with Mathlib. You receive a theorem "
    "whose proof is partly written: the `have` blocks that already carry tactics were "
    "verified by Lean. Replace every `sorry` with a proof and return the complete Lean 4 "
    "code in one ```lean4 block. Do not write natural-language analysis and do not "
    "return fragments: the block must start with the imports and contain the whole theorem."
)

# For general-purpose models answering through the shared client.  Run 11883:
# every one of 16 replies was pages of analysis ending in a fragment or cut
# off, so the request leaves no room for prose.
COMPLETION_PROMPT_CODE_ONLY = (
    "Complete the following Lean 4 code. The `have` blocks that already carry a proof "
    "were verified by Lean: keep them exactly as written and use them. Replace every "
    "`sorry` with a proof. Do not change the theorem statement or the imports. Do not use "
    "sorry, admit, axiom, unsafe, or native_decide.\n\n```lean4\n{code}```\n\n"
    "Return only the complete Lean 4 code in one ```lean4 block, starting with the imports "
    "and the theorem statement exactly as given. No explanation, no partial snippets."
)

COMPLETION_PROMPT = (
    "Complete the following Lean 4 code. The `have` blocks that already carry a proof "
    "were verified by Lean: keep them exactly as written and use them. Replace every "
    "`sorry` with a proof. Do not change the theorem statement or the imports. Do not use "
    "sorry, admit, axiom, unsafe, or native_decide.\n\n```lean4\n{code}```\n\n"
    "Before producing the Lean 4 code, outline briefly how the remaining steps follow "
    "from the verified `have` blocks."
)

REVISION_PROMPT = (
    "{first_prompt}\n\nYour previous attempt was:\n\n```lean4\n{previous}```\n\n"
    "It is not correct. Lean reported:\n\n{errors}\n\n"
    "Fix the proof and return the complete Lean 4 code again, keeping the verified "
    "`have` blocks."
)


@dataclass
class CompletionAttempt:
    round_index: int
    sample_index: int
    prompt: str
    raw_output: str = ""
    source: str = ""
    verified: bool = False
    error: str = ""


@dataclass
class CompletionResult:
    success: bool
    proof_source: str = ""
    scaffold: str = ""
    islands: int = 0
    holes: int = 0
    samples_generated: int = 0
    verification_calls: int = 0
    rejected_candidates: int = 0
    revision_rounds: int = 0
    verification_time: float = 0.0
    seconds: float = 0.0
    failure_evidence: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    # Why candidates never reached Lean, by guard (no_code_block,
    # statement_changed, forbidden_construct, ...).  statement_changed_grafted
    # counts replies whose reformatted statement was replaced by the trusted one.
    rejection_reasons: Dict[str, int] = field(default_factory=dict)


class PartialProofCompleter:
    """Ask a proof model to fill the holes of a partially verified proof."""

    def __init__(
        self,
        generate: Generator,
        verifier: Verifier,
        samples: int = 4,
        revisions: int = 1,
        time_budget: float = 600.0,
        verify_parallelism: int = 2,
        code_only: bool = False,
    ):
        self.generate = generate
        self.verifier = verifier
        self.code_only = bool(code_only)
        self.samples = max(1, int(samples))
        self.revisions = max(0, int(revisions))
        self.time_budget = max(1.0, float(time_budget))
        self.verify_parallelism = max(1, int(verify_parallelism))
        self.logger = logging.getLogger(__name__)

    async def complete(
        self,
        scaffold: PartialScaffold,
        root_source: str,
        fallback_imports: Sequence[str] = (),
    ) -> CompletionResult:
        started = time.time()
        deadline = started + self.time_budget
        result = CompletionResult(
            success=False,
            scaffold=scaffold.code,
            islands=len(scaffold.proved_ids),
            holes=len(scaffold.hole_ids),
        )
        try:
            root = split_root(root_source, fallback_imports)
        except ValueError as exc:
            result.error_message = f"Partial completion skipped: {exc}"
            result.seconds = time.time() - started
            return result

        template = COMPLETION_PROMPT_CODE_ONLY if self.code_only else COMPLETION_PROMPT
        first_prompt = template.format(code=scaffold.code.rstrip() + "\n")
        seen_sources: set = set()
        pending = [
            CompletionAttempt(0, index, first_prompt) for index in range(self.samples)
        ]

        for round_index in range(self.revisions + 1):
            if not pending or time.time() >= deadline:
                break
            result.revision_rounds = round_index
            attempts = pending
            winner = await self._run_round(attempts, root, deadline, result, seen_sources)
            if winner is not None:
                result.success = True
                result.proof_source = winner.source
                break
            for attempt in attempts:
                if attempt.error and attempt.error != "duplicate_candidate":
                    result.failure_evidence.append(
                        f"[Completion:round{attempt.round_index}:sample{attempt.sample_index}] "
                        f"{attempt.error[:1000]}"
                    )
            pending = [
                revision
                for revision in (
                    self._revision(attempt, first_prompt, round_index + 1) for attempt in attempts
                )
                if revision is not None
            ]

        result.seconds = time.time() - started
        if not result.success and not result.error_message:
            result.error_message = (
                "Partial completion produced no verified proof "
                f"({result.islands} verified subgoals, {result.holes} holes, "
                f"{result.samples_generated} samples, {result.verification_calls} Lean checks)"
            )
        return result

    async def _run_round(
        self,
        attempts: List[CompletionAttempt],
        root,
        deadline: float,
        result: CompletionResult,
        seen_sources: set,
    ) -> Optional[CompletionAttempt]:
        semaphore = asyncio.Semaphore(self.verify_parallelism)

        async def one(attempt: CompletionAttempt) -> CompletionAttempt:
            try:
                attempt.raw_output = str(await self.generate(attempt.prompt) or "")
                result.samples_generated += 1
            except Exception as exc:  # external model client boundary
                attempt.error = f"model_error: {type(exc).__name__}: {exc}"
                return attempt
            if not attempt.raw_output.strip():
                attempt.error = "empty_reply: the model returned no text"
                return attempt
            try:
                attempt.source = self._assemble(root, attempt, result)
            except CandidateRejected as exc:
                attempt.error = str(exc)
                result.rejected_candidates += 1
                reason = str(exc).split(":", 1)[0]
                result.rejection_reasons[reason] = result.rejection_reasons.get(reason, 0) + 1
                if result.rejected_candidates <= 2:
                    raw = attempt.raw_output
                    self.logger.warning(
                        "Completion candidate refused (%s); reply starts %r and ends %r",
                        reason, raw[:200], raw[-200:],
                    )
                return attempt
            if attempt.source in seen_sources:
                attempt.error = "duplicate_candidate"
                return attempt
            seen_sources.add(attempt.source)
            async with semaphore:
                if time.time() >= deadline:
                    attempt.error = "not_verified: completion time budget exhausted"
                    return attempt
                await self._verify_one(attempt, result)
            return attempt

        tasks = [asyncio.ensure_future(one(attempt)) for attempt in attempts]
        winner: Optional[CompletionAttempt] = None
        try:
            for finished in asyncio.as_completed(tasks, timeout=max(1.0, deadline - time.time())):
                attempt = await finished
                if attempt.verified:
                    winner = attempt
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
        return winner

    def _assemble(self, root, attempt: CompletionAttempt, result: CompletionResult) -> str:
        """Graft the reply onto the trusted statement.

        A reply that merely reformats the statement is still grafted (the
        declaration Lean checks is the root's either way) and counted as
        ``statement_changed_grafted``; every other guard stays strict.
        """
        candidate = extract_candidate(attempt.raw_output, getattr(root, "name", None))
        try:
            return assemble_candidate(root, candidate)
        except CandidateRejected as exc:
            if not str(exc).startswith("statement_changed"):
                raise
        source = assemble_candidate(root, candidate, strict=False)
        result.rejection_reasons["statement_changed_grafted"] = (
            result.rejection_reasons.get("statement_changed_grafted", 0) + 1
        )
        return source

    async def _verify_one(self, attempt: CompletionAttempt, result: CompletionResult) -> None:
        result.verification_calls += 1
        try:
            outcome = await self.verifier(
                attempt.round_index * 1000 + attempt.sample_index, attempt.source
            )
        except Exception as exc:  # verifier boundary
            attempt.error = f"verifier_error: {type(exc).__name__}: {exc}"
            return
        result.verification_time += float(getattr(outcome, "verification_time", 0.0) or 0.0)
        if getattr(outcome, "is_valid", False):
            attempt.verified = True
            return
        details = getattr(outcome, "error_details", None) or {}
        attempt.error = format_lean_errors(
            attempt.source,
            str(getattr(outcome, "lean_output", "") or "")
            or str(details.get("error", "Lean rejected the proof")),
        )

    def _revision(
        self, attempt: CompletionAttempt, first_prompt: str, next_round: int
    ) -> Optional[CompletionAttempt]:
        if next_round > self.revisions or not attempt.source:
            return None
        if attempt.error.startswith(("duplicate_candidate", "model_error", "verifier_error")):
            return None
        prompt = REVISION_PROMPT.format(
            first_prompt=first_prompt,
            previous=attempt.source.rstrip() + "\n",
            errors=attempt.error[:6000],
        )
        return CompletionAttempt(next_round, attempt.sample_index, prompt)
