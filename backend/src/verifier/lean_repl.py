"""Persistent Lean checker backed by the leanprover-community REPL.

A fresh ``lake env lean`` process re-imports Mathlib on every call, which
costs tens of seconds per check and makes the search-time verification in
DPPS and convergence matching infeasible within a benchmark time budget.
This module keeps a small pool of ``repl`` processes alive.  Each process
imports a header (the ``import`` lines of a candidate) once, and every later
check of a body under the same header reuses that environment in about a
second.

The REPL's JSON messages are rendered back into the text format of the Lean
command line (``file.lean:LINE:COL: error: ...``) so the existing output
parsers in DPPS and convergence matching keep working unchanged.

Only search-time checks use this path.  Final verification still runs the
unmodified source in a fresh process, so the trust boundary is unchanged.
"""

from __future__ import annotations

import asyncio
import atexit
import collections
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple


SYNTHETIC_PATH = "qedai_repl.lean"

# Longest reply line read from the REPL.  asyncio's default (64 KiB) is too
# small: Lean prints a large term or goal state on a single line, and a longer
# line used to escape the pool as a ValueError and abort the whole DPPS search.
REPL_LINE_LIMIT = 64 * 1024 * 1024


class LeanReplError(RuntimeError):
    """The REPL process died or answered with something that is not a result."""


class LeanReplReplyTooLong(LeanReplError):
    """A reply line exceeded ``REPL_LINE_LIMIT``; a fresh process would print it again."""


@dataclass(frozen=True)
class ReplCheck:
    """Outcome of checking one Lean source through the REPL."""

    returncode: int
    output: str
    timed_out: bool = False
    messages: Tuple[dict, ...] = ()
    elapsed: float = 0.0


def split_header(code: str) -> Tuple[str, str, int]:
    """Split a Lean source into its ``import`` header, its body and the body offset.

    The header holds only the leading ``import`` lines (blank lines between
    them are skipped).  The offset is the number of source lines before the
    body, so REPL line numbers can be mapped back onto the full source.
    """

    lines = code.replace("\r\n", "\n").split("\n")
    modules: List[str] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped.startswith("import "):
            module = stripped[len("import "):].strip()
            if module and module not in modules:
                modules.append(module)
        elif stripped:
            break
        index += 1
    body = "\n".join(lines[index:]).strip("\n")
    return "\n".join(f"import {module}" for module in canonical_modules(modules)), body, index


def canonical_modules(modules: Sequence[str]) -> List[str]:
    """Order-independent import set with redundant Mathlib submodules removed.

    ``import Mathlib`` already loads every ``Mathlib.*`` module, so a header
    that lists both would otherwise be a distinct cache key and cost another
    full Mathlib import for no change in the resulting environment.
    """

    unique = sorted(set(module.strip() for module in modules if module.strip()))
    if "Mathlib" in unique:
        unique = [module for module in unique if not module.startswith("Mathlib.")]
    return unique


def render_messages(
    messages: Sequence[dict],
    line_offset: int = 0,
    path: str = SYNTHETIC_PATH,
) -> Tuple[int, str]:
    """Render REPL messages as Lean command-line diagnostics.

    Returns ``(returncode, text)`` where the return code is 1 when any
    message has error severity, matching ``lean``'s exit status.
    """

    rendered: List[str] = []
    returncode = 0
    for message in messages:
        severity = str(message.get("severity", "error"))
        if severity == "error":
            returncode = 1
        position = message.get("pos") or {}
        line = int(position.get("line", 0) or 0) + line_offset
        column = int(position.get("column", 0) or 0)
        data = str(message.get("data", "")).rstrip()
        rendered.append(f"{path}:{line}:{column}: {severity}: {data}")
    return returncode, "\n".join(rendered)


class LeanReplProcess:
    """One REPL subprocess.  Callers serialise access through the pool."""

    def __init__(self, command: Sequence[str], cwd: Path, logger: logging.Logger):
        self.command = list(command)
        self.cwd = cwd
        self.logger = logger
        self.process: Optional[asyncio.subprocess.Process] = None
        self.header_envs: Dict[str, int] = {}
        self.commands_run = 0
        self.stderr_tail: Deque[str] = collections.deque(maxlen=40)
        self._stderr_task: Optional[asyncio.Task] = None

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def start(self) -> None:
        self.process = await asyncio.create_subprocess_exec(
            *self.command,
            cwd=str(self.cwd),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=REPL_LINE_LIMIT,
        )
        self._stderr_task = asyncio.ensure_future(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        assert self.process is not None and self.process.stderr is not None
        try:
            while True:
                line = await self.process.stderr.readline()
                if not line:
                    return
                self.stderr_tail.append(line.decode("utf-8", errors="replace").rstrip())
        except (asyncio.CancelledError, ValueError):
            return

    async def stop(self) -> None:
        process = self.process
        self.process = None
        self.header_envs.clear()
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            self._stderr_task = None
        if process is None or process.returncode is not None:
            return
        try:
            process.kill()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(process.wait(), timeout=10)
        except asyncio.TimeoutError:
            self.logger.warning("Lean REPL process did not exit after kill()")

    def kill_sync(self) -> None:
        process = self.process
        if process is not None and process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass

    async def command_json(self, payload: dict, timeout: float) -> dict:
        """Send one command and return its parsed reply.

        Raises ``asyncio.TimeoutError`` when the reply does not arrive in
        time (the caller must then discard this process, since a running
        Lean command cannot be cancelled) and ``LeanReplError`` when the
        process exits or replies with something that is not JSON.
        """

        if not self.alive or self.process is None or self.process.stdin is None:
            raise LeanReplError("Lean REPL process is not running")
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n"
        try:
            self.process.stdin.write(data)
            await self.process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            raise LeanReplError(f"Lean REPL stdin closed: {exc}") from exc
        reply = await asyncio.wait_for(self._read_reply(), timeout=timeout)
        self.commands_run += 1
        return reply

    async def _read_reply(self) -> dict:
        assert self.process is not None and self.process.stdout is not None
        buffer: List[str] = []
        while True:
            try:
                raw = await self.process.stdout.readline()
            except (ValueError, asyncio.LimitOverrunError) as exc:
                # The stream is now out of step with the replies: the caller
                # must discard this process.
                raise LeanReplReplyTooLong(
                    f"Lean REPL reply line longer than {REPL_LINE_LIMIT} bytes"
                ) from exc
            if not raw:
                tail = "\n".join(self.stderr_tail)
                raise LeanReplError(
                    "Lean REPL process exited unexpectedly"
                    + (f"\n{tail}" if tail else "")
                )
            line = raw.decode("utf-8", errors="replace")
            if line.strip():
                buffer.append(line)
                continue
            if not buffer:
                continue  # leading blank line
            text = "".join(buffer)
            try:
                reply = json.loads(text)
            except json.JSONDecodeError:
                # A blank line inside a reply is not expected, but keep
                # reading rather than mis-parse a partial object.
                buffer.append("\n")
                continue
            if not isinstance(reply, dict):
                raise LeanReplError(f"Unexpected Lean REPL reply: {text[:200]}")
            return reply


class LeanReplPool:
    """A pool of REPL processes shared by the search-time Lean checkers."""

    def __init__(
        self,
        command: Sequence[str],
        workspace_dir: Optional[str] = None,
        size: int = 2,
        max_commands: int = 200,
        header_timeout: float = 900.0,
    ) -> None:
        self.command = list(command)
        self.workspace_dir = Path(workspace_dir or ".").resolve()
        self.size = max(1, int(size))
        self.max_commands = max(1, int(max_commands))
        self.header_timeout = float(header_timeout)
        self.logger = logging.getLogger(__name__)
        self._idle: List[LeanReplProcess] = []
        self._all: List[LeanReplProcess] = []
        self._semaphore: Optional[asyncio.Semaphore] = None
        self.stats: Dict[str, int] = collections.Counter(
            checks=0, header_commands=0, restarts=0, timeouts=0, crashes=0
        )
        atexit.register(self._kill_all_sync)

    @classmethod
    def from_binary(cls, repl_binary: str, workspace_dir: Optional[str] = None, **kwargs) -> "LeanReplPool":
        """Run ``repl_binary`` inside the workspace's Lake environment."""

        return cls(["lake", "env", str(repl_binary)], workspace_dir=workspace_dir, **kwargs)

    def _kill_all_sync(self) -> None:
        for process in self._all:
            process.kill_sync()

    async def close(self) -> None:
        for process in list(self._all):
            await process.stop()
        self._all.clear()
        self._idle.clear()
        self.logger.info("Lean REPL pool closed: %s", dict(self.stats))

    async def _acquire(self, header: str = "") -> LeanReplProcess:
        # Prefer an idle process that already holds this header's environment.
        for index, candidate in enumerate(self._idle):
            if header in candidate.header_envs:
                return self._idle.pop(index)
        if self._idle:
            return self._idle.pop()
        process = LeanReplProcess(self.command, self.workspace_dir, self.logger)
        await process.start()
        self._all.append(process)
        return process

    async def _release(self, process: LeanReplProcess, healthy: bool) -> None:
        if healthy and process.alive and process.commands_run < self.max_commands:
            self._idle.append(process)
            return
        if process.alive and process.commands_run >= self.max_commands:
            self.stats["restarts"] += 1
        await process.stop()
        if process in self._all:
            self._all.remove(process)

    async def check(self, code: str, timeout: float) -> ReplCheck:
        """Check one Lean source and report Lean-style diagnostics."""

        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.size)
        started = time.perf_counter()
        header, body, offset = split_header(code)
        self.stats["checks"] += 1
        async with self._semaphore:
            for attempt in range(2):
                process = await self._acquire(header)
                healthy = True
                try:
                    reply = await self._run(process, header, body, timeout)
                except asyncio.TimeoutError:
                    healthy = False
                    self.stats["timeouts"] += 1
                    await self._release(process, healthy=False)
                    return ReplCheck(
                        -1,
                        f"{SYNTHETIC_PATH}:{offset + 1}:0: error: Lean REPL check timed out after {timeout:.0f}s",
                        timed_out=True,
                        elapsed=time.perf_counter() - started,
                    )
                except LeanReplError as exc:
                    healthy = False
                    self.stats["crashes"] += 1
                    await self._release(process, healthy=False)
                    if attempt == 0 and not isinstance(exc, LeanReplReplyTooLong):
                        self.logger.warning("Lean REPL failed, retrying with a fresh process: %s", exc)
                        continue
                    return ReplCheck(
                        1,
                        f"{SYNTHETIC_PATH}:{offset + 1}:0: error: {exc}",
                        elapsed=time.perf_counter() - started,
                    )
                else:
                    await self._release(process, healthy=healthy)
                messages = tuple(reply.get("messages") or ())
                returncode, output = render_messages(messages, offset)
                if "env" not in reply:
                    detail = str(reply.get("message") or reply)[:500]
                    output = (output + "\n" if output else "") + f"{SYNTHETIC_PATH}:{offset + 1}:0: error: {detail}"
                    returncode = 1
                return ReplCheck(
                    returncode,
                    output,
                    messages=messages,
                    elapsed=time.perf_counter() - started,
                )
        raise AssertionError("unreachable")

    async def _run(self, process: LeanReplProcess, header: str, body: str, timeout: float) -> dict:
        payload: dict = {"cmd": body}
        if header:
            env = process.header_envs.get(header)
            if env is None:
                self.stats["header_commands"] += 1
                reply = await process.command_json({"cmd": header}, timeout=max(timeout, self.header_timeout))
                if "env" not in reply:
                    return reply  # import failure: reported to the caller as diagnostics
                env = int(reply["env"])
                process.header_envs[header] = env
            payload["env"] = env
        return await process.command_json(payload, timeout=timeout)
