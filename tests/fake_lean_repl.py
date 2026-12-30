"""A stand-in for the Lean REPL binary, used by tests/test_lean_repl.py.

Speaks the REPL's JSON protocol (commands and replies separated by blank
lines) and answers from the command text instead of running Lean.
"""

import json
import sys
import time


def reply(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=1) + "\n\n")
    sys.stdout.flush()


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    env = 0
    buffer = []
    for line in sys.stdin:
        if line.strip():
            buffer.append(line)
            continue
        if not buffer:
            continue
        command = json.loads("".join(buffer))
        buffer = []
        cmd = command.get("cmd", "")
        if cmd.lstrip().startswith("import"):
            sys.stderr.write("IMPORT\n")
            sys.stderr.flush()
            reply({"env": env})
            env += 1
            continue
        if "sleep_forever" in cmd:
            time.sleep(30)
        if "crash_now" in cmd:
            sys.stderr.write("fake panic\n")
            sys.stderr.flush()
            sys.exit(3)
        messages = []
        if "rfl" in cmd:
            messages.append({
                "severity": "error",
                "pos": {"line": 1, "column": 42},
                "endPos": {"line": 1, "column": 45},
                "data": "Tactic `rfl` failed: The left-hand side\n  a + b\nis not definitionally equal to the right-hand side\n  b + a\n\na b : ℕ\n⊢ a + b = b + a",
            })
        elif "skip" in cmd:
            messages.append({
                "severity": "error",
                "pos": {"line": 1, "column": 50},
                "endPos": {"line": 2, "column": 6},
                "data": "unsolved goals\na b : ℕ\n⊢ a + b = b + a",
            })
        elif "unknown_lemma" in cmd:
            messages.append({
                "severity": "error",
                "pos": {"line": 2, "column": 8},
                "endPos": {"line": 2, "column": 21},
                "data": "unknown identifier 'unknown_lemma'",
            })
        if "huge_output" in cmd:  # a goal state far beyond asyncio's 64 KiB line default
            messages.append({
                "severity": "info",
                "pos": {"line": 1, "column": 0},
                "endPos": {"line": 1, "column": 7},
                "data": "⊢ " + "x + " * 50000 + "x = x",
            })
        if "noisy" in cmd:
            messages.append({
                "severity": "warning",
                "pos": {"line": 1, "column": 0},
                "endPos": {"line": 1, "column": 7},
                "data": "declaration uses 'sorry'",
            })
        payload = {"env": env}
        if messages:
            payload["messages"] = messages
        reply(payload)
        env += 1


if __name__ == "__main__":
    main()
