#!/bin/bash
# Check the Anthropic API setup for the Claude arms without printing the key.
#   bash scripts/hpc/check_claude.sh            # key and model, then one tiny request (a few cents)
#   bash scripts/hpc/check_claude.sh --no-chat  # key and model only (free)
# On a compute node (do jobs there reach the internet?):
#   srun -p gpu64short --gres=gpu:1 -t 00:05:00 bash scripts/hpc/check_claude.sh --no-chat
#
# The key lives only in a private file, by default ~/.qedai/anthropic.env (mode 600):
#   ANTHROPIC_API_KEY=...                            (required)
#   CLAUDE_MODEL=claude-opus-5-5                     (optional; default Opus 5.5)
#   CLAUDE_BASE_URL=https://api.anthropic.com/v1     (optional)
# QEDAI talks to it with its own Anthropic-format client
# (backend/src/utils/anthropic_chat.py): x-api-key only, no temperature or top-p
# (Opus 5.5 rejects both), thinking left on, effort through output_config.

set -uo pipefail
export CLAUDE_ENV_FILE=${CLAUDE_ENV_FILE:-$HOME/.qedai/anthropic.env}
PY=${PY:-/scratch/$USER/envs/qedai/bin/python}
[ -f "$CLAUDE_ENV_FILE" ] || { echo "missing $CLAUDE_ENV_FILE (ANTHROPIC_API_KEY=...)"; exit 1; }
case "$(stat -c %a "$CLAUDE_ENV_FILE")" in
  600|400) ;;
  *) echo "$CLAUDE_ENV_FILE is readable by others; run: chmod 600 $CLAUDE_ENV_FILE"; exit 1 ;;
esac
set -a
. "$CLAUDE_ENV_FILE"
set +a
export CLAUDE_BASE_URL=${CLAUDE_BASE_URL:-https://api.anthropic.com/v1}
export CLAUDE_MODEL=${CLAUDE_MODEL:-claude-opus-5-5}
export CLAUDE_EFFORT=${CLAUDE_EFFORT:-high}
export QEDAI_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "ANTHROPIC_API_KEY is empty in $CLAUDE_ENV_FILE"; exit 1; }
export CLAUDE_CHECK_CHAT=1
[ "${1:-}" = "--no-chat" ] && CLAUDE_CHECK_CHAT=0

"$PY" - <<'PYCHECK'
import json
import os
import platform
import sys
import time
import urllib.error
import urllib.request

base = os.environ["CLAUDE_BASE_URL"].rstrip("/")
model = os.environ["CLAUDE_MODEL"]
key = os.environ["ANTHROPIC_API_KEY"]
headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json",
           "user-agent": "qedai-claude-check/1.0"}

request = urllib.request.Request(base + "/models/" + model, headers=headers)
try:
    with urllib.request.urlopen(request, timeout=30) as response:
        info = json.load(response)
except urllib.error.HTTPError as exc:
    detail = exc.read().decode("utf-8", "replace")[:300]
    hint = {401: "the key is refused", 403: "the key may not use this model", 404: "no such model id"}.get(exc.code, exc.reason)
    sys.exit("FAIL: %s/models/%s answered HTTP %d (%s): %s" % (base, model, exc.code, hint, detail))
except Exception as exc:
    sys.exit("FAIL: %s not reachable from %s: %s: %s" % (base, platform.node(), type(exc).__name__, exc))
print("ok: %s accepts the key on %s; model %s = %s" % (base, platform.node(), model, info.get("display_name", "?")))
if os.environ.get("CLAUDE_CHECK_CHAT") != "1":
    sys.exit(0)

# Exactly the client and settings the jobs use: no temperature, effort in the body.
import asyncio
sys.path.insert(0, os.environ["QEDAI_REPO"])
from backend.src.utils.anthropic_chat import AnthropicMessagesChat

chat = AnthropicMessagesChat(
    model=model, base_url=base, api_key=key, temperature=None, max_tokens=2048, timeout=300.0, max_retries=0,
    extra_body={"output_config": {"effort": os.environ["CLAUDE_EFFORT"]}},
)
started = time.time()
try:
    answer = asyncio.run(chat.ainvoke(
        [("system", "You are a careful assistant."), ("user", "Reply with the single word: ready")]
    ))
except Exception as exc:
    sys.exit("FAIL: request as QEDAI sends it: %s: %s" % (type(exc).__name__, str(exc)[:400]))
usage = getattr(answer, "usage_metadata", None) or {}
print("ok: QEDAI's client got %r in %.1fs; tokens in/out %s/%s; stop %s; served by %s" % (
    str(answer.content).strip()[:40], time.time() - started, usage.get("input_tokens"), usage.get("output_tokens"),
    answer.response_metadata.get("stop_reason"), answer.response_metadata.get("model")))
PYCHECK
