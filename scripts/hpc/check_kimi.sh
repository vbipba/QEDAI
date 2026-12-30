#!/bin/bash
# Check the Kimi API setup without printing the key.
#   bash scripts/hpc/check_kimi.sh            # endpoint, key, model, one tiny request (a few cents)
#   bash scripts/hpc/check_kimi.sh --no-chat  # endpoint, key and model only (free)
# On a compute node (do jobs there reach the internet?):
#   srun -p gpu64short --gres=gpu:1 -t 00:05:00 bash scripts/hpc/check_kimi.sh --no-chat
#
# The key lives only in a private file, by default ~/.qedai/kimi.env:
#   KIMI_API_KEY=...                                  (required; OpenMathOS: the team key, nuc_ak_...)
#   KIMI_BASE_URL=https://os.openmathmodel.org/v1     (optional; default: the OpenMathOS gateway)
#   KIMI_MODEL=claude-openmathos-k3-1-pro             (optional; the gateway's name for Kimi K3.1 Pro)
#   KIMI_API_FORMAT=anthropic                         (optional; anthropic or openai)
# With a key from Moonshot itself: KIMI_BASE_URL=https://api.moonshot.ai/v1, KIMI_MODEL=kimi-k3.1-pro,
# KIMI_API_FORMAT=openai.
# With the team key, the OpenMathOS gateway serves Kimi only in Anthropic format
# (/v1/messages); /v1/chat/completions answered 404 "model not found or disabled"
# (2026-11-22).  QEDAI then uses its Anthropic-format client
# (backend/src/utils/anthropic_chat.py), which is what this check calls.

set -uo pipefail
export KIMI_ENV_FILE=${KIMI_ENV_FILE:-$HOME/.qedai/kimi.env}
PY=${PY:-/scratch/$USER/envs/qedai/bin/python}
[ -f "$KIMI_ENV_FILE" ] || { echo "missing $KIMI_ENV_FILE (KIMI_API_KEY=...)"; exit 1; }
case "$(stat -c %a "$KIMI_ENV_FILE")" in
  600|400) ;;
  *) echo "$KIMI_ENV_FILE is readable by others; run: chmod 600 $KIMI_ENV_FILE"; exit 1 ;;
esac
set -a
. "$KIMI_ENV_FILE"
set +a
export KIMI_BASE_URL=${KIMI_BASE_URL:-https://os.openmathmodel.org/v1}
export KIMI_MODEL=${KIMI_MODEL:-claude-openmathos-k3-1-pro}
# anthropic (default: the OpenMathOS gateway serves Kimi only on /v1/messages) or openai
export KIMI_API_FORMAT=${KIMI_API_FORMAT:-anthropic}
# QEDAI's own client is tested, from the checkout this script belongs to.
export QEDAI_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[ -n "${KIMI_API_KEY:-}" ] || { echo "KIMI_API_KEY is empty in $KIMI_ENV_FILE"; exit 1; }
export KIMI_CHECK_CHAT=1
[ "${1:-}" = "--no-chat" ] && KIMI_CHECK_CHAT=0

"$PY" - <<'PYCHECK'
import json
import os
import platform
import sys
import time
import urllib.error
import urllib.request

base = os.environ["KIMI_BASE_URL"].rstrip("/")
model = os.environ["KIMI_MODEL"]
# Bearer for OpenAI-format routes; x-api-key in case the gateway's model list is
# Anthropic-style.  Both go to the same host, never anywhere else.
key = os.environ["KIMI_API_KEY"]
headers = {
    "Authorization": "Bearer " + key,
    "x-api-key": key,
    "anthropic-version": "2023-06-01",
    "Content-Type": "application/json",
    # The gateway sits behind Cloudflare, which rejects urllib's default
    # User-Agent with "error code: 1010" (HTTP 403) before the key is looked at.
    # QEDAI's prover client (the OpenAI library) is not affected.
    "User-Agent": "qedai-kimi-check/1.0",
}


def call(path, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(base + path, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


try:
    listing = call("/models", timeout=30)
except urllib.error.HTTPError as exc:
    detail = exc.read().decode("utf-8", "replace")[:300]
    hint = "the key is wrong, or belongs to another service than KIMI_BASE_URL" if exc.code in (401, 403) else exc.reason
    sys.exit(f"FAIL: {base}/models answered HTTP {exc.code} ({hint}): {detail}")
except Exception as exc:
    sys.exit(f"FAIL: {base} not reachable from {platform.node()}: {type(exc).__name__}: {exc}")
models = [item.get("id", "") for item in listing.get("data", [])]
if models and model not in models:
    sys.exit(f"FAIL: {base} accepts the key but does not list {model}; it lists: {', '.join(models)[:400]}")
print(f"ok: {base} accepts the key on {platform.node()}; model {model} {'listed' if models else '(no model list returned)'}")
if os.environ.get("KIMI_CHECK_CHAT") != "1":
    sys.exit(0)

if os.environ.get("KIMI_API_FORMAT", "anthropic").lower() == "anthropic":
    # Exactly the client and settings QEDAI's jobs use for Kimi (prover and sketch
    # roles): Anthropic format, temperature 1.0, system prompt, 4096-token reply.
    import asyncio
    sys.path.insert(0, os.environ["QEDAI_REPO"])
    from backend.src.utils.anthropic_chat import AnthropicMessagesChat

    chat = AnthropicMessagesChat(
        model=model, base_url=base, api_key=key, temperature=1.0, max_tokens=4096, timeout=300.0, max_retries=0,
    )
    started = time.time()
    try:
        answer = asyncio.run(chat.ainvoke(
            [("system", "You are a careful assistant."), ("user", "Reply with the single word: ready")]
        ))
    except Exception as exc:
        sys.exit(f"FAIL: Anthropic-format request as QEDAI sends it: {type(exc).__name__}: {str(exc)[:400]}")
    usage = getattr(answer, "usage_metadata", None) or {}
    print(
        f"ok: QEDAI's Anthropic-format client got {str(answer.content).strip()[:40]!r} in {time.time() - started:.1f}s; "
        f"reasoning returned separately: {'yes' if answer.additional_kwargs.get('reasoning_content') else 'no'}; "
        f"tokens in/out {usage.get('input_tokens')}/{usage.get('output_tokens')}; "
        f"stop {answer.response_metadata.get('stop_reason')}"
    )
    sys.exit(0)

# The chat request goes through the OpenAI library with the headers and sampling
# settings QEDAI's clients use (bearer token plus x-api-key, temperature 1.0,
# top-p 0.95), so a pass here means the benchmark jobs can call the model too.
try:
    from openai import OpenAI
except ImportError:
    sys.exit(f"FAIL: the openai library is not installed for {sys.executable}")
client = OpenAI(base_url=base, api_key=key, default_headers={"x-api-key": key}, max_retries=0, timeout=300)
started = time.time()
try:
    reply = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with the single word: ready"}],
        max_tokens=4096,
        temperature=1.0,
        top_p=0.95,
    )
except Exception as exc:
    print(f"FAIL: chat request as QEDAI sends it: {type(exc).__name__}: {str(exc)[:300]}")
    # Which route and which model name work?  A few tiny requests, results only.
    print("diagnosis:")
    openai_ids = []
    try:
        openai_ids = sorted(item.id for item in client.models.list())
        print(f"  OpenAI-format model list ({len(openai_ids)}): {', '.join(openai_ids)[:900]}")
    except Exception as list_exc:
        print(f"  OpenAI-format model list failed: {type(list_exc).__name__}: {str(list_exc)[:200]}")
    if sorted(models) != openai_ids:
        print(f"  model list with Anthropic headers ({len(models)}): {', '.join(sorted(models))[:900]}")
    family = [m for m in dict.fromkeys(openai_ids + models) if m != model and ("k3" in m.lower() or "kimi" in m.lower())]
    working = []
    for candidate in family[:4]:
        try:
            client.chat.completions.create(
                model=candidate, messages=[{"role": "user", "content": "Reply with the single word: ready"}],
                max_tokens=4096, temperature=1.0, top_p=0.95,
            )
            working.append(candidate)
            print(f"  chat with {candidate}: ok")
        except Exception as other:
            print(f"  chat with {candidate}: {type(other).__name__}: {str(other)[:160]}")
    anthropic_ok = False
    try:
        answer = call("/messages", {
            "model": model, "max_tokens": 4096,
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
        }, timeout=300)
        text = "".join(block.get("text", "") for block in answer.get("content", []) if isinstance(block, dict))
        kinds = sorted({block.get("type", "?") for block in answer.get("content", []) if isinstance(block, dict)})
        anthropic_ok = True
        print(f"  Anthropic-format /messages with {model}: ok, answered {text.strip()[:40]!r}, blocks {kinds}, usage {answer.get('usage')}")
    except urllib.error.HTTPError as http:
        print(f"  Anthropic-format /messages with {model}: HTTP {http.code}: {http.read().decode('utf-8', 'replace')[:200]}")
    except Exception as other:
        print(f"  Anthropic-format /messages with {model}: {type(other).__name__}: {str(other)[:200]}")
    if working:
        print(f"conclusion: set KIMI_MODEL={working[0]} in {os.environ.get('KIMI_ENV_FILE', 'the key file')}")
    elif anthropic_ok:
        print("conclusion: the gateway serves this model only in Anthropic format; QEDAI's clients need that format")
    else:
        print("conclusion: no route serves this model for this key; is it enabled for the team?")
    sys.exit(1)
message = reply.choices[0].message
extra = getattr(message, "model_extra", None) or {}
reasoning = getattr(message, "reasoning_content", None) or extra.get("reasoning_content") or extra.get("reasoning")
usage = reply.usage
print(
    f"ok: chat answered {(message.content or '').strip()[:40]!r} in {time.time() - started:.1f}s; "
    f"reasoning returned separately: {'yes' if reasoning else 'no'}; "
    f"tokens in/out {getattr(usage, 'prompt_tokens', None)}/{getattr(usage, 'completion_tokens', None)}"
)
PYCHECK
