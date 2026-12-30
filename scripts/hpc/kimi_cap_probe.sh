#!/bin/bash
# Does the Kimi gateway honour reply budgets above 32,768 tokens on real work?
#   bash scripts/hpc/kimi_cap_probe.sh               # one request, max_tokens 65536
#   bash scripts/hpc/kimi_cap_probe.sh 65536 131072  # one request per budget
#   PROBLEM=P035 bash scripts/hpc/kimi_cap_probe.sh  # a chosen ProofBench problem
# Sends the plain loop's first-draft prompt for a ProofBench problem on which the
# loop arm's replies were cut off (the first such problem in the loop-kimi results,
# or PROBLEM) with max_tokens set to each budget, and prints the stop reason and the
# output token count.  Reading the result:
#   stop max_tokens with about 32,768 output tokens on a larger budget -> the gateway
#     caps replies at 32k; stop end_turn with more than 32,768 tokens -> larger budgets
#     work; stop end_turn under 32,768 -> the reply fit, run again or pick a harder problem.
# The key comes from KIMI_ENV_FILE (default ~/.qedai/kimi.env) and is never printed.
# Runs on the login node (API only).  Cost: up to one reply budget per value, 10-30 min each.
set -u
SCRATCH=${SCRATCH_DIR:-/scratch/$USER}
PY=${PY:-$SCRATCH/envs/qedai/bin/python}
KIMI_ENV_FILE=${KIMI_ENV_FILE:-$HOME/.qedai/kimi.env}
QEDAI_REPO=${QEDAI_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
export PROOFBENCH_ROOT=${ROOT:-$HOME/ProofBench}
export LOOP_RESULTS=${LOOP_RESULTS:-$QEDAI_REPO/benchmark_results/proofbench/compare-calibration-v2/loop-kimi/attempts.jsonl}
export PROBLEM=${PROBLEM:-}
[ -f "$KIMI_ENV_FILE" ] || { echo "no key file $KIMI_ENV_FILE"; exit 1; }
set -a; . "$KIMI_ENV_FILE"; set +a
export KIMI_BASE_URL=${KIMI_BASE_URL:-https://os.openmathmodel.org/v1}
export KIMI_MODEL=${KIMI_MODEL:-claude-openmathos-k3-1-pro}
[ -n "${KIMI_API_KEY:-}" ] || { echo "KIMI_API_KEY missing in $KIMI_ENV_FILE"; exit 1; }
cd "$QEDAI_REPO" || exit 1
echo "Kimi $KIMI_MODEL at $KIMI_BASE_URL; budgets: ${*:-65536}"
exec "$PY" - "${@:-65536}" <<'PYEOF'
import asyncio, json, os, sys, time
sys.path.insert(0, os.getcwd())
from backend.src.steps.refinement import LOOP_FIRST_PROMPT, LOOP_SYSTEM_PROMPT
from backend.src.steps.whole_proof import CandidateRejected, extract_candidate, split_root
from backend.src.utils.anthropic_chat import AnthropicMessagesChat
from benchmarks.proofbench.dataset import load_problems

def cut_off_problem(path):
    """The first problem whose loop run found no compilable first draft."""
    try:
        for line in open(path, encoding="utf-8"):
            record = json.loads(line)
            if str(record.get("error_message", "")).startswith("Plain loop: no compilable first draft"):
                return str(record.get("problem_key", "")).rsplit("/", 1)[-1]
    except OSError:
        return ""
    return ""

wanted = os.environ.get("PROBLEM") or cut_off_problem(os.environ["LOOP_RESULTS"]) or "P035"
problems, _ = load_problems(os.environ["PROOFBENCH_ROOT"])
problem = next((p for p in problems if p.problem_id == wanted), None)
if problem is None:
    sys.exit(f"problem {wanted} not found under {os.environ['PROOFBENCH_ROOT']}")
root = split_root(problem.formal_source, problem.imports)
informal = problem.natural_language.strip()
prompt = LOOP_FIRST_PROMPT.format(
    informal=f"\nInformal statement: {informal}\n" if informal else "", statement=root.prompt_statement
)
print(f"problem {problem.problem_id} ({problem.difficulty_group}): {problem.name}; the loop's prompt, {len(prompt)} chars")

for value in sys.argv[1:]:
    cap = int(value)
    chat = AnthropicMessagesChat(
        model=os.environ["KIMI_MODEL"], base_url=os.environ["KIMI_BASE_URL"], api_key=os.environ["KIMI_API_KEY"],
        temperature=1.0, max_tokens=cap, timeout=3600.0, max_retries=0,
    )
    started = time.time()
    try:
        answer = asyncio.run(chat.ainvoke([("system", LOOP_SYSTEM_PROMPT), ("user", prompt)]))
    except Exception as exc:  # the gateway's refusal names its limit
        print(f"max_tokens {cap}: {type(exc).__name__}: {str(exc)[:300]}")
        continue
    usage = getattr(answer, "usage_metadata", None) or {}
    stop = answer.response_metadata.get("stop_reason")
    out = int(usage.get("output_tokens") or 0)
    text = str(answer.content)
    thinking = answer.additional_kwargs.get("reasoning_content") or ""
    try:
        extract_candidate(text, root.name)
        code = "a complete code block"
    except CandidateRejected as exc:
        code = str(exc).split(":", 1)[0]
    print(
        f"max_tokens {cap}: stop {stop}, output tokens {out}, text {len(text)} chars ({code}), "
        f"thinking {len(thinking)} chars, {time.time() - started:.0f} s"
    )
    if stop == "max_tokens" and out < cap - 512:
        print(f"  -> cut off well below the requested budget: the gateway caps replies at about {out} tokens")
    elif stop == "max_tokens":
        print("  -> the budget itself ran out: the gateway honoured it; a larger one is worth trying")
    elif out > 32768:
        print("  -> finished with more than 32,768 output tokens: budgets above 32k are honoured")
    else:
        print("  -> the reply fit under 32,768 tokens: no verdict on the cap; run again or pick a harder problem")
PYEOF
