#!/bin/bash
# Prepare QED_LEAF as QEDAI's final gate (docs/QED_LEAF_GATE.md) on the cluster:
# clone or update the QED_LEAF checkout, check that the qedai venv can import it,
# pin a policy for one Lake project (its Lean toolchain and the digests of its
# build trees: minutes once for Mathlib, cached afterwards) and run one tiny proof
# through the gate.
#   bash scripts/hpc/prepare_qed_leaf.sh ~/QEDAI        # the miniF2F / ProofNet project
#   bash scripts/hpc/prepare_qed_leaf.sh ~/ProofBench   # ProofBench
# Prints the three variables the jobs need (QED_LEAF=record|require in run_compare.sbatch
# picks them up from $SCRATCH/qed-leaf by default).
set -euo pipefail
PROJECT=$(cd "${1:-$HOME/QEDAI}" && pwd)
QED_LEAF_REPO=${QED_LEAF_REPO:-https://github.com/vaibhav-baj/QED_LEAF.git}
SCRATCH=${SCRATCH_DIR:-/scratch/$USER}
PY=${PY:-$SCRATCH/envs/qedai/bin/python}
OUT=${QED_LEAF_OUT:-$SCRATCH/qed-leaf}
QEDAI_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$OUT"

# The checkout.  QED_LEAF is connected to QEDAI as the git submodule external/QED_LEAF,
# pinned to one commit; that is the default (initialised here when needed).  A standalone
# ~/QED_LEAF from before the submodule is used only while the submodule is not initialised.
SUBMODULE=$QEDAI_REPO/external/QED_LEAF
if [ -z "${QED_LEAF_DIR:-}" ]; then
  if [ -f "$SUBMODULE/qed_leaf/__init__.py" ] || [ ! -e "$HOME/QED_LEAF/.git" ]; then QED_LEAF_DIR=$SUBMODULE; else QED_LEAF_DIR=$HOME/QED_LEAF; fi
fi

# If the repository is private, the fetch over HTTPS needs a GitHub token with read
# access to it (a fine-grained token made in the account that owns the repo,
# "Contents: read" on QED_LEAF).  It comes from $GITHUB_TOKEN or from the private file
# ~/.qedai/github.env (mode 600, one line: GITHUB_TOKEN=...), never from an argument,
# the repository or a log: git reads it through a credential helper that prints the
# environment variable, so the token is neither in the process list nor in .git/config.
# With an SSH key registered at GitHub, QED_LEAF_REPO=git@github.com:vaibhav-baj/QED_LEAF.git
# (or `git config submodule.external/QED_LEAF.url` set to it) needs no token.
GITHUB_ENV=${GITHUB_ENV_FILE:-$HOME/.qedai/github.env}
if [ -z "${GITHUB_TOKEN:-}" ] && [ -f "$GITHUB_ENV" ]; then
  set -a; . "$GITHUB_ENV"; set +a
fi
GIT=(git)
case "$QED_LEAF_REPO" in
  https://*)
    if [ -n "${GITHUB_TOKEN:-}" ]; then
      export GITHUB_TOKEN
      # an empty value resets git's helper list, so a stored credential of another account is not tried first
      GIT=(git -c credential.helper= -c 'credential.helper=!f() { echo "username=x-access-token"; echo "password=$GITHUB_TOKEN"; }; f')
    fi ;;
esac
export GIT_TERMINAL_PROMPT=0        # fail at once instead of waiting for a password
fetch_failed() {
  echo "fetching QED_LEAF from $QED_LEAF_REPO failed. If the repository is private, write a token with read access"
  echo "to it into $GITHUB_ENV (mkdir -p ~/.qedai && chmod 700 ~/.qedai; GITHUB_TOKEN=... in the file; chmod 600),"
  echo "or use an SSH remote: QED_LEAF_REPO=git@github.com:vaibhav-baj/QED_LEAF.git bash $0 $PROJECT"
  exit 1
}
if [ "$QED_LEAF_DIR" = "$SUBMODULE" ]; then
  # the commit QEDAI is pinned to (git -c settings reach the submodule's clone through GIT_CONFIG_PARAMETERS)
  "${GIT[@]}" -C "$QEDAI_REPO" submodule update --init -- external/QED_LEAF || fetch_failed
elif [ ! -e "$QED_LEAF_DIR/.git" ]; then
  "${GIT[@]}" clone -q "$QED_LEAF_REPO" "$QED_LEAF_DIR" || fetch_failed
else
  "${GIT[@]}" -C "$QED_LEAF_DIR" pull -q --ff-only || echo "warning: could not update $QED_LEAF_DIR (kept the checkout as it is)"
fi
echo "QED_LEAF $(git -C "$QED_LEAF_DIR" rev-parse --short HEAD) in $QED_LEAF_DIR"
export PYTHONPATH="$QED_LEAF_DIR:$QEDAI_REPO${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -m qed_leaf --version
[ -f "$PROJECT/lean-toolchain" ] || { echo "$PROJECT has no lean-toolchain: not a Lake project"; exit 1; }
[ -d "$PROJECT/.lake/build/lib/lean" ] || [ -d "$PROJECT/.lake/packages" ] \
  || { echo "$PROJECT has no Lake build (.lake/): run lake build there first"; exit 1; }
command -v elan >/dev/null || echo "warning: elan not on PATH; QED_LEAF pins the toolchain through elan"

NAME=$(basename "$PROJECT")
POLICY=$OUT/$NAME.policy.json
echo "pinning $PROJECT into $POLICY (hashing Mathlib's build tree takes a few minutes the first time)"
"$PY" - "$PROJECT" "$POLICY" "$OUT/cache" <<'PYPIN'
import json
import sys
from pathlib import Path

from qed_leaf.integrations.vscode import policy_doc

project, policy, cache = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
doc = policy_doc(project, cache)
doc["description"] = (
    f"QEDAI final gate policy for {project}: its Lean pin and Lake build trees by digest; "
    "the target is set per candidate by backend/src/verifier/qed_leaf_gate.py."
)
# Roots are absolute: the gate writes its run policy elsewhere.
doc["dependencies"] = [{**d, "root": str((project / d["root"]).resolve())} for d in doc["dependencies"]]
doc["required_checkers"] = [
    "lean-build", "target-exists", "axiom-policy", "sorry-free", "statement-match", "definition-hole", "protected-audit",
]
doc["limits"] = {**doc.get("limits", {}), "wall_seconds": 900, "max_files": 4, "jobs": 1}
policy.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
print(f"policy {policy}: toolchain {doc['toolchain']}, {len(doc['dependencies'])} dependency tree(s): "
      + ", ".join(d["name"] for d in doc["dependencies"]))
PYPIN

echo "self-test: one small theorem through the gate"
QEDAI_QED_LEAF_POLICY=$POLICY QEDAI_QED_LEAF_DIR=$QED_LEAF_DIR QEDAI_QED_LEAF_OUTPUT=$OUT "$PY" - "$PROJECT" <<'PYTEST'
import sys
from pathlib import Path

from backend.src.verifier.qed_leaf_gate import QEDLeafGate

statement = "import Mathlib\n\ntheorem qedai_gate_selftest (n : ℕ) (h : 0 < n) : 1 ≤ n := by\n"
good = statement + "  omega\n"
bad = statement.replace("1 ≤ n", "2 ≤ n") + "  sorry\n"     # changed statement, open proof
gate = QEDLeafGate()
for label, proof in (("honest proof", good), ("changed statement + sorry", bad)):
    verdict = gate.check(proof, statement, "qedai_gate_selftest", Path(sys.argv[1]))
    print(f"  {label}: {verdict.status} in {verdict.seconds:.0f}s; checks {verdict.checks}; {verdict.reason[:200]}")
PYTEST

cat <<EOF

ready. The jobs read these (run_compare.sbatch sets them when QED_LEAF=record or require):
  QEDAI_QED_LEAF_POLICY=$POLICY
  QEDAI_QED_LEAF_DIR=$QED_LEAF_DIR
  QEDAI_QED_LEAF_OUTPUT=$OUT
Expected self-test: honest proof passed; changed statement + sorry failed (statement-match, sorry-free).
EOF
