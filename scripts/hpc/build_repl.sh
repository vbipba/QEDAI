#!/bin/bash
# Build the Lean REPL for the toolchain of one Lean project.
#   bash scripts/hpc/build_repl.sh ~/formal-conjectures
# Result: /scratch/$USER/lean-repl-<version>/.lake/build/bin/repl, which the
# job scripts pick automatically from the project's lean-toolchain.
#
# leanprover-community/repl has no tag for every Lean release.  The tag is the
# exact version if it exists, else the newest final release with the same
# major.minor (else the newest release candidate); its lean-toolchain is then
# set to the project's exact version, which the toolchain check requires.

set -euo pipefail
PROJECT=${1:?usage: build_repl.sh <lean-project-dir>}
SCRATCH=${SCRATCH_DIR:-/scratch/$USER}
VERSION=$(sed -E 's/.*:v?//' "$PROJECT/lean-toolchain" | tr -d '[:space:]')
DEST="$SCRATCH/lean-repl-$VERSION"
BIN="$DEST/.lake/build/bin/repl"
if [ -x "$BIN" ] && [ "$(sed -E 's/.*:v?//' "$DEST/lean-toolchain" | tr -d '[:space:]')" = "$VERSION" ]; then
  echo "REPL for $VERSION already built: $BIN"
  exit 0
fi

TAGS=$(git ls-remote --tags https://github.com/leanprover-community/repl.git | sed 's#.*refs/tags/##' | grep -v '\^{}')
MINOR=$(echo "$VERSION" | cut -d. -f1,2 | sed 's/\./\\./g')
if echo "$TAGS" | grep -qx "v$VERSION"; then
  TAG="v$VERSION"
else
  TAG=$(echo "$TAGS" | grep -E "^v$MINOR\.[0-9]+$" | sort -V | tail -1)
  [ -n "$TAG" ] || TAG=$(echo "$TAGS" | grep -E "^v$MINOR\." | sort -V | tail -1)
fi
[ -n "$TAG" ] || { echo "no REPL tag for Lean $VERSION"; exit 1; }
echo "Lean $VERSION: building REPL tag $TAG into $DEST"

rm -rf "$DEST"
git clone -q --branch "$TAG" --depth 1 https://github.com/leanprover-community/repl.git "$DEST"
echo "leanprover/lean4:v$VERSION" > "$DEST/lean-toolchain"
cd "$DEST"
PATH="$HOME/.elan/bin:$PATH" lake build
[ -x "$BIN" ] && echo "built $BIN" || { echo "REPL build did not produce $BIN"; exit 1; }
