# QED_LEAF as the final gate (V2 stage 8)

`backend/src/verifier/qed_leaf_gate.py`.  QED_LEAF
(github.com/vaibhav-baj/QED_LEAF, private) is a fail-closed release gate for
Lean 4 proofs.  Lean's verdict says that a file compiles; the gate adds what a
clean compile does not say, from the elaborated declarations themselves:

| Checker | What it establishes |
|---|---|
| `statement-match` | The proved theorem has the statement of a protected copy the pipeline never edits (structural equality of the elaborated type, not of the text) |
| `definition-hole` | Every local definition the statement depends on is identical in the protected copy |
| `axiom-policy`, `sorry-free` | The axiom closure holds nothing beyond `propext`, `Quot.sound`, `Classical.choice`; this also catches `native_decide` |
| `protected-audit` | The statement itself rests on nothing unproved |
| `lean-build`, `target-exists` | The candidate compiles under the pinned toolchain and declares the target as a theorem |

The verdict is `passed`, `failed` or `inconclusive`.  Anything the gate cannot
establish (a missing toolchain, a dependency tree whose digest changed, a
timeout) is `inconclusive`, never a pass.

## How QEDAI calls it

For every proof that passed the benchmark's strict re-verification and axiom
check, the runner writes the proof as one module, the trusted statement with
`sorry` as the protected module, and a run policy with that one target, and
runs `python -m qed_leaf analyze --source … --protected … --policy … --local-trust`.
The run policy is the project's pinned policy (toolchain, build trees by
digest) with the target filled in; the report lands under
`QEDAI_QED_LEAF_OUTPUT`.

| Setting | Meaning |
|---|---|
| `--qed-leaf off` (default) | The gate does not run |
| `--qed-leaf record` | The verdict is recorded as `qed_leaf` in every record; solves are counted as before |
| `--qed-leaf require` | A solve counts only when the verdict is `passed`; failures get the category `qed_leaf_failed` or `qed_leaf_inconclusive` |

Environment: `QEDAI_QED_LEAF_POLICY` (the pinned policy, required),
`QEDAI_QED_LEAF_DIR` (the checkout, when the package is not installed),
`QEDAI_QED_LEAF_OUTPUT` (reports and cache), `QEDAI_QED_LEAF_PYTHON`,
`QEDAI_QED_LEAF_TIMEOUT` (wall seconds per Lean invocation, default 900).
`QEDAI_QED_LEAF` sets the runner's default mode.  In
`scripts/hpc/run_compare.sbatch`: `QED_LEAF=off|record|require`.

## The QED_LEAF checkout

QED_LEAF is connected to QEDAI as the git submodule `external/QED_LEAF`,
pinned to one commit of `github.com/vaibhav-baj/QED_LEAF` (`27aaf30`, QED_LEAF
0.1.0, on 2026-11-22).  A clone of QEDAI gets it with

```bash
git submodule update --init external/QED_LEAF
```

and that checkout is what the gate (`QEDLeafSettings.from_env`), the job
script and `prepare_qed_leaf.sh` use when `QEDAI_QED_LEAF_DIR` is unset; the
analyzer runs from it through `PYTHONPATH`, so nothing has to be installed
(`pip install -e external/QED_LEAF` adds the `qed-leaf` command; the package
has no dependencies).  A standalone `~/QED_LEAF` from before the submodule is
used only while the submodule is not initialised.  To move QEDAI to a newer
QED_LEAF: `git -C external/QED_LEAF pull`, re-run the test-suite, then commit
the new pin with `git add external/QED_LEAF` and re-pin the policies below
(the gate's verdicts are reproducible only for one QED_LEAF commit).

If the repository is private, the fetch over HTTPS needs a GitHub token with
read access to it (a fine-grained token created in the account that owns
QED_LEAF, permission "Contents: read" on that one repository).  The token
lives in `~/.qedai/github.env` (mode 600, one line `GITHUB_TOKEN=...`) or in
`$GITHUB_TOKEN`; `prepare_qed_leaf.sh` hands it to git through a credential
helper that prints the variable, so it appears neither in the process list,
nor in `.git/config`, nor in the job logs.  An SSH key registered at GitHub
works instead: `QED_LEAF_REPO=git@github.com:vaibhav-baj/QED_LEAF.git`, or
`git config submodule.external/QED_LEAF.url git@github.com:vaibhav-baj/QED_LEAF.git`.

```bash
mkdir -p ~/.qedai && chmod 700 ~/.qedai
read -rsp 'GitHub token (hidden): ' T && printf 'GITHUB_TOKEN=%s\n' "$T" > ~/.qedai/github.env && unset T && chmod 600 ~/.qedai/github.env
```

## Preparing a project (once)

```bash
bash scripts/hpc/prepare_qed_leaf.sh ~/QEDAI        # miniF2F and ProofNet
bash scripts/hpc/prepare_qed_leaf.sh ~/ProofBench   # ProofBench
```

The script fetches or updates the QED_LEAF checkout, pins a policy for the project
(`/scratch/$USER/qed-leaf/<project>.policy.json`: the project's Lean pin and
the digests of its Lake build trees; hashing Mathlib takes a few minutes the
first time and is cached by a file manifest afterwards) and runs two small
candidates through the gate: an honest proof (`passed`) and one with a changed
statement and a `sorry` (`failed`).  After a `lake build` in the project, run
the script again: a changed build tree makes every verdict `inconclusive`
until the digests are re-pinned.

## Cost and limits

* One gate run compiles the candidate and the protected module under the
  pinned toolchain and runs QED_LEAF's Lean adapter: comparable to one strict
  re-verification, plus a few seconds for the manifest check of the
  dependency trees.  It runs only on proofs that already passed Lean.
* The gate needs `elan` with the project's toolchain and the project's `.lake`
  build trees; it never fetches anything.
* Checks that need Linux Landlock (the sandboxed release Gate, external
  kernels) are not used here: this is QED_LEAF's analyzer, which the README
  calls "the same checkers without Lake or a sandbox".
* `statement-match` is exact up to elaboration: a correct proof of a
  differently worded statement fails it, which is the intended behaviour for
  a benchmark.
