import Mathlib

/-!
# QEDAI theorem dump for PGTM retrieval

Writes every public, non-deprecated, non-internal theorem whose defining module
is part of `Mathlib` in the *current Lake environment* as one JSON object per
line:

```json
{"name": "Nat.succ_le_of_lt", "module": "Mathlib.Order.Basic", "type": "...", "doc": "..."}
```

Because the dump is read from the compiled environment, it contains exactly the
names QEDAI's pinned Lean/Mathlib can elaborate, including declarations that
attributes generate without a source declaration (`@[to_additive]` twins,
`@[simps]` lemmas, `ext_iff`, ...).

Run from the QEDAI Lake workspace root:

```text
QEDAI_THEOREM_DUMP=data/lemma_corpus/pinned_env.jsonl lake env lean scripts/lean/DumpTheorems.lean
```

Optional environment variables:

* `QEDAI_DUMP_SHARDS` / `QEDAI_DUMP_SHARD` split the work by module index so
  several Lean processes can run in parallel.
* `QEDAI_DUMP_LIMIT` stops after that many theorems (for timing runs).
* `QEDAI_DUMP_DOCS=1` adds docstrings from the environment. It is off by
  default because the lookup costs about 35 ms per theorem; the index builder
  takes docstrings from the source tree instead.
-/

open Lean Meta Elab Command

namespace QEDAI.TheoremDump

def envNat (name : String) (default : Nat) : IO Nat := do
  return ((← IO.getEnv name).bind String.toNat?).getD default

def keep (env : Environment) (info : ConstantInfo) : Bool :=
  info matches .thmInfo _ &&
    !info.isUnsafe &&
    !info.name.isInternalDetail &&
    !isPrivateName info.name &&
    !Linter.isDeprecated env info.name

end QEDAI.TheoremDump

set_option maxHeartbeats 0 in
#eval show CommandElabM Unit from do
  let some path ← (IO.getEnv "QEDAI_THEOREM_DUMP" : IO (Option String))
    | throwError "Set QEDAI_THEOREM_DUMP to the output .jsonl path"
  let shards := max 1 (← QEDAI.TheoremDump.envNat "QEDAI_DUMP_SHARDS" 1)
  let shard ← QEDAI.TheoremDump.envNat "QEDAI_DUMP_SHARD" 0
  let limit ← QEDAI.TheoremDump.envNat "QEDAI_DUMP_LIMIT" 0
  let docs := (← QEDAI.TheoremDump.envNat "QEDAI_DUMP_DOCS" 0) != 0
  let env ← getEnv
  let moduleNames := env.header.moduleNames
  let handle ← IO.FS.Handle.mk path .write
  let (written, failed) ← liftTermElabM do
    let mut written := 0
    let mut failed := 0
    for h : idx in [0:env.header.moduleData.size] do
      if limit != 0 && written >= limit then break
      let module := moduleNames[idx]!
      unless module.getRoot == `Mathlib && idx % shards == shard do continue
      for info in env.header.moduleData[idx].constants do
        unless QEDAI.TheoremDump.keep env info do continue
        let type ← try
            pure (← ppExpr info.type).pretty
          catch _ =>
            failed := failed + 1
            pure (toString info.type)
        let doc ← if docs then pure ((← findDocString? env info.name).getD "") else pure ""
        let json := Json.mkObj [
          ("name", toJson info.name.toString),
          ("module", toJson module.toString),
          ("type", toJson type),
          ("doc", toJson doc)
        ]
        handle.putStrLn json.compress
        written := written + 1
    return (written, failed)
  handle.flush
  logInfo m!"QEDAI theorem dump: wrote {written} theorems ({failed} pretty-print fallbacks) to {path}"
