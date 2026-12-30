#!/usr/bin/env python3
"""Write every declaration name of a Lean project's environment, one per line.

Sketch-and-prove uses the file (QEDAI_NAME_INDEX) to answer Lean's "unknown
identifier" with the closest names that exist (backend/src/steps/grounding.py).
The names come from the compiled environment, not from source files, so they
are exactly what that project's Lean accepts, including generated
declarations (``@[to_additive]`` twins, ``@[simps]`` lemmas, ``ext_iff``, ...).
Internal, private and deprecated names are left out.

Build one index per Lean project, inside that project (Mathlib's .oleans must
be there already, ``lake exe cache get``):

    # miniF2F and ProofNet#: the QEDAI Lake project
    python scripts/build_name_index.py --project ~/QEDAI \\
        --output /scratch/$USER/name-index/qedai.txt

    # ProofBench: Mathlib plus the visible statement library.  The hidden
    # library ProofBench/Mathlib is never imported, and --exclude-module drops
    # its names should anything import it.
    python scripts/build_name_index.py --project ~/ProofBench \\
        --library ProofBench/Mathlib_Problems --exclude-module ProofBench.Mathlib \\
        --output /scratch/$USER/name-index/proofbench.txt

``--library`` modules that are not built yet are built first (``lake build``);
any that still fail are skipped and listed.  A ``.json`` file next to the
output records the project, toolchain, imports and count.  About 5 minutes and
3 GB of memory for Mathlib.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

DUMP = """
open Lean in
#eval show Elab.Command.CommandElabM Unit from do
  let some path ← (IO.getEnv "QEDAI_NAMES_OUT" : IO (Option String))
    | throwError "QEDAI_NAMES_OUT is not set"
  let env ← getEnv
  let handle ← IO.FS.Handle.mk path .write
  -- `: Nat` matters: on Lean 4.34 the `{written}` interpolation below would
  -- otherwise type the counter as MessageData (job 12959, ProofBench 4.34.1).
  let mut written : Nat := 0
  for (module, data) in env.header.moduleNames.zip env.header.moduleData do
    for name in data.constNames do
      if name.isInternalDetail || isPrivateName name || Linter.isDeprecated env name then
        continue
      handle.putStrLn s!"{module}\\t{name}"
      written := written + 1
  handle.flush
  logInfo s!"qedai-names: wrote {written} names"
"""

# Generated names no model writes by hand.
_GENERATED = re.compile(r"^(?:_|proof_\d+$|match_\d+$|eq_\d+$|inst[A-Z0-9])")


def module_names(project: Path, library: str) -> List[str]:
    """Module names of every .lean file under ``project / library``."""
    root = (project / library).resolve()
    if not root.is_dir():
        raise SystemExit(f"--library {library}: {root} is not a directory")
    modules = []
    for path in sorted(root.rglob("*.lean")):
        relative = path.resolve().relative_to(project.resolve()).with_suffix("")
        modules.append(".".join(relative.parts))
    return modules


def built(project: Path, module: str) -> bool:
    relative = Path(*module.split(".")).with_suffix(".olean")
    return any(
        (project / ".lake" / "build" / sub / relative).is_file() for sub in (Path("lib") / "lean", Path("lib"))
    )


def ensure_built(project: Path, modules: Sequence[str], timeout: float) -> Tuple[List[str], List[str]]:
    """``(built modules, skipped modules)`` after one ``lake build`` of the missing ones."""
    missing = [module for module in modules if not built(project, module)]
    if missing:
        print(f"building {len(missing)} library modules with lake build ...", flush=True)
        completed = subprocess.run(
            ["lake", "build", *missing], cwd=str(project), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, check=False,
        )
        if completed.returncode != 0:
            print((completed.stdout + completed.stderr)[-2000:], file=sys.stderr)
    ready = [module for module in modules if built(project, module)]
    return ready, [module for module in modules if module not in ready]


def excluded(module: str, prefixes: Iterable[str]) -> bool:
    parts = module.split(".")
    return any(parts[: len(prefix.split("."))] == prefix.split(".") for prefix in prefixes)


def keep(name: str) -> bool:
    return bool(name) and not any(_GENERATED.match(part) for part in name.split("."))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default=".", help="Lean (Lake) project root (default: current directory)")
    parser.add_argument("--import", dest="imports", action="append", default=None,
                        help="module to import (repeatable; default Mathlib)")
    parser.add_argument("--library", action="append", default=[],
                        help="directory under the project whose modules are all imported (repeatable)")
    parser.add_argument("--exclude-module", action="append", default=[],
                        help="drop names defined in modules with this prefix, e.g. ProofBench.Mathlib")
    parser.add_argument("--output", required=True, help="output file, one name per line")
    parser.add_argument("--timeout", type=float, default=3600.0, help="seconds for each Lean / Lake call")
    args = parser.parse_args(argv)

    project = Path(args.project).expanduser().resolve()
    if not any((project / name).is_file() for name in ("lakefile.lean", "lakefile.toml")):
        raise SystemExit(f"{project} has no lakefile; pass the Lean project root with --project")
    imports = list(dict.fromkeys(args.imports or ["Mathlib"]))
    skipped: List[str] = []
    for library in args.library:
        ready, missing = ensure_built(project, module_names(project, library), args.timeout)
        imports.extend(module for module in ready if module not in imports)
        skipped.extend(missing)
    if skipped:
        print(f"skipped {len(skipped)} library modules that do not build: " + ", ".join(skipped[:20]), file=sys.stderr)

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="qedai-names-", dir=str(output.parent)) as work:
        source = Path(work) / "QedaiNames.lean"
        source.write_text("".join(f"import {module}\n" for module in imports) + DUMP, encoding="utf-8")
        raw = Path(work) / "names.tsv"
        environment = dict(os.environ, QEDAI_NAMES_OUT=str(raw))
        completed = subprocess.run(
            ["lake", "env", "lean", str(source)], cwd=str(project), env=environment, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=args.timeout, check=False,
        )
        report = completed.stdout + completed.stderr
        if completed.returncode != 0 or "qedai-names: wrote" not in report or not raw.is_file():
            print(report[-4000:], file=sys.stderr)
            raise SystemExit(f"lake env lean failed in {project} (exit {completed.returncode})")
        names = []
        dropped_modules = 0
        for line in raw.read_text(encoding="utf-8").splitlines():
            module, _, name = line.partition("\t")
            if excluded(module, args.exclude_module):
                dropped_modules += 1
            elif keep(name):
                names.append(name)
    names = sorted(set(names))
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text("\n".join(names) + "\n", encoding="utf-8")
    temporary.replace(output)
    toolchain = (project / "lean-toolchain").read_text(encoding="utf-8").strip() if (project / "lean-toolchain").is_file() else ""
    meta = {
        "project": str(project), "lean_toolchain": toolchain, "imports": imports,
        "skipped_modules": skipped, "excluded_module_prefixes": args.exclude_module,
        "names": len(names), "names_from_excluded_modules": dropped_modules,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - started, 1),
    }
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{len(names)} names ({len(imports)} imports, {toolchain}) -> {output}  [{meta['seconds']} s]")
    if dropped_modules:
        print(f"dropped {dropped_modules} names defined in excluded modules {args.exclude_module}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
