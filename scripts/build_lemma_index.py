#!/usr/bin/env python3
"""Build PGTM's ChromaDB lemma index from Lean sources.

Typical full build, run from the QEDAI repository root after the pinned
Mathlib is available (``lake exe cache get``):

    # 1. Exact theorem names in QEDAI's pinned Lean/Mathlib environment.
    QEDAI_THEOREM_DUMP=data/lemma_corpus/pinned_env.jsonl \
        lake env lean scripts/lean/DumpTheorems.lean

    # 2. Extract, validate, embed, and upsert.
    python scripts/build_lemma_index.py \
        --mathlib-source /path/to/ProofBench/.lake/packages/mathlib \
        --pinned-env data/lemma_corpus/pinned_env.jsonl \
        --pinned-source .lake/packages/mathlib \
        --project-source /path/to/ProofBench=proofbench \
        --reset

See docs/PGTM_LEMMA_CORPUS.md for the record contract and options.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.src.vector_db import lean_corpus as corpus  # noqa: E402

COLLECTION_NAME = "mathematical_lemmas"


def _git_revision(path: Path) -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def _origin(label: str, path: Path) -> str:
    revision = _git_revision(path)
    return f"{label}@{revision}" if revision else label


def _project_spec(raw: str) -> Tuple[Path, str]:
    path_text, _, label = raw.partition("=")
    path = Path(path_text).expanduser().resolve()
    return path, (label or path.name.lower())


def _expand(patterns: Sequence[str]) -> List[Path]:
    paths: List[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise SystemExit(f"No files match {pattern!r}")
        paths.extend(Path(item) for item in matches)
    return paths


def build_records(args: argparse.Namespace, stats: corpus.CorpusStatistics) -> List[corpus.CorpusRecord]:
    records: List[corpus.CorpusRecord] = []

    environment = None
    if args.pinned_env:
        environment = corpus.load_environment_dump(_expand(args.pinned_env))
        stats.add("pinned_environment_theorems", len(environment))
        print(f"Loaded {len(environment)} theorems from the pinned environment dump")

    pinned_source_names = None
    if args.pinned_source:
        pinned_root = Path(args.pinned_source).resolve()
        started = time.time()
        pinned_source_names = {item.name for item in corpus.extract_tree(pinned_root, ["Mathlib"])}
        print(f"Parsed {len(pinned_source_names)} source declarations from the pinned Mathlib in {time.time() - started:.0f}s")

    mathlib_names: set = set()
    if args.mathlib_source:
        mathlib_root = Path(args.mathlib_source).resolve()
        origin = args.mathlib_origin or _origin("mathlib", mathlib_root)
        started = time.time()
        declarations = corpus.extract_tree(mathlib_root, ["Mathlib"])
        print(f"Parsed {len(declarations)} declarations from {mathlib_root} ({origin}) in {time.time() - started:.0f}s")
        mathlib_records = corpus.build_mathlib_records(
            declarations,
            origin=origin,
            environment=environment,
            environment_source_names=pinned_source_names,
            assume_compatible=args.assume_compatible,
            include_generated=not args.no_generated,
            statistics=stats,
        )
        mathlib_names = {record.lean_name for record in mathlib_records}
        records.extend(mathlib_records)

    # Earlier sources win: a project name already indexed from Mathlib or from a
    # previous --project-source is not indexed again under another origin.
    indexed_names = set(mathlib_names)
    for raw in args.project_source:
        path, label = _project_spec(raw)
        origin = _origin(label, path)
        declarations = corpus.extract_tree(path)
        print(f"Parsed {len(declarations)} declarations from project {path} ({origin})")
        project_records = corpus.build_project_records(
            declarations,
            origin=origin,
            exclude_names=indexed_names,
            statistics=stats,
        )
        indexed_names.update(record.lean_name for record in project_records)
        records.extend(project_records)

    if not args.no_samples:
        from backend.src.vector_db.lemma_retrieval import sample_lemmas_for_demo

        samples = corpus.informal_records(sample_lemmas_for_demo())
        stats.add("informal_samples", len(samples))
        records.extend(samples)

    deduplicated: List[corpus.CorpusRecord] = []
    seen = set()
    for record in records:
        if record.id in seen:
            stats.add("skipped_duplicate_id")
            continue
        seen.add(record.id)
        deduplicated.append(record)
    return deduplicated


def ingest(args: argparse.Namespace, records: Sequence[corpus.CorpusRecord]) -> int:
    from backend.src.vector_db.lemma_retrieval import LemmaRetriever

    retriever = LemmaRetriever(db_path=args.db_path, embedding_model_name=args.embedding_model)
    if args.reset:
        retriever.client.delete_collection(COLLECTION_NAME)
        retriever.collection = retriever.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"description": "Mathematical lemmas for proof assistance"},
        )
    batch_size = args.batch_size
    try:
        batch_size = min(batch_size, int(retriever.client.get_max_batch_size()))
    except Exception:
        pass

    started = time.time()

    def embed(texts: Sequence[str]):
        return retriever.embedding_model.encode(
            list(texts), batch_size=args.encode_batch_size, show_progress_bar=False
        )

    def progress(done: int, total: int) -> None:
        elapsed = max(1e-6, time.time() - started)
        rate = done / elapsed
        remaining = (total - done) / rate if rate else 0.0
        print(f"  ingested {done}/{total} ({rate:.0f}/s, ~{remaining / 60:.1f} min left)", flush=True)

    total = corpus.ingest_records(retriever.collection, embed, records, batch_size=batch_size, progress=progress)
    print(f"Collection '{COLLECTION_NAME}' now holds {retriever.collection.count()} records")
    return total


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mathlib-source", help="Directory containing Mathlib/ to index (e.g. ProofBench/.lake/packages/mathlib)")
    parser.add_argument("--mathlib-origin", help="Provenance label; defaults to mathlib@<git short rev>")
    parser.add_argument("--pinned-env", action="append", default=[], help="DumpTheorems.lean output (glob allowed, repeatable)")
    parser.add_argument("--pinned-source", help="Pinned Mathlib checkout (.lake/packages/mathlib); enables generated-lemma records")
    parser.add_argument("--assume-compatible", action="store_true", help="Without --pinned-env, trust source names as premises (only for the pinned Mathlib itself)")
    parser.add_argument("--no-generated", action="store_true", help="Skip attribute-generated environment theorems")
    parser.add_argument("--project-source", action="append", default=[], help="PATH[=LABEL] of a Lean project indexed as context only (repeatable)")
    parser.add_argument("--no-samples", action="store_true", help="Skip the eight informal demo lemmas")
    parser.add_argument("--corpus-out", default="data/lemma_corpus/corpus.jsonl", help="Where to write the validated corpus")
    parser.add_argument("--from-corpus", help="Ingest an existing corpus JSONL instead of extracting")
    parser.add_argument("--skip-ingest", action="store_true", help="Only write the corpus JSONL")
    parser.add_argument("--db-path", default="./data/vector_db", help="ChromaDB directory (AIConfig.vector_db_path)")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--reset", action="store_true", help="Drop the collection before ingesting")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--encode-batch-size", type=int, default=128)
    args = parser.parse_args(argv)

    stats = corpus.CorpusStatistics()
    if args.from_corpus:
        records = corpus.read_jsonl(Path(args.from_corpus))
    else:
        if not (args.mathlib_source or args.project_source or not args.no_samples):
            parser.error("Nothing to index")
        records = build_records(args, stats)
        corpus.validate_records(records)
        written = corpus.write_jsonl(records, Path(args.corpus_out))
        print(f"Wrote {written} validated records to {args.corpus_out}")

    kinds: dict = {}
    for record in records:
        kinds[record.kind] = kinds.get(record.kind, 0) + 1
    usable = sum(1 for record in records if record.premise_usable)
    print(json.dumps({"by_kind": kinds, "premise_usable": usable, "total": len(records), "extraction": stats.counts}, indent=2))

    if not args.skip_ingest:
        corpus.validate_records(records)
        ingest(args, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
