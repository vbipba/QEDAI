# PGTM lemma corpus

PGTM (Step 3) retrieves premises from the ChromaDB collection
`mathematical_lemmas` at `AIConfig.vector_db_path` (default `./data/vector_db`).
Until this corpus existed the collection was empty, so PGTM returned no lemmas,
DPPS generated no lemma-based tactics, and PGTM's bandit had nothing to rank.

`scripts/build_lemma_index.py` fills the collection from Lean sources and keeps
the two contracts the downstream steps rely on.

## Record contract

DPPS turns every candidate whose id is a Lean identifier into
`exact <id>`, `apply <id>`, `rw [<id>]` and `simpa using <id>`. PGTM turns every
candidate `source` of the form `Mathlib.*` into an `import` line. A wrong id
wastes a Lean call; a wrong module breaks the subgoal preflight.

| Kind | Id | Source | DPPS premise | Import |
|---|---|---|---|---|
| `mathlib` | exact Lean name | pinned module | yes | yes |
| `mathlib_generated` | exact Lean name | pinned module | yes | yes |
| `mathlib_context` | `context:<name>` | `<origin>:<module>` | no | no |
| `project` | `context:<origin>:<name>` | `<origin>:<module>` | no | no |
| `informal` | `informal:<id>` | original label | no | no |

Context-only records are still retrieved and shown to the LLM in the DPPS
action prompt and as autoformalization exemplars. Their ids contain `:`, which
DPPS's identifier filter rejects, and their sources never start with
`Mathlib.`, which PGTM's import filter requires. `validate_records` enforces
both rules before anything is written.

* **`mathlib`**: a theorem or lemma declared in the indexed Mathlib source whose
  exact name exists in the pinned Lean environment. The import comes from the
  pinned environment, so a lemma that moved between Mathlib versions still
  imports correctly.
* **`mathlib_generated`**: a theorem that exists in the pinned environment but
  has no source declaration, in a module the indexed source also contains.
  These are `@[to_additive]` twins such as `add_comm`, `@[simps]` lemmas,
  `ext_iff` and similar. Constructor boilerplate (`injEq`, `sizeOf_spec`) is
  skipped.
* **`mathlib_context`**: a source name the pinned environment does not have,
  usually because it was renamed or removed between versions.
* **`project`**: theorems from Lean projects QEDAI's Lake workspace does not
  import, such as ProofBench.
* **`informal`**: the eight natural-language demo lemmas in
  `sample_lemmas_for_demo`.

Private, deprecated and compiler-internal declarations are never indexed.

## Building the index

Prerequisite: the pinned Mathlib in the Lake workspace.

```text
lake exe cache get
```

1. Dump the exact theorem names of the pinned environment. This loads all of
   Mathlib once per shard; two shards take about ten minutes on a 14-thread
   machine.

   ```text
   QEDAI_THEOREM_DUMP=data/lemma_corpus/pinned_env.0.jsonl QEDAI_DUMP_SHARDS=2 QEDAI_DUMP_SHARD=0 \
       lake env lean scripts/lean/DumpTheorems.lean
   QEDAI_THEOREM_DUMP=data/lemma_corpus/pinned_env.1.jsonl QEDAI_DUMP_SHARDS=2 QEDAI_DUMP_SHARD=1 \
       lake env lean scripts/lean/DumpTheorems.lean
   ```

2. Extract, validate, embed and upsert.

   ```text
   python scripts/build_lemma_index.py \
       --mathlib-source /path/to/ProofBench/.lake/packages/mathlib \
       --pinned-env "data/lemma_corpus/pinned_env.*.jsonl" \
       --pinned-source .lake/packages/mathlib \
       --project-source /path/to/ProofBench=proofbench \
       --reset
   ```

The builder writes the validated corpus to `data/lemma_corpus/corpus.jsonl`.
`--from-corpus` re-embeds an existing corpus without Lean or the source trees,
and `--skip-ingest` stops after writing it. Upserts are idempotent; `--reset`
drops stale records first.

Without `--pinned-env`, Mathlib names are indexed as context only. Pass
`--assume-compatible` only when `--mathlib-source` is the pinned Mathlib itself,
for example `.lake/packages/mathlib` inside the Docker image.

`data/vector_db/` and `data/lemma_corpus/` are git-ignored. Docker Compose
mounts `./data` into the container, so an index built on the host is used by
the API, the UI and the miniF2F benchmark service. `.dockerignore` keeps the
index out of the image itself.

## Retrieval thresholds

`LemmaRetriever` scores a hit as `1 / (1 + d)`, where `d` is the squared L2
distance between unit embeddings, so a score `s` corresponds to cosine
similarity `1 - (1/s - 1) / 2`.

| Setting | Default | Used by |
|---|---:|---|
| `similarity_threshold` | 0.7 | `retrieve_lemmas`, i.e. autoformalization few-shot exemplars |
| `premise_similarity_threshold` (`QEDAI_PREMISE_SIMILARITY_THRESHOLD`) | 0.4 | `batch_retrieve`, i.e. PGTM and the DPPS stagnation refresh |

Measured on 60 miniF2F test problems against the corpus below, using the NL
and formal queries PGTM issues:

| Query | Median score, rank 1 / 5 / 20 | Queries with no hit at 0.7 / 0.45 / 0.4 |
|---|---|---|
| natural language | 0.462 / 0.443 / 0.428 | 60 / 20 / 0 |
| formal statement | 0.519 / 0.502 / 0.484 | 60 / 0 / 0 |

No query reaches 0.7, so premise retrieval with the exemplar threshold returns
nothing and PGTM marks every subgoal as a retrieval gap. A floor of 0.4
(cosine about 0.25) keeps the ranked top-k, which PGTM fuses with reciprocal
rank fusion, and drops only unrelated text. Autoformalization keeps 0.7 because
it presents retrieved records as worked problem-to-Lean examples, which theorem
headers and informal lemmas are not.

## Current build

Built on 2026-10-22 from ProofBench's vendored Mathlib (`mathlib@5e932f97dd`,
Lean v4.29.1) checked against QEDAI's pinned Mathlib (`49c95ed`, Lean
v4.30.0-rc2), plus `vaibhav-baj/ProofBench@bfa134f` and the eight demo lemmas.

| Kind | Records |
|---|---:|
| `mathlib` | 173,262 |
| `mathlib_generated` | 57,569 |
| `mathlib_context` | 1,687 |
| `project` | 2,723 |
| `informal` | 8 |
| **Total** | **235,249** |

Of 177,440 source declarations, 1,485 private and 1,005 deprecated ones were
skipped. 230,831 records are usable as DPPS premises. The pinned environment
dump held 248,926 theorems. Embedding and ingestion took 66 minutes on CPU and
the ChromaDB directory is 1.1 GB.

## Limits

* Only `Mathlib.*` modules are indexed. Lean core and Batteries lemmas such as
  `Nat.succ_le_of_lt` are not; widening the module filter in
  `DumpTheorems.lean` and adding their source trees would include them.
* Signatures come from source text. Section `variable` binders are not
  repeated in the stored statement, although the Lean name is exact.
* `all-MiniLM-L6-v2` is a general-purpose sentence embedding. It ranks lexically
  similar lemmas well (`add_sq` for an `a ^ 2 + b ^ 2` goal) but also returns
  surface matches. A Lean-specific premise-selection embedding would need a
  re-embed with `--from-corpus` and a re-measured threshold.
