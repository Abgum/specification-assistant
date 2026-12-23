# Design

## Goal

Answer Turkish questions about a public-works specification with a verifiable
clause and page, compare two versions of it, and check an offer against it.
Everything that can be decided by code is decided by code; the model writes text.

## Layout

```
config.toml               model names, prices, retrieval settings
src/tender_assistant/
  config.py               settings (config.toml + environment)
  domain.py               Clause, Chunk, RetrievedChunk: plain data, no I/O
  parsing/
    paragraphs.py         PDF / DOCX -> paragraphs with a page number
    clauses.py            paragraphs -> clauses (Madde / fıkra / bent)
    chunks.py             clauses -> chunks used for search
  text.py                 Turkish lower-casing, annotation removal
  providers/
    embedding.py          EmbeddingProvider: Ollama, fake
    llm.py                LLMProvider: Claude, fake
  schema.sql, db.py       tables and connection
  ingest.py               file -> hash check -> parse -> embed -> store
  clause_refs.py          "madde 12/4" in a question -> 12.4
  retrieval.py            clause lookup, vector, keyword, RRF
  prompting.py            document text as escaped JSON data
  answering.py            prompt, structured output, source verification
  tracing.py              one row per question
  compare.py              clause matching and diff; model explains the diff
  offers.py               requirement selection, model verdict, verification
  evals/                  dataset, metrics, judge, runner, report
  web/                    FastAPI app, Jinja templates, one style sheet, one script
  cli.py                  `tender ...` commands
```

## Clause numbers

The document writes `Madde 12 - (4)` and `a)`. We store `12.4` and `12.4.a`.
A *clause* is one fıkra (paragraph). A *chunk* is what we search: normally one
clause; a long clause is split at its bents, and every piece repeats the article
title and the clause's opening sentence.

## Flow: ingest

```
file -> sha256 -> already stored? stop
     -> paragraphs (text, page) -> clauses -> chunks -> embeddings -> one transaction
```

A PDF without a text layer raises `ScannedPdfError`. OCR is out of scope.

## Flow: question

```
question
  -> clause numbers in the question?  -> fetch those clauses first
  -> vector search (pgvector, cosine)  \
  -> keyword search (tsvector turkish) -> Reciprocal Rank Fusion -> top 8 chunks
  -> model returns {answerable, answer, used_chunk_ids}
  -> code checks every id was in the prompt; otherwise the answer is rejected
  -> trace row
```

Search covers the newest version of a specification unless a version is chosen.

## Flow: comparison and offer check

```
two versions -> pair clauses by wording -> word diff -> model explains one diff -> cached
                (code)                     (code)       (numbers it adds are rejected)

specification -> duty sentences (code) -> model verdict per duty -> code verifies quote / absence
              -> missing | to be checked | covered | not applicable, each with its clause
```

## Database

| table | purpose |
|---|---|
| `documents` | one row per file: `spec_key`, `version_date`, unique `sha256`, page info |
| `clauses` | one row per fıkra: number, title, page, full text. Used by comparison and offer check |
| `chunks` | searchable pieces: `embedding vector(1024)`, generated `tsv` (turkish) |
| `traces` | question, retrieved chunks with scores, model, tokens, cost, time, outcome |
| `change_explanations` | cached one-sentence explanations per pair of clauses |

"Current version" is computed as the latest `version_date` per `spec_key`. There
is no `is_current` flag that could go stale.

## Trust boundaries

* Document and offer text is data. It is sent JSON-encoded inside the user
  message, with `<` and `>` escaped so it cannot close the surrounding tag.
* The model has no tools, so an injected instruction can at most change text.
* The model's sources, quotes and numbers are checked against what it was given.

## Failure classes in the eval

Read from the trace, not guessed from the answer text, in this order:

1. **stale data**: a chunk from another version than expected was used
2. **retrieval error**: the right clause was not among the chunks given to the model
3. **model error**: the right clause was there and the result is still wrong
