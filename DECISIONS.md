# Decisions

Each entry: what was decided, why, and what was given up.

## 1. PostgreSQL + pgvector, no separate vector database
Clauses, vectors, full-text index and traces live in one place and are written in
one transaction, so a vector can never exist without its clause. The corpus is a
few hundred chunks per document. *Given up:* features and scale of a dedicated
vector database.

## 2. No vector index (exact scan)
With a few hundred rows per version a sequential scan is fast and returns the exact
nearest neighbours. An HNSW index would add approximation, which would blur
the eval. *Revisit* when there are tens of thousands of chunks.

## 3. Split by clause, not by character count
A legal answer must cite a clause. If chunks cut across clauses, the citation is
wrong even when the text is right. *Given up:* uniform chunk size.

## 4. No LangChain / LlamaIndex
The retrieval flow is about 150 lines of SQL and Python. Owning it means every step
can be explained, tested and traced. *Given up:* ready-made integrations.

## 5. Page numbers of the DOCX are approximate
A DOCX has no fixed pages. Word stores `lastRenderedPageBreak` hints from its last
layout; this file has 29 of them (30 pages) while its own metadata says 33 pages.
We use the hints and mark these pages with `~`. *Rejected:* showing them as exact.

## 6. Embedding model: bge-m3 on Ollama
Open source, multilingual, 8K context (no clause is truncated), runs on a CPU.
The name is in `config.toml`; changing the dimension requires a schema change.

## 7. Refusals are errors, not silently rerouted
Claude can return `stop_reason: "refusal"`, and the API can retry on another model
(`fallbacks`). It is off here: an eval must know which model answered.

## 8. Traces and eval read the same data
The eval classifies failures from the trace row that the application writes, so
the eval measures the real pipeline and not a copy of it.
