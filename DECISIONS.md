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

## 9. Tried and dropped: prefix matching in keyword search
PostgreSQL's Turkish stemmer is inconsistent (`sigorta` -> `sigor`, `sigortası` ->
`sigortas`, `sigortalar` -> `sigorta`), so inflected forms miss each other. Cutting
stems to five letters and matching them as prefixes looked like the obvious fix.
Measured on the 33 answerable questions (2026-12-23):

| | keyword recall@5 | keyword MRR | hybrid recall@5 | hybrid MRR |
|---|---|---|---|---|
| plain stems | 0.89 | 0.75 | 0.95 | 0.85 |
| 5-letter prefixes | 0.85 | 0.75 | 0.95 | 0.86 |

No gain where it matters, so the simpler version stayed. One question is worth 0.03
here; differences this small are noise.

## 10. Judge only after the rule check
Rules (`must_include`) are free, repeatable and catch wrong numbers. The LLM judge
sees only answers that pass. *Given up:* an unusual but correct wording can fail a
rule; such cases are visible in the saved results.

## 11. The paid eval is a separate command
`tender eval full` builds the real prompts, prints the estimated cost and waits for a
"yes". CI never calls it.

## 12. Clauses of two versions are paired by wording, not by number
In the 2026 text two paragraphs of article 11 were deleted and the rest moved up. A
comparison by number would report every one of them as rewritten. Clauses are paired by
shared words (Dice similarity, best match first). The same number only lowers the
threshold, so a rewritten clause still counts as "changed". *Given up:* a clause that is
moved and rewritten at once is reported as removed plus added.

## 13. "Missing" in an offer needs two signals
The model says a duty is missing **and** names words to look for; code then checks that
none of them occur in the offer. "Covered" needs a literal quote that is really in the
offer. Everything else goes to a separate "to be checked" list. *Given up:* a shorter list
for the reader. A wrong "missing" is worse than one more item to look at.

## 14. Duties are selected with a plain pattern
A sentence counts when the contractor is the subject and it ends in a duty form
(`zorundadır`, `yükümlüdür`, ...). This yields 61 requirements in the current version and
the same list every time. *Given up:* duties worded differently are not checked. This
recall is not measured yet.

## 15. Vectors are reused between versions
Most clauses do not change between versions. A chunk with identical text and the same
embedding model takes the stored vector. On a CPU, embedding is the slowest step.

## 16. Server-rendered page, no JavaScript framework
A few forms and result lists do not need client state. Jinja escapes model and document
text by default, which also closes the HTML injection path. `static/app.js` only adds
convenience (filter, busy state); every form works without it. Fonts are served by the
application, so opening a page sends no request to a third party. *Given up:* streaming
answers.

## 17. Paid actions are visible
Explanations of differences are generated only on a button press and stored afterwards.
Buttons that always spend money for a whole document say so.
