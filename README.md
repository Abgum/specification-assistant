# Tender Assistant (Şartname Asistanı)

Answers questions about Turkish public-works specifications and shows the clause each
answer rests on. The interface is in Turkish.

- **Ask.** A Turkish question gets an answer with its clause number and page. When the
  document has no answer, it says "Belgede bulamadım" (not found in the document).
- **Compare.** Two versions are compared clause by clause: added, removed, changed,
  renumbered. The model explains each change in one sentence.
- **Check an offer.** Lists the duties a supplier's offer does not mention, each with the
  clause that requires it. Uncertain cases are listed separately. A person decides.

![Comparison of two versions: an overview of all 51 articles with the changed ones marked](docs/images/compare.png)

Code does everything that code can decide: retrieval, source checks, clause matching and
diffs. The model only writes text, and what it writes is checked against its input.

## Run it

Requires Docker.

```bash
cp .env.example .env      # add ANTHROPIC_API_KEY
docker compose up
```

Open <http://localhost:8100>. The first start downloads the embedding model (about
1.2 GB) and indexes both documents on the CPU. That took about 6 minutes on the author's
laptop, not counting the Docker base images. Later starts skip it.

Without an API key, uploads, search traces and version differences work. Answers,
explanations and offer checks need the key and cost money.

### Develop

```bash
uv sync
docker compose up -d db ollama
uv run tender ingest            # index data/raw
uv run tender serve             # http://localhost:8100 (stop the app container first)
uv run pytest                   # fake model and embeddings, no cost
uv run tender eval retrieval    # free
uv run tender eval full         # PAID: prints the estimated cost and asks first
```

Model names, prices and retrieval settings are in [config.toml](config.toml).

## How it works

```mermaid
flowchart LR
  subgraph Ingest
    F[PDF / DOCX] --> H{hash known?}
    H -- no --> P[clauses<br/>madde / fıkra / bent] --> C[chunks] --> E[bge-m3<br/>on Ollama]
  end
  E --> DB[(PostgreSQL<br/>pgvector + full text)]

  subgraph Question
    Q[question] --> R[clause lookup<br/>+ vector + keyword<br/>merged by RRF]
    R --> M[Claude:<br/>answer + chunk ids]
    M --> V{ids were in<br/>the prompt?}
    V -- yes --> A[answer + clause + page]
    V -- no --> X[rejected]
  end
  DB --> R
  A --> T[(trace)]
  X --> T

  DB --> D[compare versions<br/>diff in code] --> M2[Claude explains the diff]
  DB --> O[duties in the specification] --> M3[Claude compares with the offer] --> K[code checks<br/>quotes and absence]
```

Every question leaves a trace at `/traces`: retrieved chunks with scores, model, tokens,
cost, time and outcome.

![Trace of one question: outcome, cost and the eight retrieved clauses with their ranks](docs/images/trace.png)

The eval reads the same traces to sort failures into stale data,
retrieval error and model error.

More detail: [docs/design.md](docs/design.md). Reasons and rejected options:
[DECISIONS.md](DECISIONS.md).

## Eval results

<!-- eval:start -->
Question set: 40 questions, **0 reviewed by a human**. The rest are drafts, so read the numbers as provisional.

| Search | recall@5 | MRR | Correct source | Correct refusal | Correct answer |
|---|---|---|---|---|---|
| Hybrid (RRF) | 0.95 | 0.85 | – | – | – |
| Vector only | 0.92 | 0.88 | – | – | – |
| Keyword only | 0.89 | 0.75 | – | – | – |

Retrieval: 2026-12-23, `bge-m3`, 33 questions that have an answer.
Source, refusal and answer columns need the paid run (`tender eval full`), which has **not been run yet**.
<!-- eval:end -->

Hybrid search is not a clear win: it finds slightly more of the expected clauses, while
vector search alone ranks them slightly higher. One question is worth 0.03, so these
differences are within noise.

The 40 questions are in [evals/questions.yaml](evals/questions.yaml): single clause,
several clauses, numbers and dates, version-dependent, and unanswerable.

## Known limits

- **Quality of the model's output is not measured yet.** The paid eval has not been run,
  so answers, refusals, change explanations and offer checks are tested with a fake model
  only. The same holds for resistance to instructions hidden in documents.
- **The question set is a draft** until a person has reviewed it (see the count above).
- **DOCX pages are approximate** and shown as `~12`. A DOCX file stores no fixed pages.
- **Scanned PDFs are refused.** There is no OCR.
- **The parser expects the "Madde 12 - (4) a)" structure** and was tested on two versions
  of one specification.
- **Offer checks cover duties found by a sentence pattern** (61 in the current version).
  Duties worded differently are missed.
- **No login.** The page is bound to localhost; do not expose it.

## Data

`data/raw/` holds two versions of the *Yapım İşleri Genel Şartnamesi* (General
Specification for Public Works), dated 2024-05-18 and 2026-05-13. The original source is
the Resmî Gazete (Official Gazette of Türkiye), as Annex 8 (Ek-8) of the *Yapım İşleri
İhaleleri Uygulama Yönetmeliği*. Only the Official Gazette text is authoritative.

The offers in `data/offers/` are invented for this project. They describe no real company,
person or tender.
