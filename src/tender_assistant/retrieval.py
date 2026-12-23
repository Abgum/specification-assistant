"""Question -> chunks: clause lookup, vector search, keyword search, fusion."""

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

from tender_assistant.clause_refs import find_clause_references
from tender_assistant.config import RetrievalSettings, SearchMode
from tender_assistant.db import Connection, many, one
from tender_assistant.domain import RetrievedChunk
from tender_assistant.providers.embedding import EmbeddingProvider
from tender_assistant.text import tr_lower

MAX_DIRECT_CHUNKS = 25
KEYWORD_PREFIX_LENGTH = 5


class DocumentNotFoundError(Exception):
    pass


@dataclass(frozen=True)
class Document:
    id: int
    spec_key: str
    title: str
    version_date: date


def find_document(
    connection: Connection, spec_key: str, version_date: date | None = None
) -> Document:
    """The requested version, or the newest one when no version is given."""
    row = one(
        connection,
        """SELECT id, spec_key, title, version_date FROM documents
           WHERE spec_key = %s AND version_date = coalesce(%s, version_date)
           ORDER BY version_date DESC LIMIT 1""",
        spec_key,
        version_date,
    )
    if row is None:
        raise DocumentNotFoundError(f"Belge bulunamadı: {spec_key} {version_date or ''}".strip())
    return Document(**row)


def retrieve(
    connection: Connection,
    embedder: EmbeddingProvider,
    question: str,
    document: Document,
    settings: RetrievalSettings,
    mode: SearchMode | None = None,
) -> list[RetrievedChunk]:
    """Chunks for the model, best first.

    Clauses named in the question come first; the rest is filled by the search.
    """
    mode = mode or settings.mode
    vector: dict[int, float] = {}
    keyword: dict[int, float] = {}
    if mode != "keyword":
        vector = vector_search(connection, embedder, question, document.id, settings.candidates)
    if mode != "vector":
        keyword = keyword_search(connection, question, document.id, settings.candidates)
    fused = reciprocal_rank_fusion([list(vector), list(keyword)], settings.rrf_k)
    direct = lookup_clauses(connection, question, document.id)

    limit = max(settings.context_chunks, len(direct))
    ordered = list(dict.fromkeys([*direct, *fused]))[:limit]
    rows = {
        row["id"]: row
        for row in many(
            connection,
            """SELECT c.id, c.document_id, d.version_date, c.number, c.title, c.page,
                      d.pages_are_approximate, c.body
               FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE c.id = ANY(%s)""",
            ordered,
        )
    }
    vector_rank = {chunk_id: rank for rank, chunk_id in enumerate(vector, start=1)}
    keyword_rank = {chunk_id: rank for rank, chunk_id in enumerate(keyword, start=1)}
    return [
        RetrievedChunk(
            chunk_id=chunk_id,
            document_id=rows[chunk_id]["document_id"],
            version_date=rows[chunk_id]["version_date"],
            number=rows[chunk_id]["number"],
            title=rows[chunk_id]["title"],
            page=rows[chunk_id]["page"],
            pages_are_approximate=rows[chunk_id]["pages_are_approximate"],
            text=rows[chunk_id]["body"],
            score=fused.get(chunk_id, 0.0),
            vector_rank=vector_rank.get(chunk_id),
            vector_score=vector.get(chunk_id),
            keyword_rank=keyword_rank.get(chunk_id),
            keyword_score=keyword.get(chunk_id),
            direct=chunk_id in direct,
        )
        for chunk_id in ordered
    ]


def lookup_clauses(connection: Connection, question: str, document_id: int) -> list[int]:
    """Chunks of the clauses whose number appears in the question."""
    ids: list[int] = []
    for reference in find_clause_references(question):
        rows = many(
            connection,
            """SELECT id FROM chunks
               WHERE document_id = %s AND (number = %s OR starts_with(number, %s))
               ORDER BY id""",
            document_id,
            reference,
            f"{reference}.",
        )
        ids.extend(row["id"] for row in rows)
    return list(dict.fromkeys(ids))[:MAX_DIRECT_CHUNKS]


def vector_search(
    connection: Connection,
    embedder: EmbeddingProvider,
    question: str,
    document_id: int,
    limit: int,
) -> dict[int, float]:
    """Chunk id -> cosine similarity, best first."""
    query: Any = np.array(embedder.embed([question])[0])
    rows = many(
        connection,
        """SELECT id, 1 - (embedding <=> %s) AS score FROM chunks
           WHERE document_id = %s ORDER BY embedding <=> %s, id LIMIT %s""",
        query,
        document_id,
        query,
        limit,
    )
    return {row["id"]: row["score"] for row in rows}


def keyword_search(
    connection: Connection, question: str, document_id: int, limit: int
) -> dict[int, float]:
    """Chunk id -> ts_rank, best first.

    The stems of the question are joined with OR. PostgreSQL's own helpers join
    them with AND, and a full question almost never matches a clause that way.

    The Turkish stemmer is inconsistent: "sigorta" -> sigor, "sigortası" -> sigortas,
    "sigortalar" -> sigorta. So a stem is cut to its first letters and matched as a
    prefix, which brings the inflected forms back together.
    Rank normalisation 1 divides by the logarithm of the length, so long clauses
    do not win only because they contain more words.
    """
    rows = many(
        connection,
        """WITH question AS (
               SELECT string_agg(
                          CASE WHEN length(lexeme) < 3 THEN quote_literal(lexeme)
                               ELSE quote_literal(left(lexeme, %s)) || ':*' END,
                          ' | ')::tsquery AS query
               FROM unnest(to_tsvector('turkish', %s))
           )
           SELECT id, ts_rank(tsv, query, 1) AS score FROM chunks, question
           WHERE document_id = %s AND tsv @@ query
           ORDER BY score DESC, id LIMIT %s""",
        KEYWORD_PREFIX_LENGTH,
        tr_lower(question),
        document_id,
        limit,
    )
    return {row["id"]: row["score"] for row in rows}


def reciprocal_rank_fusion(rankings: list[list[int]], k: int) -> dict[int, float]:
    """Score each id with the sum of 1 / (k + rank) over the rankings, best first.

    Ranks are used because cosine similarity and ts_rank have different scales.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    return dict(sorted(scores.items(), key=lambda item: (-item[1], item[0])))
