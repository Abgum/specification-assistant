"""File -> clauses and chunks in the database."""

import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from tender_assistant.db import Connection, many, one
from tender_assistant.domain import Chunk
from tender_assistant.parsing.chunks import build_chunks
from tender_assistant.parsing.clauses import parse_clauses
from tender_assistant.parsing.errors import DocumentError
from tender_assistant.parsing.paragraphs import read_document
from tender_assistant.providers.embedding import EmbeddingProvider
from tender_assistant.text import tr_lower


@dataclass(frozen=True)
class IngestResult:
    document_id: int
    created: bool
    clause_count: int = 0
    chunk_count: int = 0


def ingest(
    connection: Connection,
    embedder: EmbeddingProvider,
    path: Path,
    *,
    spec_key: str,
    title: str,
    version_date: date,
    max_chars: int,
    filename: str | None = None,
) -> IngestResult:
    """Store a document. The same content is never processed twice.

    The one exception is a changed embedding model: old vectors cannot be compared
    with new ones, so the document is indexed again.
    """
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    existing = one(
        connection, "SELECT id, embedding_model FROM documents WHERE sha256 = %s", sha256
    )
    if existing and existing["embedding_model"] == embedder.model:
        return IngestResult(existing["id"], created=False)

    source = read_document(path)
    clauses = parse_clauses(source.paragraphs)
    chunks = build_chunks(clauses, max_chars)
    vectors = _embed(connection, embedder, chunks)

    with connection.transaction():
        if existing:
            connection.execute("DELETE FROM documents WHERE id = %s", (existing["id"],))
        elif one(
            connection,
            "SELECT 1 FROM documents WHERE spec_key = %s AND version_date = %s",
            spec_key,
            version_date,
        ):
            raise DocumentError(
                f"{spec_key} için {version_date} tarihli sürüm zaten var, içeriği farklı."
            )
        row = one(
            connection,
            """INSERT INTO documents (spec_key, title, version_date, filename, sha256,
                                      page_count, pages_are_approximate, embedding_model)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            spec_key,
            title,
            version_date,
            filename or path.name,
            sha256,
            source.page_count,
            source.pages_are_approximate,
            embedder.model,
        )
        assert row is not None
        document_id = row["id"]
        with connection.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO clauses (document_id, article, paragraph, title, page, body)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                [(document_id, c.article, c.paragraph, c.title, c.page, c.text) for c in clauses],
            )
            cursor.executemany(
                """INSERT INTO chunks (document_id, number, title, page, body, search_text,
                                       embedding)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                [
                    (document_id, c.number, c.title, c.page, c.text, tr_lower(c.search_text), v)
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
    return IngestResult(document_id, True, len(clauses), len(chunks))


def _embed(connection: Connection, embedder: EmbeddingProvider, chunks: list[Chunk]) -> list[Any]:
    """Embed the chunks, reusing stored vectors of identical text.

    Two versions of a specification share most of their clauses, and embedding is
    the slow part of indexing.
    """
    known = {
        (row["title"], row["body"]): row["embedding"]
        for row in many(
            connection,
            """SELECT c.title, c.body, c.embedding
               FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE d.embedding_model = %s AND c.body = ANY(%s)""",
            embedder.model,
            [chunk.text for chunk in chunks],
        )
    }
    missing = [chunk for chunk in chunks if (chunk.title, chunk.text) not in known]
    for chunk, vector in zip(
        missing, embedder.embed([chunk.search_text for chunk in missing]), strict=True
    ):
        known[(chunk.title, chunk.text)] = np.array(vector)
    return [known[(chunk.title, chunk.text)] for chunk in chunks]
