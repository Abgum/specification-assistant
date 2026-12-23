"""One row per question: what was retrieved, what the model did, what it cost."""

from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any, Literal

from psycopg.types.json import Jsonb

from tender_assistant.db import Connection, many, one
from tender_assistant.domain import RetrievedChunk

Outcome = Literal["answered", "not_found", "rejected", "error"]


@dataclass(frozen=True)
class NewTrace:
    question: str
    spec_key: str
    version_date: date
    search_mode: str
    retrieved: list[RetrievedChunk]
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    duration_ms: int
    outcome: Outcome
    answer: str
    source_ids: list[int]
    detail: str | None


@dataclass(frozen=True)
class Trace:
    id: int
    created_at: datetime
    question: str
    spec_key: str
    version_date: date
    search_mode: str
    retrieved: list[dict[str, Any]]
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    duration_ms: int
    outcome: Outcome
    answer: str
    source_ids: list[int]
    detail: str | None


def save_trace(connection: Connection, trace: NewTrace) -> int:
    values = asdict(trace)
    values["retrieved"] = Jsonb(
        [
            {**asdict(chunk), "version_date": chunk.version_date.isoformat()}
            for chunk in trace.retrieved
        ]
    )
    row = connection.execute(
        """INSERT INTO traces (question, spec_key, version_date, search_mode, retrieved, model,
                               input_tokens, output_tokens, cost_usd, duration_ms, outcome,
                               answer, source_ids, detail)
           VALUES (%(question)s, %(spec_key)s, %(version_date)s, %(search_mode)s, %(retrieved)s,
                   %(model)s, %(input_tokens)s, %(output_tokens)s, %(cost_usd)s, %(duration_ms)s,
                   %(outcome)s, %(answer)s, %(source_ids)s, %(detail)s)
           RETURNING id""",
        values,
    ).fetchone()
    connection.commit()
    assert row is not None
    return int(row["id"])


def get_trace(connection: Connection, trace_id: int) -> Trace | None:
    row = one(connection, "SELECT * FROM traces WHERE id = %s", trace_id)
    return Trace(**row) if row else None


def recent_traces(connection: Connection, limit: int = 50) -> list[Trace]:
    rows = many(connection, "SELECT * FROM traces ORDER BY id DESC LIMIT %s", limit)
    return [Trace(**row) for row in rows]
