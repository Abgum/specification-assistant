"""Database connection and schema."""

from importlib.resources import files
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import DictRow, dict_row

Connection = psycopg.Connection[DictRow]


def connect(url: str) -> Connection:
    """Open a connection. The schema is created if it does not exist yet."""
    connection: Connection = psycopg.connect(url, row_factory=dict_row)
    connection.execute(files("tender_assistant").joinpath("schema.sql").read_text("utf-8"))
    connection.commit()
    register_vector(connection)
    return connection


def one(connection: Connection, query: str, *params: Any) -> dict[str, Any] | None:
    return connection.execute(query, params).fetchone()


def many(connection: Connection, query: str, *params: Any) -> list[dict[str, Any]]:
    return connection.execute(query, params).fetchall()
