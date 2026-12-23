"""Database connection and schema."""

from importlib.resources import files
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import DictRow, dict_row

Connection = psycopg.Connection[DictRow]


def create_schema(url: str) -> None:
    """Create missing tables. Called once at start-up, not per connection."""
    with psycopg.connect(url) as connection:
        connection.execute(files("tender_assistant").joinpath("schema.sql").read_text("utf-8"))


def connect(url: str) -> Connection:
    connection: Connection = psycopg.connect(url, row_factory=dict_row)
    register_vector(connection)
    return connection


def one(connection: Connection, query: str, *params: Any) -> dict[str, Any] | None:
    return connection.execute(query, params).fetchone()


def many(connection: Connection, query: str, *params: Any) -> list[dict[str, Any]]:
    return connection.execute(query, params).fetchall()
