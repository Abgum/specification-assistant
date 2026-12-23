"""Shared fixtures. Database tests use their own temporary database."""

import os
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import psycopg
import pytest

from tender_assistant.config import Settings, get_settings
from tender_assistant.db import Connection, connect, create_schema
from tender_assistant.ingest import ingest
from tender_assistant.providers.embedding import FakeEmbedding
from tests.helpers import write_docx

ADMIN_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://tender:tender@localhost:5544/postgres"
)

OLD_SPEC = [
    "Süreler",
    "Madde 1 - (1) İş programı on beş gün içinde verilir.",
    "Sigorta",
    "Madde 2 - (1) Yüklenici inşaat sigortası yaptırmak zorundadır.",
    "(2) Muafiyet oranı azami % 2 olur.",
    "Alt yüklenici",
    "Madde 3 - (1) Alt yüklenici payı sözleşme bedelinin %30 oranını geçemez.",
]
NEW_SPEC = [
    "Süreler",
    "Madde 1 - (1) İş programı yirmi gün içinde verilir.",
    "Sigorta",
    "Madde 2 - (1) Yüklenici inşaat sigortası yaptırmak zorundadır.",
    "(2) Muafiyet oranı azami % 2 olur.",
    "(3) Poliçe idareye teslim edilir.",
    "Alt yüklenici",
    "Madde 3 - (1) Alt yüklenici payı sözleşme bedelinin %30 oranını geçemez.",
]


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    name = f"tender_test_{os.getpid()}"
    try:
        admin = psycopg.connect(ADMIN_URL, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as error:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"PostgreSQL is not running (docker compose up -d db): {error}")
    with admin:
        admin.execute(f'CREATE DATABASE "{name}"')  # type: ignore[arg-type]
        url = ADMIN_URL.rsplit("/", 1)[0] + f"/{name}"
        create_schema(url)
        yield url
        admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')  # type: ignore[arg-type]


@pytest.fixture
def embedder(settings: Settings) -> FakeEmbedding:
    return FakeEmbedding(settings.embedding.dimensions)


@pytest.fixture
def db(database_url: str) -> Iterator[Connection]:
    with connect(database_url) as connection:
        yield connection
        connection.rollback()
        connection.execute("TRUNCATE documents, traces, change_explanations CASCADE")
        connection.commit()


@pytest.fixture
def two_versions(db: Connection, embedder: FakeEmbedding, tmp_path: Path) -> Connection:
    """A tiny specification in two versions."""
    for name, lines, version in (
        ("old.docx", OLD_SPEC, date(2024, 1, 1)),
        ("new.docx", NEW_SPEC, date(2026, 1, 1)),
    ):
        ingest(
            db,
            embedder,
            write_docx(tmp_path / name, lines),
            spec_key="demo",
            title="Demo",
            version_date=version,
            max_chars=1800,
        )
    return db
