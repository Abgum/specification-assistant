from pathlib import Path

import pytest

from tender_assistant import cli
from tender_assistant.config import Settings
from tender_assistant.db import Connection, many
from tender_assistant.parsing.errors import DocumentError
from tender_assistant.providers.embedding import FakeEmbedding
from tests.helpers import write_blank_pdf, write_docx


@pytest.mark.db
def test_a_bad_file_does_not_undo_the_files_before_it(
    db: Connection,
    embedder: FakeEmbedding,
    settings: Settings,
    database_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_docx(tmp_path / "demo-2024-01-01.docx", ["Kapsam", "Madde 1 - (1) Örnektir."])
    write_blank_pdf(tmp_path / "demo-2026-01-01.pdf")
    local = settings.model_copy(update={"database_url": database_url})
    monkeypatch.setattr(cli, "get_settings", lambda: local)
    monkeypatch.setattr(cli, "build_embedding_provider", lambda _: embedder)

    with pytest.raises(DocumentError):
        cli.ingest_folder(tmp_path)

    assert [row["filename"] for row in many(db, "SELECT filename FROM documents")] == [
        "demo-2024-01-01.docx"
    ]


def test_folder_without_documents_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(DocumentError, match="belge yok"):
        cli.ingest_folder(tmp_path)
