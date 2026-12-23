from datetime import date
from pathlib import Path

import pytest

from tender_assistant.config import SearchMode, Settings
from tender_assistant.db import Connection, one
from tender_assistant.domain import RetrievedChunk
from tender_assistant.ingest import ingest
from tender_assistant.parsing.errors import DocumentError
from tender_assistant.providers.embedding import FakeEmbedding
from tender_assistant.retrieval import (
    DocumentNotFoundError,
    find_document,
    keyword_search,
    reciprocal_rank_fusion,
    retrieve,
)
from tests.conftest import NEW_SPEC
from tests.helpers import write_docx


def search(
    db: Connection,
    embedder: FakeEmbedding,
    settings: Settings,
    question: str,
    version: date | None = None,
    mode: SearchMode | None = None,
) -> list[RetrievedChunk]:
    document = find_document(db, "demo", version)
    return retrieve(db, embedder, question, document, settings.retrieval, mode)


def test_fusion_prefers_ids_found_by_both_searches() -> None:
    scores = reciprocal_rank_fusion([[1, 2, 3], [2, 4]], k=60)
    assert list(scores) == [2, 1, 4, 3]
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)


def test_fake_embedding_is_deterministic(embedder: FakeEmbedding) -> None:
    assert embedder.embed(["Sigorta"]) == embedder.embed(["SİGORTA"])


@pytest.mark.db
class TestDatabase:
    @pytest.mark.parametrize("mode", ["hybrid", "vector", "keyword"])
    def test_every_mode_finds_the_clause(
        self,
        two_versions: Connection,
        embedder: FakeEmbedding,
        settings: Settings,
        mode: SearchMode,
    ) -> None:
        chunks = search(two_versions, embedder, settings, "inşaat sigortası zorunlu mu", mode=mode)
        assert chunks[0].number == "2.1"
        assert (chunks[0].vector_rank is None) == (mode == "keyword")
        assert (chunks[0].keyword_rank is None) == (mode == "vector")

    def test_only_the_newest_version_is_searched(
        self, two_versions: Connection, embedder: FakeEmbedding, settings: Settings
    ) -> None:
        chunks = search(two_versions, embedder, settings, "iş programı kaç gün içinde verilir")
        assert {chunk.version_date for chunk in chunks} == {date(2026, 1, 1)}
        assert "yirmi gün" in chunks[0].text

    def test_an_older_version_can_be_chosen(
        self, two_versions: Connection, embedder: FakeEmbedding, settings: Settings
    ) -> None:
        chunks = search(
            two_versions, embedder, settings, "iş programı kaç gün", version=date(2024, 1, 1)
        )
        assert "on beş gün" in chunks[0].text

    def test_named_clause_comes_first(
        self, two_versions: Connection, embedder: FakeEmbedding, settings: Settings
    ) -> None:
        chunks = search(two_versions, embedder, settings, "Madde 3 iş programı sigorta")
        assert (chunks[0].number, chunks[0].direct) == ("3.1", True)

    @pytest.mark.parametrize("word", ["sigorta", "sigortası", "SİGORTALAR", "sigortanın"])
    def test_keyword_search_joins_inflected_forms(
        self, two_versions: Connection, word: str
    ) -> None:
        document = find_document(two_versions, "demo")
        assert keyword_search(two_versions, word, document.id, 5)

    def test_question_of_stop_words_finds_nothing(self, two_versions: Connection) -> None:
        document = find_document(two_versions, "demo")
        assert keyword_search(two_versions, "ve ile", document.id, 5) == {}

    def test_unknown_document(self, db: Connection) -> None:
        with pytest.raises(DocumentNotFoundError):
            find_document(db, "missing")

    def test_same_file_is_processed_once(
        self, two_versions: Connection, embedder: FakeEmbedding, tmp_path: Path
    ) -> None:
        class NeverCalled(FakeEmbedding):
            def embed(self, texts: list[str]) -> list[list[float]]:
                raise AssertionError("the file was processed again")

        result = ingest(
            two_versions,
            NeverCalled(1024),
            tmp_path / "new.docx",
            spec_key="demo",
            title="Demo",
            version_date=date(2026, 1, 1),
            max_chars=1800,
        )
        assert result.created is False

    def test_unchanged_clauses_reuse_stored_vectors(
        self, two_versions: Connection, embedder: FakeEmbedding, tmp_path: Path
    ) -> None:
        embedded: list[str] = []

        class Recording(FakeEmbedding):
            def embed(self, texts: list[str]) -> list[list[float]]:
                embedded.extend(texts)
                return super().embed(texts)

        lines = [line.replace("yirmi gün", "otuz gün") for line in NEW_SPEC]
        ingest(
            two_versions,
            Recording(1024),
            write_docx(tmp_path / "third.docx", lines),
            spec_key="demo",
            title="Demo",
            version_date=date(2027, 1, 1),
            max_chars=1800,
        )
        assert len(embedded) == 1
        assert "otuz gün" in embedded[0]

    def test_new_embedding_model_reindexes(self, two_versions: Connection, tmp_path: Path) -> None:
        other = FakeEmbedding(1024)
        other.model = "other-model"
        result = ingest(
            two_versions,
            other,
            tmp_path / "new.docx",
            spec_key="demo",
            title="Demo",
            version_date=date(2026, 1, 1),
            max_chars=1800,
        )
        assert result.created
        row = one(two_versions, "SELECT count(*) AS n FROM documents")
        assert row == {"n": 2}

    def test_different_content_for_an_existing_version_is_an_error(
        self, two_versions: Connection, embedder: FakeEmbedding, tmp_path: Path
    ) -> None:
        path = write_docx(tmp_path / "other.docx", [*NEW_SPEC, "(2) Yeni fıkra."])
        with pytest.raises(DocumentError, match="zaten var"):
            ingest(
                two_versions,
                embedder,
                path,
                spec_key="demo",
                title="Demo",
                version_date=date(2026, 1, 1),
                max_chars=1800,
            )
