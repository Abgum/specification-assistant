import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from tender_assistant.answering import ModelAnswer
from tender_assistant.compare import Explanation
from tender_assistant.config import Settings, get_settings
from tender_assistant.db import Connection
from tender_assistant.offers import Verdict, Verdicts
from tender_assistant.providers.embedding import FakeEmbedding
from tender_assistant.providers.llm import FakeLLM, LLMError
from tender_assistant.web.app import app, embedding_provider, llm_provider
from tests.helpers import write_blank_pdf, write_docx

pytestmark = pytest.mark.db


def respond(schema: type[BaseModel], user: str) -> BaseModel:
    if schema is Explanation:
        return Explanation(explanation="Süre uzatıldı.")
    if schema is Verdicts:
        return Verdicts(
            verdicts=[
                Verdict(
                    requirement_id=1,
                    work="Sigorta",
                    status="missing",
                    offer_quote="",
                    search_words=["sigorta"],
                    reason="Geçmiyor.",
                )
            ]
        )
    chunks = json.loads(user.split("<belge_parcalari>")[1].split("</belge_parcalari>")[0])
    return ModelAnswer(answerable=True, answer="<b>Yirmi gün</b>", used_chunk_ids=[chunks[0]["id"]])


@pytest.fixture
def client(
    two_versions: Connection, embedder: FakeEmbedding, settings: Settings, database_url: str
) -> Iterator[TestClient]:
    two_versions.commit()
    local = settings.model_copy(update={"database_url": database_url})
    app.dependency_overrides = {
        get_settings: lambda: local,
        embedding_provider: lambda: embedder,
        llm_provider: lambda: FakeLLM(respond),
    }
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides = {}


def test_question_shows_clause_page_and_trace(client: TestClient) -> None:
    html = client.post("/ask", data={"question": "iş programı kaç gün", "scope": "demo"}).text
    assert "<small>Madde</small>1.1" in html
    assert "sayfa bilgisi yok" in html
    assert "&lt;b&gt;Yirmi gün" in html  # model output is escaped
    assert "iş programı kaç gün" in client.get("/traces").text
    trace_id = html.split("/traces/")[1].split('"')[0]
    assert "Modele verilen parçalar" in client.get(f"/traces/{trace_id}").text


def test_comparison_and_explanation(client: TestClient) -> None:
    versions = {"spec": "demo", "old": "2024-01-01", "new": "2026-01-01"}
    html = client.get("/compare", params=versions).text
    assert "<del>on beş</del>" in html and "<ins>yirmi</ins>" in html
    assert "Süre uzatıldı." not in html
    client.post("/compare/explain", data=versions)
    assert "Süre uzatıldı." in client.get("/compare", params=versions).text


def test_comparison_without_parameters_shows_the_two_newest_versions(client: TestClient) -> None:
    html = client.get("/compare").text
    assert "<ins>yirmi</ins>" in html
    assert 'href="#madde-1"' in html  # changed article in the overview
    assert 'href="#madde-3"' not in html  # unchanged


def test_offer(client: TestClient) -> None:
    response = client.post(
        "/offer", data={"scope": "demo"}, files={"file": ("teklif.md", "İş programı sunulur.")}
    )
    assert "Eksik (1)" in response.text
    assert "Madde 2.1, " in response.text


def test_offer_without_a_working_model_is_an_error_not_a_list(client: TestClient) -> None:
    def fail(schema: type[BaseModel], user: str) -> BaseModel:
        raise LLMError("Claude API anahtarı yok.")

    app.dependency_overrides[llm_provider] = lambda: FakeLLM(fail)
    response = client.post(
        "/offer", data={"scope": "demo"}, files={"file": ("teklif.md", "İş programı sunulur.")}
    )
    assert response.status_code == 503
    assert "Claude API anahtarı yok." in response.text
    assert "Kontrol edilmeli (" not in response.text


def test_upload_then_same_file_again(client: TestClient, tmp_path: Path) -> None:
    path = write_docx(tmp_path / "ek.docx", ["Kapsam", "Madde 1 - (1) Bu şartname örnektir."])
    messages = [
        client.post(
            "/documents",
            data={"title": "Ek Şartname", "version_date": "2026-02-01"},
            files={"file": ("ek.docx", path.read_bytes())},
        ).text
        for _ in range(2)
    ]
    assert "1 fıkra, 1 parça kaydedildi." in messages[0]
    assert "01.02.2026" in messages[0]
    assert "zaten kayıtlı" in messages[1]


def test_scanned_upload_is_explained(
    client: TestClient, tmp_path_factory: pytest.TempPathFactory
) -> None:
    path = write_blank_pdf(tmp_path_factory.mktemp("scan") / "scan.pdf")
    response = client.post(
        "/documents",
        data={"title": "Yeni", "version_date": "2026-01-01"},
        files={"file": ("scan.pdf", path.read_bytes())},
    )
    assert response.status_code == 422
    assert "taranmış" in response.text


@pytest.mark.parametrize(
    ("method", "path", "data", "status"),
    [
        ("GET", "/health", None, 200),
        ("GET", "/", None, 200),
        ("GET", "/compare", None, 200),
        ("GET", "/offer", None, 200),
        ("GET", "/documents", None, 200),
        ("GET", "/traces", None, 200),
        ("GET", "/static/app.css", None, 200),
        ("GET", "/static/fonts/archivo-latin-ext.woff2", None, 200),
        ("GET", "/traces/999999", None, 404),
        ("GET", "/compare?spec=yok&old=2024-01-01&new=2026-01-01", None, 404),
        ("POST", "/ask", {"question": " ", "scope": "demo"}, 422),
        ("POST", "/ask", {"question": "x", "scope": "demo@bozuk"}, 422),
    ],
)
def test_status_codes(
    client: TestClient, method: str, path: str, data: dict[str, str] | None, status: int
) -> None:
    assert client.request(method, path, data=data).status_code == status
