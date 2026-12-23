"""The web page. Server-rendered HTML, no build step."""

import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import psycopg
from fastapi import Depends, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from tender_assistant.answering import ask
from tender_assistant.compare import (
    Change,
    cached_explanation,
    compare,
    explain,
    load_clauses,
    title_changes,
)
from tender_assistant.config import Settings, get_settings
from tender_assistant.db import Connection, connect, many
from tender_assistant.ingest import ingest
from tender_assistant.offers import check_offer, read_offer, select_requirements
from tender_assistant.parsing.errors import DocumentError
from tender_assistant.providers.embedding import (
    EmbeddingError,
    EmbeddingProvider,
    build_embedding_provider,
)
from tender_assistant.providers.llm import LLMError, LLMProvider, build_llm_provider
from tender_assistant.retrieval import DocumentNotFoundError, find_document
from tender_assistant.text import tr_lower
from tender_assistant.tracing import get_trace, recent_traces

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_QUESTION_CHARS = 1000

app = FastAPI(title="Şartname Asistanı")
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")


@lru_cache
def embedding_provider() -> EmbeddingProvider:
    return build_embedding_provider(get_settings())


@lru_cache
def llm_provider() -> LLMProvider:
    return build_llm_provider(get_settings())


def database(settings: Annotated[Settings, Depends(get_settings)]) -> Iterator[Connection]:
    with connect(settings.database_url) as connection:
        yield connection


Db = Annotated[Connection, Depends(database)]
Config = Annotated[Settings, Depends(get_settings)]
Embedder = Annotated[EmbeddingProvider, Depends(embedding_provider)]
Llm = Annotated[LLMProvider, Depends(llm_provider)]


def page(request: Request, db: Connection, status_code: int = 200, **context: Any) -> HTMLResponse:
    """The single page; ``context`` fills the panel that was used."""
    documents = many(
        db,
        """SELECT spec_key, title, version_date,
                  version_date = max(version_date) OVER (PARTITION BY spec_key) AS is_current
           FROM documents ORDER BY title, version_date DESC""",
    )
    return templates.TemplateResponse(
        request, "index.html", {"documents": documents, **context}, status_code=status_code
    )


def parse_scope(scope: str) -> tuple[str, date | None]:
    """ "yigs" is the newest version, "yigs@2024-05-18" a chosen one."""
    key, _, version = scope.partition("@")
    try:
        return key, date.fromisoformat(version) if version else None
    except ValueError as error:
        raise HTTPException(422, "Geçersiz sürüm tarihi") from error


@app.exception_handler(DocumentNotFoundError)
def document_not_found(request: Request, error: DocumentNotFoundError) -> HTMLResponse:
    return HTMLResponse('Belge bulunamadı. <a href="/">Ana sayfa</a>', status_code=404)


@app.exception_handler(psycopg.OperationalError)
def database_down(request: Request, error: psycopg.OperationalError) -> HTMLResponse:
    return HTMLResponse("Veritabanına ulaşılamıyor.", status_code=503)


@app.get("/health")
def health(db: Db) -> dict[str, str]:
    db.execute("SELECT 1")
    return {"status": "ok"}


@app.get("/")
def index(request: Request, db: Db) -> HTMLResponse:
    return page(request, db)


# --- questions -------------------------------------------------------------


@app.post("/ask")
def ask_question(
    request: Request,
    db: Db,
    settings: Config,
    embedder: Embedder,
    llm: Llm,
    question: Annotated[str, Form(max_length=MAX_QUESTION_CHARS)],
    scope: Annotated[str, Form()],
) -> HTMLResponse:
    context: dict[str, Any] = {"question": question, "scope": scope}
    if not question.strip():
        return page(request, db, 422, ask_error="Bir soru yazın.", **context)
    spec_key, version = parse_scope(scope)
    try:
        answer = ask(
            db, embedder, llm, settings, question.strip(), spec_key=spec_key, version_date=version
        )
    except EmbeddingError as error:
        return page(request, db, 503, ask_error=str(error), **context)
    return page(request, db, answer=answer, **context)


# --- comparison ------------------------------------------------------------


def _comparison(
    db: Connection, settings: Settings, spec: str, old: date, new: date
) -> dict[str, Any]:
    before = load_clauses(db, find_document(db, spec, old).id)
    after = load_clauses(db, find_document(db, spec, new).id)
    changes = compare(before, after)
    shown = [
        (change, cached_explanation(db, settings, change) if change.kind == "changed" else None)
        for change in changes
        if change.kind != "unchanged"
    ]
    return {
        "spec": spec,
        "old": old,
        "new": new,
        "changes": shown,
        "unchanged": sum(change.kind == "unchanged" for change in changes),
        "titles": title_changes(before, after),
        "unexplained": sum(c.kind == "changed" and text is None for c, text in shown),
    }


@app.get("/compare")
def compare_versions(
    request: Request, db: Db, settings: Config, spec: str, old: date, new: date
) -> HTMLResponse:
    return page(request, db, comparison=_comparison(db, settings, spec, old, new))


@app.post("/compare/explain")
def explain_changes(
    request: Request,
    db: Db,
    settings: Config,
    llm: Llm,
    spec: Annotated[str, Form()],
    old: Annotated[date, Form()],
    new: Annotated[date, Form()],
) -> HTMLResponse:
    comparison = _comparison(db, settings, spec, old, new)
    pending: list[Change] = [
        change for change, text in comparison["changes"] if change.kind == "changed" and not text
    ]
    problems: list[str] = []
    for attempt, change in enumerate(pending, start=1):
        try:
            explain(db, llm, settings, change)
        except LLMError as error:
            problems.append(f"{change.label}: {error}")
            if attempt == len(problems) == 3:
                break  # nothing works so far: do not call a broken API for every change
    return page(
        request,
        db,
        comparison=_comparison(db, settings, spec, old, new),
        explain_problems=problems,
    )


# --- offers ----------------------------------------------------------------


@app.post("/offer")
def check_uploaded_offer(
    request: Request,
    db: Db,
    settings: Config,
    llm: Llm,
    scope: Annotated[str, Form()],
    file: UploadFile,
) -> HTMLResponse:
    spec_key, version = parse_scope(scope)
    document = find_document(db, spec_key, version)
    try:
        with stored_upload(file) as path:
            offer = read_offer(path)
    except DocumentError as error:
        return page(request, db, 422, offer_error=str(error))
    requirements = select_requirements(load_clauses(db, document.id))
    try:
        report = check_offer(llm, settings, requirements, offer)
    except LLMError as error:
        return page(request, db, 503, offer_error=str(error))
    return page(request, db, report=report, offer_name=file.filename, offer_document=document)


# --- documents -------------------------------------------------------------


@app.post("/documents")
def upload_document(
    request: Request,
    db: Db,
    settings: Config,
    embedder: Embedder,
    title: Annotated[str, Form(min_length=1, max_length=200)],
    version_date: Annotated[date, Form()],
    file: UploadFile,
) -> HTMLResponse:
    known = many(db, "SELECT spec_key FROM documents WHERE title = %s LIMIT 1", title.strip())
    key = known[0]["spec_key"] if known else re.sub(r"\W+", "-", tr_lower(title)).strip("-")
    try:
        with stored_upload(file) as path:
            result = ingest(
                db,
                embedder,
                path,
                spec_key=key,
                title=title.strip(),
                version_date=version_date,
                max_chars=settings.chunking.max_chars,
                filename=file.filename,
            )
    except (DocumentError, EmbeddingError) as error:
        db.rollback()
        return page(request, db, 422, upload_error=str(error))
    message = (
        f"{result.clause_count} fıkra, {result.chunk_count} parça kaydedildi."
        if result.created
        else "Bu dosya zaten kayıtlı, yeniden işlenmedi."
    )
    return page(request, db, upload_message=message)


@contextmanager
def stored_upload(file: UploadFile) -> Iterator[Path]:
    """Write an upload to a temporary file and delete it afterwards."""
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise DocumentError("Dosya 10 MB sınırını aşıyor.")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{Path(file.filename or '').suffix.lower()}"
        path.write_bytes(data)
        yield path


# --- traces ----------------------------------------------------------------


@app.get("/traces")
def list_traces(request: Request, db: Db) -> HTMLResponse:
    return templates.TemplateResponse(request, "traces.html", {"traces": recent_traces(db)})


@app.get("/traces/{trace_id}")
def show_trace(request: Request, db: Db, trace_id: int) -> HTMLResponse:
    trace = get_trace(db, trace_id)
    if trace is None:
        raise HTTPException(404, "İz bulunamadı")
    return templates.TemplateResponse(request, "trace.html", {"trace": trace})
