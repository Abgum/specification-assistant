"""The web pages. Server-rendered HTML; static/app.js only adds convenience."""

import hashlib
import re
import tempfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import psycopg
from fastapi import Depends, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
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

HERE = Path(__file__).parent

app = FastAPI(title="Şartname Asistanı")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")
templates.env.filters["tr_date"] = lambda value: value.strftime("%d.%m.%Y")
# Part of the asset URLs, so a browser never combines a new page with an old style sheet.
templates.env.globals["asset_version"] = hashlib.sha256(
    b"".join((HERE / "static" / name).read_bytes() for name in ("app.css", "app.js"))
).hexdigest()[:8]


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


def page(
    request: Request, db: Connection, view: str, status_code: int = 200, **context: Any
) -> HTMLResponse:
    """Render ``templates/<view>.html``. Every view can list the stored documents."""
    documents = many(
        db,
        """SELECT d.spec_key, d.title, d.version_date, d.filename, d.page_count,
                  d.pages_are_approximate,
                  d.version_date = max(d.version_date) OVER (PARTITION BY d.spec_key)
                      AS is_current,
                  (SELECT count(*) FROM clauses c WHERE c.document_id = d.id) AS clause_count
           FROM documents d ORDER BY d.title, d.version_date DESC""",
    )
    return templates.TemplateResponse(
        request,
        f"{view}.html",
        {"view": view, "documents": documents, **context},
        status_code=status_code,
    )


def error_page(request: Request, message: str, status_code: int) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "error.html", {"message": message}, status_code=status_code
    )


def parse_scope(scope: str) -> tuple[str, date | None]:
    """ "yigs" is the newest version, "yigs@2024-05-18" a chosen one."""
    key, _, version = scope.partition("@")
    try:
        return key, date.fromisoformat(version) if version else None
    except ValueError as error:
        raise HTTPException(422, "Sürüm tarihi okunamadı.") from error


@app.exception_handler(DocumentNotFoundError)
def document_not_found(request: Request, error: DocumentNotFoundError) -> HTMLResponse:
    return error_page(request, "Bu belge ya da sürüm kayıtlı değil.", 404)


@app.exception_handler(psycopg.OperationalError)
def database_down(request: Request, error: psycopg.OperationalError) -> HTMLResponse:
    return error_page(request, "Veritabanına ulaşılamıyor.", 503)


@app.exception_handler(HTTPException)
def http_error(request: Request, error: HTTPException) -> HTMLResponse:
    return error_page(request, error.detail, error.status_code)


@app.get("/health")
def health(db: Db) -> dict[str, str]:
    db.execute("SELECT 1")
    return {"status": "ok"}


@app.get("/")
def index(request: Request, db: Db) -> HTMLResponse:
    return page(request, db, "ask")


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
        return page(request, db, "ask", 422, error="Bir soru yazın.", **context)
    spec_key, version = parse_scope(scope)
    try:
        answer = ask(
            db, embedder, llm, settings, question.strip(), spec_key=spec_key, version_date=version
        )
    except EmbeddingError as error:
        return page(request, db, "ask", 503, error=str(error), **context)
    trace = get_trace(db, answer.trace_id)
    return page(request, db, "ask", answer=answer, trace=trace, **context)


# --- comparison ------------------------------------------------------------


@dataclass
class ArticleChanges:
    """What changed in one article (madde), for one block of the page."""

    article: int
    title: str
    old_title: str | None = None
    changes: list[tuple[Change, str | None]] = field(default_factory=list)

    @property
    def kind(self) -> str | None:
        """One colour for the overview: the common kind, or "changed" for a mix."""
        kinds = {change.kind for change, _ in self.changes}
        if self.old_title or len(kinds) > 1:
            return "changed"
        return next(iter(kinds), None)


def _comparison(
    db: Connection, settings: Settings, spec: str, old: date, new: date
) -> dict[str, Any]:
    before = load_clauses(db, find_document(db, spec, old).id)
    after = load_clauses(db, find_document(db, spec, new).id)
    titles = {clause.article: clause.title for clause in [*before, *after]}
    articles = {number: ArticleChanges(number, titles[number]) for number in sorted(titles)}
    for number, old_title, _ in title_changes(before, after):
        articles[number].old_title = old_title
    changes = compare(before, after)
    for change in changes:
        clause = change.new or change.old
        if clause and change.kind != "unchanged":
            text = cached_explanation(db, settings, change) if change.kind == "changed" else None
            articles[clause.article].changes.append((change, text))
    return {
        "spec": spec,
        "old": old,
        "new": new,
        "articles": list(articles.values()),
        "counts": Counter(change.kind for change in changes),
        "unexplained": sum(
            change.kind == "changed" and text is None
            for article in articles.values()
            for change, text in article.changes
        ),
    }


@app.get("/compare")
def compare_versions(
    request: Request,
    db: Db,
    settings: Config,
    spec: str | None = None,
    old: date | None = None,
    new: date | None = None,
) -> HTMLResponse:
    """Without parameters: the two newest versions of the first specification that has two."""
    if not (spec and old and new):
        latest = many(
            db,
            """SELECT spec_key, (array_agg(version_date ORDER BY version_date DESC))[1:2] AS dates
               FROM documents GROUP BY spec_key HAVING count(*) > 1 ORDER BY min(title) LIMIT 1""",
        )
        if not latest:
            return page(request, db, "compare")
        spec, (new, old) = latest[0]["spec_key"], latest[0]["dates"]
    return page(request, db, "compare", comparison=_comparison(db, settings, spec, old, new))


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
    pending = [
        change
        for article in _comparison(db, settings, spec, old, new)["articles"]
        for change, text in article.changes
        if change.kind == "changed" and not text
    ]
    problems: list[str] = []
    for attempt, change in enumerate(pending, start=1):
        try:
            explain(db, llm, settings, change)
        except LLMError as error:
            problems.append(f"Madde {change.label}: {error}")
            if attempt == len(problems) == 3:
                break  # nothing works so far: do not call a broken API for every change
    comparison = _comparison(db, settings, spec, old, new)
    return page(request, db, "compare", comparison=comparison, problems=problems)


# --- offers ----------------------------------------------------------------


@app.get("/offer")
def offer_form(request: Request, db: Db) -> HTMLResponse:
    return page(request, db, "offer")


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
        return page(request, db, "offer", 422, error=str(error), scope=scope)
    requirements = select_requirements(load_clauses(db, document.id))
    try:
        report = check_offer(llm, settings, requirements, offer)
    except LLMError as error:
        return page(request, db, "offer", 503, error=str(error), scope=scope)
    return page(
        request,
        db,
        "offer",
        report=report,
        offer_name=file.filename,
        document=document,
        scope=scope,
    )


# --- documents -------------------------------------------------------------


@app.get("/documents")
def list_documents(request: Request, db: Db) -> HTMLResponse:
    return page(request, db, "documents")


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
        return page(request, db, "documents", 422, error=str(error))
    message = (
        f"{result.clause_count} fıkra, {result.chunk_count} parça kaydedildi."
        if result.created
        else "Bu dosya zaten kayıtlı, yeniden işlenmedi."
    )
    return page(request, db, "documents", message=message)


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
    return page(request, db, "traces", traces=recent_traces(db))


@app.get("/traces/{trace_id}")
def show_trace(request: Request, db: Db, trace_id: int) -> HTMLResponse:
    trace = get_trace(db, trace_id)
    if trace is None:
        raise HTTPException(404, "Bu numarada bir izleme kaydı yok.")
    return page(request, db, "trace", trace=trace)
