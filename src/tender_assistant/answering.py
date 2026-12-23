"""Question -> answer with verified sources."""

import time
from dataclasses import dataclass
from datetime import date

from pydantic import BaseModel, Field

from tender_assistant.clause_refs import find_clause_references
from tender_assistant.config import SearchMode, Settings
from tender_assistant.db import Connection
from tender_assistant.domain import RetrievedChunk
from tender_assistant.prompting import DATA_RULE, data_block
from tender_assistant.providers.embedding import EmbeddingProvider
from tender_assistant.providers.llm import LLMError, LLMProvider, cost_usd
from tender_assistant.retrieval import find_document, retrieve
from tender_assistant.tracing import NewTrace, Outcome, save_trace

NOT_FOUND = "Belgede bulamadım."
REJECTED = "Cevap kaynaklarıyla doğrulanamadı, bu yüzden gösterilmiyor."

SYSTEM_PROMPT = f"""\
Bir ihale şartnamesi hakkındaki soruları, yalnızca sana verilen belge parçalarına dayanarak \
Türkçe cevaplıyorsun.

- Cevap parçalarda açıkça yazıyorsa answerable=true yap, soruyu kısa ve doğrudan cevapla. \
Sayı, süre ve oranları belgede yazdığı gibi ver; koşul ve istisna varsa ekle.
- used_chunk_ids alanına yalnızca cevabın dayandığı parçaların id değerlerini yaz.
- Parçalarda cevap yoksa answerable=false yap, answer ve used_chunk_ids alanlarını boş bırak. \
Genel bilginle ya da tahminle tamamlama. Parçalar konuya yakın olup sorulanı söylemiyorsa bu da \
"cevap yok" demektir.
- {DATA_RULE}"""


class ModelAnswer(BaseModel):
    """What the model must return."""

    answerable: bool
    answer: str
    used_chunk_ids: list[int] = Field(description="Cevabın dayandığı parçaların id değerleri")


@dataclass(frozen=True)
class AnswerResult:
    trace_id: int
    outcome: Outcome
    text: str
    sources: list[RetrievedChunk]
    detail: str | None


def build_user_message(question: str, chunks: list[RetrievedChunk]) -> str:
    parts = [
        {"id": c.chunk_id, "madde": c.number, "baslik": c.title, "metin": c.text} for c in chunks
    ]
    return f"{data_block('belge_parcalari', parts)}\n\n{data_block('soru', question)}"


def verify(answer: ModelAnswer, chunks: list[RetrievedChunk]) -> tuple[Outcome, str | None]:
    """Accept an answer only if every source was really given to the model."""
    if not answer.answerable:
        return "not_found", None
    if not answer.answer.strip():
        return "rejected", "Model boş cevap döndürdü."
    if not answer.used_chunk_ids:
        return "rejected", "Model kaynak göstermedi."
    invented = set(answer.used_chunk_ids) - {chunk.chunk_id for chunk in chunks}
    if invented:
        return "rejected", f"Modele verilmeyen kaynak: {sorted(invented)}"
    known = {chunk.number.split(".")[0] for chunk in chunks}
    for chunk in chunks:
        known |= _articles(chunk.text)
    if unknown := _articles(answer.answer) - known:
        return "rejected", f"Cevapta, verilen parçalarda geçmeyen madde: {sorted(unknown)}"
    return "answered", None


def _articles(text: str) -> set[str]:
    return {reference.split(".")[0] for reference in find_clause_references(text)}


def ask(
    connection: Connection,
    embedder: EmbeddingProvider,
    llm: LLMProvider,
    settings: Settings,
    question: str,
    *,
    spec_key: str,
    version_date: date | None = None,
    mode: SearchMode | None = None,
) -> AnswerResult:
    """Answer a question and record the trace, also when the model fails."""
    started = time.perf_counter()
    document = find_document(connection, spec_key, version_date)
    chunks = retrieve(connection, embedder, question, document, settings.retrieval, mode)
    model = settings.llm.answer_model
    answer = ModelAnswer(answerable=False, answer="", used_chunk_ids=[])
    input_tokens = output_tokens = 0
    outcome: Outcome = "not_found"
    detail: str | None = "Arama hiçbir parça getirmedi."
    if chunks:
        try:
            result = llm.complete(
                model=model,
                system=SYSTEM_PROMPT,
                user=build_user_message(question, chunks),
                schema=ModelAnswer,
            )
        except LLMError as error:
            outcome, detail = "error", str(error)
        else:
            answer = result.output
            input_tokens, output_tokens = result.input_tokens, result.output_tokens
            outcome, detail = verify(answer, chunks)

    trace_id = save_trace(
        connection,
        NewTrace(
            question=question,
            spec_key=spec_key,
            version_date=document.version_date,
            search_mode=mode or settings.retrieval.mode,
            retrieved=chunks,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd(settings, model, input_tokens, output_tokens),
            duration_ms=round((time.perf_counter() - started) * 1000),
            outcome=outcome,
            answer=answer.answer,
            source_ids=answer.used_chunk_ids,
            detail=detail,
        ),
    )
    text = {
        "answered": answer.answer,
        "not_found": NOT_FOUND,
        "rejected": REJECTED,
        "error": detail or "Bilinmeyen hata.",
    }[outcome]
    used = set(answer.used_chunk_ids)
    sources = [c for c in chunks if c.chunk_id in used] if outcome == "answered" else []
    return AnswerResult(trace_id, outcome, text, sources, detail)
