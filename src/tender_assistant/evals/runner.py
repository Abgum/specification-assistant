"""Run the question set. Retrieval costs nothing; the full run calls the paid API."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import get_args

from pydantic import BaseModel

from tender_assistant.answering import SYSTEM_PROMPT, ask, build_user_message
from tender_assistant.config import SearchMode, Settings
from tender_assistant.db import Connection, connect
from tender_assistant.evals.dataset import Dataset, Question
from tender_assistant.evals.failures import FailureClass, classify_failure
from tender_assistant.evals.judge import JUDGE_PROMPT, Verdict, build_judge_message
from tender_assistant.evals.metrics import (
    clause_matches,
    passes_rules,
    recall_at,
    reciprocal_rank,
)
from tender_assistant.providers.embedding import EmbeddingProvider
from tender_assistant.providers.llm import LLMError, LLMProvider, cost_usd
from tender_assistant.retrieval import find_document, retrieve
from tender_assistant.tracing import Outcome, get_trace

MODES: tuple[SearchMode, ...] = get_args(SearchMode)
PARALLEL_CALLS = 4
# Assumed output per call, thinking included. Deliberately on the high side.
ANSWER_OUTPUT_TOKENS = 1000
JUDGE_OUTPUT_TOKENS = 600
# Turkish text is roughly 2.5 characters per token; used only when no key is available.
CHARS_PER_TOKEN = 2.5


class RetrievalRecord(BaseModel):
    question_id: str
    type: str
    mode: SearchMode
    expected: list[str]
    ranked: list[str]
    recall_at_5: float
    reciprocal_rank: float


class AnswerRecord(BaseModel):
    question_id: str
    type: str
    mode: SearchMode
    answerable: bool
    trace_id: int
    outcome: Outcome
    answer: str
    cited: list[str]
    expected: list[str]
    source_correct: bool | None  # None: no source was expected or none was shown
    rules_passed: bool | None
    judge_score: int | None
    judge_reason: str | None
    correct: bool | None  # None: the API failed, so nothing was measured
    failure: FailureClass | None
    cost_usd: float


class Run(BaseModel):
    started_at: datetime
    embedding_model: str
    answer_model: str | None = None
    judge_model: str | None = None
    question_count: int
    reviewed_count: int
    retrieval: list[RetrievalRecord]
    answers: list[AnswerRecord] = []


class PreparedEmbedding:
    """Embeds all questions once, because every mode asks the same ones."""

    def __init__(self, embedder: EmbeddingProvider, texts: list[str]) -> None:
        self.model = embedder.model
        unique = list(dict.fromkeys(texts))
        self._vectors = dict(zip(unique, embedder.embed(unique), strict=True))

    def prepare(self) -> None:
        pass

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vectors[text] for text in texts]


def prepare(embedder: EmbeddingProvider, dataset: Dataset) -> PreparedEmbedding:
    return PreparedEmbedding(embedder, [question.question for question in dataset.questions])


def run_retrieval(
    connection: Connection, embedder: EmbeddingProvider, settings: Settings, dataset: Dataset
) -> Run:
    """Recall and rank for every question that has an answer, in every mode."""
    records = []
    for mode in MODES:
        for question in dataset.questions:
            if not question.answerable:
                continue
            document = find_document(
                connection, dataset.spec_key, dataset.expected_version(question)
            )
            chunks = retrieve(
                connection, embedder, question.question, document, settings.retrieval, mode
            )
            ranked = [chunk.number for chunk in chunks]
            records.append(
                RetrievalRecord(
                    question_id=question.id,
                    type=question.type,
                    mode=mode,
                    expected=question.clauses,
                    ranked=ranked,
                    recall_at_5=recall_at(question.clauses, ranked, 5),
                    reciprocal_rank=reciprocal_rank(question.clauses, ranked),
                )
            )
    return Run(
        started_at=datetime.now(UTC),
        embedding_model=embedder.model,
        question_count=len(dataset.questions),
        reviewed_count=dataset.reviewed_count,
        retrieval=records,
    )


@dataclass(frozen=True)
class CostEstimate:
    answer_calls: int
    judge_calls: int
    input_tokens: int
    output_tokens: int
    usd: float | None
    counted_by_api: bool


def estimate_cost(
    connection: Connection,
    embedder: EmbeddingProvider,
    llm: LLMProvider,
    settings: Settings,
    dataset: Dataset,
) -> CostEstimate:
    """Build the real prompts and price them. Token counting by the API is free."""
    answer_chars = judge_chars = answer_calls = judge_calls = 0
    sample = ""
    for mode in MODES:
        for question in dataset.questions:
            document = find_document(connection, dataset.spec_key, question.version)
            chunks = retrieve(
                connection, embedder, question.question, document, settings.retrieval, mode
            )
            message = build_user_message(question.question, chunks)
            sample = max(sample, message, key=len)
            answer_calls += 1
            answer_chars += len(SYSTEM_PROMPT) + len(message)
            if question.answerable:
                judge_calls += 1
                reference = question.expected_answer or ""
                judge_chars += len(JUDGE_PROMPT) + len(build_judge_message(question, reference))
    model = settings.llm.answer_model
    try:
        counted = llm.count_tokens(model=model, system=SYSTEM_PROMPT, user=sample)
        chars_per_token = (len(SYSTEM_PROMPT) + len(sample)) / counted
        counted_by_api = True
    except LLMError:
        chars_per_token, counted_by_api = CHARS_PER_TOKEN, False
    answer_input = round(answer_chars / chars_per_token)
    judge_input = round(judge_chars / chars_per_token)
    answer_output = answer_calls * ANSWER_OUTPUT_TOKENS
    judge_output = judge_calls * JUDGE_OUTPUT_TOKENS
    parts = [
        cost_usd(settings, model, answer_input, answer_output),
        cost_usd(settings, settings.llm.judge_model, judge_input, judge_output),
    ]
    known = [part for part in parts if part is not None]
    return CostEstimate(
        answer_calls=answer_calls,
        judge_calls=judge_calls,
        input_tokens=answer_input + judge_input,
        output_tokens=answer_output + judge_output,
        usd=sum(known) if len(known) == len(parts) else None,
        counted_by_api=counted_by_api,
    )


def run_full(
    embedder: EmbeddingProvider, llm: LLMProvider, settings: Settings, dataset: Dataset
) -> Run:
    """Ask every question in every mode through the real application code."""
    with connect(settings.database_url) as connection:
        run = run_retrieval(connection, embedder, settings, dataset)
    tasks = [(mode, question) for mode in MODES for question in dataset.questions]

    def work(task: tuple[SearchMode, Question]) -> AnswerRecord:
        with connect(settings.database_url) as connection:
            return _evaluate(connection, embedder, llm, settings, dataset, *task)

    with ThreadPoolExecutor(PARALLEL_CALLS) as pool:
        run.answers = list(pool.map(work, tasks))
    run.answer_model = settings.llm.answer_model
    run.judge_model = settings.llm.judge_model
    return run


def _evaluate(
    connection: Connection,
    embedder: EmbeddingProvider,
    llm: LLMProvider,
    settings: Settings,
    dataset: Dataset,
    mode: SearchMode,
    question: Question,
) -> AnswerRecord:
    # question.version, not the expected version: if the newest document in the
    # database is not the one the set was written for, that must show up as stale data.
    result = ask(
        connection,
        embedder,
        llm,
        settings,
        question.question,
        spec_key=dataset.spec_key,
        version_date=question.version,
        mode=mode,
    )
    trace = get_trace(connection, result.trace_id)
    assert trace is not None
    record = AnswerRecord(
        question_id=question.id,
        type=question.type,
        mode=mode,
        answerable=question.answerable,
        trace_id=trace.id,
        outcome=trace.outcome,
        answer=trace.answer,
        cited=[source.number for source in result.sources],
        expected=question.clauses,
        source_correct=None,
        rules_passed=None,
        judge_score=None,
        judge_reason=None,
        correct=None,
        failure=None,
        cost_usd=float(trace.cost_usd or 0),
    )
    if trace.outcome == "error":
        return record
    if not question.answerable:
        record.correct = trace.outcome == "not_found"
    elif trace.outcome != "answered":
        record.correct = False
    else:
        record.source_correct = any(
            clause_matches(expected, cited)
            for expected in record.expected
            for cited in record.cited
        )
        record.rules_passed = passes_rules(trace.answer, question.must_include)
        record.correct = False
        if record.rules_passed and not _judge(llm, settings, question, record):
            record.correct = None
            return record
    if record.correct is False:
        record.failure = classify_failure(question, trace, dataset.expected_version(question))
    return record


def _judge(llm: LLMProvider, settings: Settings, question: Question, record: AnswerRecord) -> bool:
    """Fill in the judge's score. False if the judge could not be reached."""
    try:
        verdict = llm.complete(
            model=settings.llm.judge_model,
            system=JUDGE_PROMPT,
            user=build_judge_message(question, record.answer),
            schema=Verdict,
        )
    except LLMError as error:
        record.judge_reason = str(error)
        return False
    record.judge_score = verdict.output.score
    record.judge_reason = verdict.output.reason
    record.correct = verdict.output.score == 2
    record.cost_usd += (
        cost_usd(settings, settings.llm.judge_model, verdict.input_tokens, verdict.output_tokens)
        or 0
    )
    return True
