"""The draft questions must be right about the documents before a human checks them."""

from collections import Counter
from datetime import date

import pytest

from tender_assistant.clause_refs import find_clause_references
from tender_assistant.domain import Chunk
from tender_assistant.evals.dataset import Dataset, load_dataset, quote_is_in
from tender_assistant.evals.metrics import clause_matches
from tender_assistant.parsing.chunks import build_chunks
from tender_assistant.parsing.clauses import parse_clauses
from tender_assistant.parsing.paragraphs import read_document
from tests.helpers import NEW, OLD


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return load_dataset()


@pytest.fixture(scope="module")
def chunks() -> dict[date, list[Chunk]]:
    return {
        version: build_chunks(parse_clauses(read_document(path).paragraphs), 1800)
        for version, path in ((date(2024, 5, 18), OLD), (date(2026, 5, 13), NEW))
    }


def test_size_and_types(dataset: Dataset) -> None:
    assert len(dataset.questions) == 40
    assert len({question.id for question in dataset.questions}) == 40
    assert min(Counter(question.type for question in dataset.questions).values()) >= 5


def test_every_quote_is_in_its_clause(dataset: Dataset, chunks: dict[date, list[Chunk]]) -> None:
    wrong = [
        f"{question.id}: {evidence.clause}"
        for question in dataset.questions
        for evidence in question.evidence
        if not any(
            quote_is_in(evidence.quote, chunk.text)
            for chunk in chunks[dataset.expected_version(question)]
            if clause_matches(evidence.clause, chunk.number)
        )
    ]
    assert wrong == []


def test_no_question_names_its_clause(dataset: Dataset) -> None:
    """Otherwise the clause lookup would answer it and the search would not be measured."""
    assert [q.id for q in dataset.questions if find_clause_references(q.question)] == []
