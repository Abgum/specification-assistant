import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from tender_assistant.answering import ModelAnswer
from tender_assistant.config import Settings
from tender_assistant.db import Connection
from tender_assistant.evals.dataset import Dataset, Evidence, Question
from tender_assistant.evals.failures import classify_failure
from tender_assistant.evals.judge import Verdict
from tender_assistant.evals.metrics import (
    clause_matches,
    cohen_kappa,
    passes_rules,
    recall_at,
    reciprocal_rank,
)
from tender_assistant.evals.report import agreement, render, write_scoring_sheet
from tender_assistant.evals.runner import Run, estimate_cost, run_full
from tender_assistant.providers.embedding import FakeEmbedding
from tender_assistant.providers.llm import FakeLLM
from tender_assistant.tracing import Trace

# --- metrics ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("expected", "actual", "result"),
    [("9.3", "9.3.b", True), ("9.3.b", "9.3", True), ("9.3", "9.31", False), ("9.3", "9.4", False)],
)
def test_clause_matches(expected: str, actual: str, result: bool) -> None:
    assert clause_matches(expected, actual) is result


def test_ranking_metrics() -> None:
    ranked = ["1.1", "2.1.a", "3.1", "4.1", "5.1", "6.1"]
    assert recall_at(["2.1", "6.1"], ranked, 5) == 0.5
    assert reciprocal_rank(["2.1"], ranked) == 0.5
    assert reciprocal_rank(["9.9"], ranked) == 0


def test_rules_need_one_alternative_of_every_group() -> None:
    rules = [["on gün", "10 gün"], ["durdur"]]
    assert passes_rules("10 GÜN sonra iş DURDURULUR.", rules)
    assert not passes_rules("10 gün", rules)


def test_cohen_kappa() -> None:
    assert cohen_kappa([2, 2, 0, 0], [2, 2, 0, 0]) == 1
    assert cohen_kappa([2, 0, 2, 0], [2, 2, 0, 0]) == 0
    assert cohen_kappa([2, 2], [2, 2]) is None


# --- failure classes -------------------------------------------------------


def question(**changes: object) -> Question:
    values: dict[str, object] = {
        "id": "t1",
        "type": "single",
        "question": "iş programı kaç gün içinde verilir",
        "version": None,
        "evidence": [Evidence(clause="1.1", quote="yirmi gün")],
        "expected_answer": "Yirmi gün.",
        "must_include": [["yirmi gün"]],
        "reviewed": False,
    }
    return Question.model_validate(values | changes)


def trace(number: str, version: str) -> Trace:
    return Trace(
        id=1,
        created_at=datetime.now(UTC),
        question="",
        spec_key="demo",
        version_date=date.fromisoformat(version),
        search_mode="hybrid",
        retrieved=[{"number": number, "version_date": version}],
        model="m",
        input_tokens=0,
        output_tokens=0,
        cost_usd=0,
        duration_ms=0,
        outcome="answered",
        answer="",
        source_ids=[],
        detail=None,
    )


@pytest.mark.parametrize(
    ("number", "version", "expected"),
    [
        ("1.1", "2024-01-01", "stale_data"),
        ("2.1", "2026-01-01", "retrieval_error"),
        ("1.1", "2026-01-01", "model_error"),
    ],
)
def test_failure_class(number: str, version: str, expected: str) -> None:
    assert classify_failure(question(), trace(number, version), date(2026, 1, 1)) == expected


# --- the whole run with fakes ----------------------------------------------


def dataset(*questions: Question) -> Dataset:
    return Dataset(spec_key="demo", current_version=date(2026, 1, 1), questions=list(questions))


def respond(schema: type[BaseModel], user: str) -> BaseModel:
    """Answers from the chunk that mentions the program, refuses everything else."""
    if schema is Verdict:
        return Verdict(reason="Aynı.", score=2)
    chunks = json.loads(user.split("<belge_parcalari>")[1].split("</belge_parcalari>")[0])
    if "iş programı" not in user.split("<soru>")[1]:
        return ModelAnswer(answerable=False, answer="", used_chunk_ids=[])
    chunk = next(item for item in chunks if item["madde"] == "1.1")
    return ModelAnswer(answerable=True, answer=chunk["metin"], used_chunk_ids=[chunk["id"]])


@pytest.fixture
def run(
    two_versions: Connection, embedder: FakeEmbedding, settings: Settings, database_url: str
) -> tuple[Run, Dataset]:
    two_versions.commit()
    questions = dataset(
        question(id="right"),
        question(id="wrong", must_include=[["kırk gün"]]),
        question(id="old", version=date(2024, 1, 1), must_include=[["on beş gün"]]),
        question(
            id="none",
            type="unanswerable",
            question="yemek tarifi",
            evidence=[],
            expected_answer=None,
            must_include=[],
        ),
    )
    local = settings.model_copy(update={"database_url": database_url})
    return run_full(embedder, FakeLLM(respond), local, questions), questions


@pytest.mark.db
class TestRun:
    def test_every_question_is_measured_in_every_mode(self, run: tuple[Run, Dataset]) -> None:
        hybrid = {r.question_id: r for r in run[0].answers if r.mode == "hybrid"}
        assert len(run[0].answers) == 12
        assert [hybrid[i].correct for i in ("right", "wrong", "old", "none")] == [
            True,
            False,
            True,
            True,
        ]
        assert hybrid["wrong"].failure == "model_error"
        assert hybrid["wrong"].judge_score is None  # the rule check failed first
        assert hybrid["right"].source_correct

    def test_scoring_sheet_hides_the_judge_and_keeps_human_work(
        self, run: tuple[Run, Dataset], tmp_path: Path
    ) -> None:
        path = tmp_path / "human.yaml"
        write_scoring_sheet(*run, path)
        assert "judge" not in path.read_text("utf-8").split("\n", 3)[3]
        assert "not measured yet" in agreement(run[0], path)

        sheet = yaml.safe_load(path.read_text("utf-8"))
        for item in sheet:
            item["human_score"] = 2
        path.write_text(yaml.safe_dump(sheet), "utf-8")
        assert f"{len(sheet)} of {len(sheet)} identical" in agreement(run[0], path)

        write_scoring_sheet(*run, path)
        assert len(list(tmp_path.glob("human-*.yaml"))) == 1

    def test_report_shows_review_state(self, run: tuple[Run, Dataset]) -> None:
        text = render(*[run[0], run[0]], run[1])
        total = len(run[1].questions)
        assert f"0 of {total} questions were checked" in text
        assert "drafts" in text
        checked = [q.model_copy(update={"reviewed": True}) for q in run[1].questions]
        done = render(run[0], None, run[1].model_copy(update={"questions": checked}))
        assert f"All {total} questions were checked" in done
        assert "drafts" not in done
        assert "| Hybrid (RRF) |" in text
        assert "Correct answer" in text

    def test_report_has_no_empty_answer_columns(self, run: tuple[Run, Dataset]) -> None:
        text = render(run[0], None, run[1])
        assert "| Search | recall@5 | MRR |\n" in text
        assert "–" not in text
        assert "questions that have an answer in the document" in text

    def test_estimate_covers_all_calls(
        self, two_versions: Connection, embedder: FakeEmbedding, settings: Settings
    ) -> None:
        estimate = estimate_cost(
            two_versions, embedder, FakeLLM(respond), settings, dataset(question())
        )
        assert (estimate.answer_calls, estimate.judge_calls) == (3, 3)
        assert estimate.usd is not None and estimate.usd > 0
