from datetime import date

import pytest
from pydantic import BaseModel

from tender_assistant.compare import (
    Change,
    Explanation,
    StoredClause,
    cached_explanation,
    compare,
    explain,
    load_clauses,
    title_changes,
    word_diff,
)
from tender_assistant.config import Settings
from tender_assistant.db import Connection
from tender_assistant.providers.llm import FakeLLM, LLMError
from tender_assistant.retrieval import find_document


def clause(number: str, body: str, title: str = "Başlık") -> StoredClause:
    article, paragraph = number.split(".")
    return StoredClause(int(article), int(paragraph), title, "s. 1", body)


INSURANCE = "Yüklenici inşaat sigortasını işe başlamadan yaptırmak zorundadır."
PROGRAM = "İş programı on beş gün içinde idareye teslim edilir."
SITE = "Şantiye işin sonunda temizlenir ve idareye bırakılır."


def kinds(changes: list[Change]) -> dict[str, str]:
    return {change.label: change.kind for change in changes}


def test_added_removed_changed_unchanged() -> None:
    old = [clause("1.1", INSURANCE), clause("1.2", PROGRAM), clause("2.1", "Eski kural kalktı.")]
    new = [
        clause("1.1", INSURANCE),
        clause("1.2", PROGRAM.replace("on beş", "yirmi")),
        clause("3.1", SITE),
    ]
    assert kinds(compare(old, new)) == {
        "1.1": "unchanged",
        "1.2": "changed",
        "2.1": "removed",
        "3.1": "added",
    }


def test_paragraphs_that_moved_up_are_still_matched() -> None:
    old = [
        clause("1.1", "Kaldırılan eski hüküm."),
        clause("1.2", INSURANCE),
        clause("1.3", PROGRAM),
    ]
    new = [clause("1.1", INSURANCE), clause("1.2", PROGRAM.replace("on beş", "yirmi"))]
    assert kinds(compare(old, new)) == {
        "1.1": "removed",
        "1.2 → 1.1": "renumbered",
        "1.3 → 1.2": "changed",
    }


def test_amendment_notes_and_quote_marks_are_not_changes() -> None:
    old = clause("1.1", "İş %30’unu geçemez.")
    new = clause("1.1", "(Değişik fıkra: 30/07/2025-32971 R.G./5.md.) İş %30'unu geçemez.")
    assert compare([old], [new])[0].kind == "unchanged"


def test_word_diff() -> None:
    segments = [(s.kind, s.text) for s in word_diff("en çok üç ay içinde", "aynı ay içinde")]
    assert segments == [("deleted", "en çok üç"), ("inserted", "aynı"), ("equal", "ay içinde")]


def test_title_changes() -> None:
    assert title_changes([clause("1.1", "a", "Eski")], [clause("1.1", "a", "Yeni")]) == [
        (1, "Eski", "Yeni")
    ]


@pytest.mark.db
class TestExplanation:
    def change(self, db: Connection) -> Change:
        versions = [find_document(db, "demo", date(year, 1, 1)).id for year in (2024, 2026)]
        old, new = (load_clauses(db, version) for version in versions)
        changes = compare(old, new)
        assert [c.label for c in changes if c.kind == "added"] == ["2.3"]
        return next(c for c in changes if c.kind == "changed")

    def test_is_generated_once(self, two_versions: Connection, settings: Settings) -> None:
        def respond(schema: type[BaseModel], user: str) -> BaseModel:
            return Explanation(explanation="Süre uzadı.")

        llm = FakeLLM(respond)
        change = self.change(two_versions)
        assert change.label == "1.1"
        assert cached_explanation(two_versions, settings, change) is None
        assert explain(two_versions, llm, settings, change) == "Süre uzadı."
        assert explain(two_versions, llm, settings, change) == "Süre uzadı."
        assert len(llm.calls) == 1

    def test_invented_number_is_rejected(
        self, two_versions: Connection, settings: Settings
    ) -> None:
        llm = FakeLLM(lambda schema, user: Explanation(explanation="Süre 45 güne çıktı."))
        change = self.change(two_versions)
        with pytest.raises(LLMError, match="45"):
            explain(two_versions, llm, settings, change)
        assert cached_explanation(two_versions, settings, change) is None
