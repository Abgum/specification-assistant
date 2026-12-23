import pytest

from tender_assistant.domain import page_label
from tender_assistant.text import squash, strip_annotations, tr_lower


def test_turkish_lower_case() -> None:
    assert tr_lower("İŞ ARTIŞI Işık") == "iş artışı ışık"


def test_amendment_notes_are_removed_but_normal_parentheses_stay() -> None:
    text = "(Değişik ibare: 30/07/2025-32971 R.G./18.md., yürürlük: 01/09/2025) gecikme (ek süre)"
    assert strip_annotations(text) == "gecikme (ek süre)"


def test_squash_handles_non_breaking_spaces() -> None:
    assert squash("Madde\xa012\xa0- (1)") == "Madde 12 - (1)"


@pytest.mark.parametrize(
    ("page", "approximate", "label"),
    [(12, False, "s. 12"), (12, True, "s. ~12"), (None, True, "sayfa bilgisi yok")],
)
def test_page_label_marks_approximate_pages(
    page: int | None, approximate: bool, label: str
) -> None:
    assert page_label(page, approximate) == label
