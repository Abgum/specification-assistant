from pathlib import Path

import pytest

from tender_assistant.domain import Clause, Paragraph
from tender_assistant.parsing.chunks import build_chunks
from tender_assistant.parsing.clauses import parse_clauses
from tender_assistant.parsing.errors import (
    DocumentError,
    NoClausesError,
    ScannedPdfError,
    UnreadableDocumentError,
)
from tender_assistant.parsing.paragraphs import read_document
from tests.helpers import NEW, OLD, write_blank_pdf, write_docx


def parse(*lines: str) -> dict[str, Clause]:
    return {c.number: c for c in parse_clauses([Paragraph(line, 1) for line in lines])}


# --- structure -------------------------------------------------------------


def test_articles_paragraphs_and_bents() -> None:
    clauses = parse(
        "Amaç",
        "Madde 1 - (1) Birinci.",
        "Süreler",
        "Madde 2 - (1) Şunlar aranır:",
        "a) İlk,",
        "ç) Dördüncü,",
        "(2) Son.",
    )
    assert list(clauses) == ["1.1", "2.1", "2.2"]
    assert clauses["2.1"].title == "Süreler"
    assert [item.letter for item in clauses["2.1"].items] == ["a", "ç"]


def test_section_heading_does_not_leak_into_previous_article() -> None:
    clauses = parse(
        "Amaç", "Madde 1 - (1) Bir.", "İKİNCİ BÖLÜM", "İşyerleri", "Teslim", "Madde 2 - (1) İki."
    )
    assert clauses["1.1"].text == "Bir."
    assert clauses["2.1"].title == "Teslim"


def test_paragraph_that_starts_in_the_middle_of_a_line() -> None:
    clauses = parse("Alt", "Madde 5 - (1) Ödeme yapılabilir.(2) İhale yapılır.3) İdare ister.")
    assert [c.intro for c in clauses.values()] == [
        "Ödeme yapılabilir.",
        "İhale yapılır.",
        "İdare ister.",
    ]


def test_reference_to_another_paragraph_is_not_a_split() -> None:
    clauses = parse("Alt", "Madde 5 - (1) Birinci fıkranın (a) ve (2) numaralı bentleri uygulanır.")
    assert list(clauses) == ["5.1"]


def test_amendment_note_before_first_paragraph() -> None:
    clauses = parse("Süre", "Madde 29 –(Değişik: RG-16/7/2011-27996) (1) Metin.", "(2) Devam.")
    assert clauses["29.1"].intro == "Metin."


def test_text_after_the_last_bent_is_kept() -> None:
    clause = parse("Fesih", "Madde 47 - (1) Haller:", "a) Bir,", "hallerinde feshedilir.")["47.1"]
    assert clause.items[-1].letter is None
    assert clause.text.endswith("hallerinde feshedilir.")


def test_decimal_numbering_style() -> None:
    clauses = parse("Madde 12 - Teminat", "12.1. Teminat verilir.", "a) Nakit,", "12.2. İade.")
    assert list(clauses) == ["12.1", "12.2"]
    assert clauses["12.1"].title == "Teminat"
    assert clauses["12.1"].items[0].letter == "a"


def test_document_without_clauses_is_an_error() -> None:
    with pytest.raises(NoClausesError):
        parse("Serbest metin.")


# --- chunks ----------------------------------------------------------------


def test_long_clause_is_split_and_repeats_its_opening() -> None:
    clauses = parse("Süre", "Madde 3 - (1) Haller:", "a) " + "x" * 80, "b) " + "y" * 80)
    chunks = build_chunks(list(clauses.values()), max_chars=100)
    assert [chunk.number for chunk in chunks] == ["3.1.a", "3.1.b"]
    assert all(chunk.text.startswith("Haller:") for chunk in chunks)
    assert all(chunk.search_text.startswith("Süre") for chunk in chunks)


def test_repealed_paragraph_is_a_clause_but_not_a_chunk() -> None:
    clauses = parse("Alt", "Madde 4 - (1) (Mülga: RG-16/7/2011-27996)")
    assert "4.1" in clauses
    assert build_chunks(list(clauses.values()), 1800) == []


# --- files -----------------------------------------------------------------


def test_scanned_pdf_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ScannedPdfError, match="taranmış"):
        read_document(write_blank_pdf(tmp_path / "scan.pdf"))


@pytest.mark.parametrize("name", ["broken.pdf", "broken.docx"])
def test_broken_file(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(b"not a document")
    with pytest.raises(UnreadableDocumentError):
        read_document(path)


def test_unsupported_type(tmp_path: Path) -> None:
    with pytest.raises(DocumentError, match="Desteklenmeyen"):
        read_document(tmp_path / "notes.txt")


def test_docx_without_layout_hints_has_no_pages(tmp_path: Path) -> None:
    document = read_document(write_docx(tmp_path / "a.docx", ["Amaç", "Madde 1 - (1) Bir."]))
    assert [p.page for p in document.paragraphs] == [None, None]


# --- the real documents ----------------------------------------------------


@pytest.fixture(scope="module")
def old() -> dict[str, Clause]:
    return {c.number: c for c in parse_clauses(read_document(OLD).paragraphs)}


@pytest.fixture(scope="module")
def new() -> dict[str, Clause]:
    return {c.number: c for c in parse_clauses(read_document(NEW).paragraphs)}


@pytest.mark.parametrize("version", ["old", "new"])
def test_numbering_is_complete(version: str, request: pytest.FixtureRequest) -> None:
    clauses = request.getfixturevalue(version)
    by_article: dict[int, list[int]] = {}
    for clause in clauses.values():
        by_article.setdefault(clause.article, []).append(clause.paragraph)
    assert list(by_article) == list(range(1, 52))
    for paragraphs in by_article.values():
        assert paragraphs == list(range(1, len(paragraphs) + 1))
    assert all(clause.title and clause.page for clause in clauses.values())


def test_pages_match_the_pdf(old: dict[str, Clause]) -> None:
    assert (old["1.1"].page, old["22.1"].page, old["47.1"].page) == (1, 13, 28)


def test_footnotes_and_page_numbers_are_removed(old: dict[str, Clause]) -> None:
    assert "düzenlemesinin yürürlüğü durdurulmuştur" not in old["4.1"].text
    assert "kararı)" in old["4.1"].text  # the "1" marker after "kararı" is gone
    assert not any("dilekçemde yazılı" in clause.text for clause in old.values())


def test_known_changes_between_versions(old: dict[str, Clause], new: dict[str, Clause]) -> None:
    assert "2.3" not in old and "2.3" in new
    assert "on beş gün önce" in new["11.1"].text
    assert new["20.4"].intro.startswith("İhale dokümanında, sözleşme imzalanmadan önce")
