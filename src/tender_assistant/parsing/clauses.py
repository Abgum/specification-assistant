"""Paragraphs -> clauses, following the numbering of the specification.

Two numbering styles are understood:
    Madde 12 - (1) ... (2) ... a) ...      (general specification)
    Madde 12 - Başlık / 12.1. ... a) ...   (administrative specification)
"""

import re

from tender_assistant.domain import Clause, Item, Paragraph
from tender_assistant.parsing.errors import NoClausesError
from tender_assistant.text import strip_annotations

_ARTICLE = re.compile(r"Madde\s+(\d+)\s*[-–—.:]?\s*(.*)", re.IGNORECASE | re.DOTALL)
# An amendment note may stand between the article number and "(1)".
_LEADING_NOTE = re.compile(r"(\([^()]*\d{4}[^()]*\))\s*(?=\(1\))")
_PARAGRAPH = re.compile(r"\((\d+)\)\s*(.*)", re.DOTALL)
_LETTER = re.compile(r"\(?([a-zçğıöşü])\)\s*(.*)", re.DOTALL)
_SECTION = re.compile(r"\S+ BÖLÜM$")
MAX_TITLE_CHARS = 250


def parse_clauses(paragraphs: list[Paragraph]) -> list[Clause]:
    starts = [i for i, p in enumerate(paragraphs) if _ARTICLE.match(p.text)]
    if not starts:
        raise NoClausesError("Belgede 'Madde 1' biçiminde bir madde yapısı bulunamadı.")

    title_at = {start: _title_index(paragraphs, start) for start in starts}
    clauses: list[Clause] = []
    for position, start in enumerate(starts):
        if position + 1 < len(starts):
            following = starts[position + 1]
            next_title = title_at[following]
            end = following if next_title is None else next_title
        else:
            end = len(paragraphs)
        body = _drop_section_heading(paragraphs[start:end])
        title_index = title_at[start]
        title = "" if title_index is None else paragraphs[title_index].text
        clauses.extend(_parse_article(body, strip_annotations(title)))
    return clauses


def _title_index(paragraphs: list[Paragraph], start: int) -> int | None:
    """The title is the short line above "Madde N" that is not a sentence."""
    index = start - 1
    if index < 0:
        return None
    text = paragraphs[index].text
    is_body = text.endswith((".", ";", ",", ":")) or _PARAGRAPH.match(text) or _LETTER.match(text)
    return None if is_body or len(text) > MAX_TITLE_CHARS else index


def _drop_section_heading(body: list[Paragraph]) -> list[Paragraph]:
    """Cut a trailing "ÜÇÜNCÜ BÖLÜM / Projeler" that belongs to the next article."""
    for index, paragraph in enumerate(body):
        if _SECTION.search(paragraph.text) and len(paragraph.text) < 60:
            return body[:index]
    return body


def _parse_article(body: list[Paragraph], title: str) -> list[Clause]:
    match = _ARTICLE.match(body[0].text)
    assert match is not None
    article, first = int(match[1]), match[2]
    first = _LEADING_NOTE.sub(r"", first, count=1)
    decimal = re.compile(rf"{article}\.(\d+)\.?\s+(.*)", re.DOTALL)

    rest = body[1:]
    if not title and rest and decimal.match(rest[0].text):
        title, first = first, ""

    clauses: list[Clause] = []
    queue = ([Paragraph(first, body[0].page)] if first else []) + rest
    while queue:
        paragraph = queue.pop(0)
        numbered = _PARAGRAPH.match(paragraph.text) or decimal.match(paragraph.text)
        if numbered or not clauses:
            number = int(numbered[1]) if numbered else 1
            text = numbered[2] if numbered else paragraph.text
            text, remainder = _split_inline(text, number + 1)
            clauses.append(Clause(article, number, title, paragraph.page, text))
        else:
            text, remainder = _split_inline(paragraph.text, clauses[-1].paragraph + 1)
            _append_item(clauses[-1], Paragraph(text, paragraph.page))
        if remainder:
            queue.insert(0, Paragraph(remainder, paragraph.page))
    return clauses


def _split_inline(text: str, following: int) -> tuple[str, str]:
    """Split where the next paragraph starts in the middle of a line.

    The sources contain "...yapılabilir.(4) İhale..." and even "...geçemez.6) İdare...".
    Only the next expected number directly after a full stop counts.
    """
    match = re.search(rf"\.\(?{following}\)\s*(?=[A-ZÇĞİÖŞÜ(])", text)
    if match is None:
        return text, ""
    return text[: match.start() + 1], f"({following}) {text[match.end() :]}"


def _append_item(clause: Clause, paragraph: Paragraph) -> None:
    letter = _LETTER.match(paragraph.text)
    is_subitem = re.match(r"\d+\)", paragraph.text)
    if is_subitem and clause.items and clause.items[-1].letter:
        last = clause.items[-1]
        clause.items[-1] = Item(last.letter, f"{last.text}\n{paragraph.text}", last.page)
    else:
        clause.items.append(Item(letter[1] if letter else None, paragraph.text, paragraph.page))
