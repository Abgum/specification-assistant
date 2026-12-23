"""Clauses -> searchable chunks."""

from tender_assistant.domain import Chunk, Clause
from tender_assistant.text import strip_annotations


def build_chunks(clauses: list[Clause], max_chars: int) -> list[Chunk]:
    """One chunk per clause; a long clause becomes one chunk per item.

    A piece repeats the clause's opening sentence, because "a) Doğal afetler."
    means nothing without "Mücbir sebepler ... şunlardır:". The title is stored
    with every chunk and is part of the searched text.
    """
    chunks: list[Chunk] = []
    for clause in clauses:
        if not strip_annotations(clause.text):
            continue  # a repealed paragraph holds only its "(Mülga ...)" note
        if len(clause.text) <= max_chars or not clause.items:
            chunks.append(_chunk(clause, clause.number, clause.text, clause.page))
            continue
        for item in clause.items:
            number = f"{clause.number}.{item.letter}" if item.letter else clause.number
            chunks.append(_chunk(clause, number, f"{clause.intro}\n{item.text}", item.page))
    return chunks


def _chunk(clause: Clause, number: str, text: str, page: int | None) -> Chunk:
    return Chunk(
        number=number,
        title=clause.title,
        page=page,
        text=text,
        search_text=f"{clause.title}\n{strip_annotations(text)}",
    )
