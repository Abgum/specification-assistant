"""Plain data passed between modules. No I/O here."""

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class Paragraph:
    """One paragraph of a source document and the page it starts on."""

    text: str
    page: int | None


@dataclass(frozen=True)
class SourceDocument:
    paragraphs: list[Paragraph]
    page_count: int | None
    pages_are_approximate: bool


@dataclass(frozen=True)
class Item:
    """A piece of a clause: a bent such as ``a)`` or an unlettered paragraph."""

    letter: str | None
    text: str
    page: int | None


@dataclass
class Clause:
    """One fıkra. ``12.4`` is paragraph 4 of article 12."""

    article: int
    paragraph: int
    title: str
    page: int | None
    intro: str
    items: list[Item] = field(default_factory=list)

    @property
    def number(self) -> str:
        return f"{self.article}.{self.paragraph}"

    @property
    def text(self) -> str:
        return "\n".join([self.intro, *(item.text for item in self.items)])


@dataclass(frozen=True)
class Chunk:
    """What search returns: a whole clause, or one bent of a long clause."""

    number: str
    title: str
    page: int | None
    text: str
    search_text: str


def page_label(page: int | None, approximate: bool) -> str:
    """``s. 12`` for a PDF, ``s. ~12`` for a DOCX, whose pages are only a hint."""
    if page is None:
        return "sayfa bilgisi yok"
    return f"s. {'~' if approximate else ''}{page}"


@dataclass(frozen=True)
class RetrievedChunk:
    """A stored chunk with the reason it was retrieved."""

    chunk_id: int
    document_id: int
    version_date: date
    number: str
    title: str
    page: int | None
    pages_are_approximate: bool
    text: str
    score: float
    vector_rank: int | None = None
    vector_score: float | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None
    direct: bool = False

    @property
    def page_label(self) -> str:
        return page_label(self.page, self.pages_are_approximate)
