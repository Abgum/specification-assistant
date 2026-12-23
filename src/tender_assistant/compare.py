"""Compare two versions of a specification.

Code matches the clauses and finds the difference. The model only puts a found
difference into one sentence, and its numbers are checked against the text.
"""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel

from tender_assistant.config import Settings
from tender_assistant.db import Connection, many, one
from tender_assistant.domain import page_label
from tender_assistant.prompting import DATA_RULE, data_block
from tender_assistant.providers.llm import LLMError, LLMProvider
from tender_assistant.text import squash, strip_annotations, tr_lower

# Below this share of common words two clauses are treated as different rules.
MIN_SIMILARITY = 0.5
# A paragraph that kept its number but was rewritten may share fewer words.
MIN_SIMILARITY_SAME_NUMBER = 0.2

ChangeKind = Literal["added", "removed", "changed", "renumbered", "unchanged"]


@dataclass(frozen=True)
class StoredClause:
    article: int
    paragraph: int
    title: str
    page_label: str
    body: str

    @property
    def number(self) -> str:
        return f"{self.article}.{self.paragraph}"

    @property
    def rule(self) -> str:
        """The text without amendment notes and typographic differences."""
        text = squash(strip_annotations(self.body)).replace("’", "'").replace("–", "-")
        return re.sub(r"\s+([,.;:)])", r"\1", text)


@dataclass(frozen=True)
class Segment:
    kind: Literal["equal", "deleted", "inserted"]
    text: str


@dataclass(frozen=True)
class Change:
    kind: ChangeKind
    old: StoredClause | None
    new: StoredClause | None
    segments: list[Segment]

    @property
    def label(self) -> str:
        if self.old and self.new and self.old.number != self.new.number:
            return f"{self.old.number} → {self.new.number}"
        clause = self.new or self.old
        assert clause is not None
        return clause.number


def load_clauses(connection: Connection, document_id: int) -> list[StoredClause]:
    rows = many(
        connection,
        """SELECT c.article, c.paragraph, c.title, c.body, c.page, d.pages_are_approximate
           FROM clauses c JOIN documents d ON d.id = c.document_id
           WHERE d.id = %s ORDER BY c.article, c.paragraph""",
        document_id,
    )
    return [
        StoredClause(
            row["article"],
            row["paragraph"],
            row["title"],
            page_label(row["page"], row["pages_are_approximate"]),
            row["body"],
        )
        for row in rows
    ]


def compare(old: list[StoredClause], new: list[StoredClause]) -> list[Change]:
    """All clauses of both versions, in the order of the new version."""
    pairs = match_clauses(old, new)
    matched_old = {pair[0].number for pair in pairs}
    partner = {pair[1].number: pair[0] for pair in pairs}
    changes = [_change(partner.get(clause.number), clause) for clause in new]
    changes += [_change(clause, None) for clause in old if clause.number not in matched_old]
    return sorted(changes, key=_position)


def match_clauses(
    old: list[StoredClause], new: list[StoredClause]
) -> list[tuple[StoredClause, StoredClause]]:
    """Pair clauses by similar wording, most similar first.

    Numbers alone are not enough: when a paragraph is deleted, the following ones
    move up. The same number only decides between equally similar candidates.
    """
    old_words = [_words(clause) for clause in old]
    new_words = [_words(clause) for clause in new]
    candidates = []
    for i, left in enumerate(old):
        for j, right in enumerate(new):
            similarity = _dice(old_words[i], new_words[j])
            same_number = left.number == right.number
            needed = MIN_SIMILARITY_SAME_NUMBER if same_number else MIN_SIMILARITY
            if similarity >= needed:
                same_article = left.article == right.article
                candidates.append((-round(similarity, 2), not same_number, not same_article, i, j))
    used_old: set[int] = set()
    used_new: set[int] = set()
    pairs = []
    for *_, i, j in sorted(candidates):
        if i not in used_old and j not in used_new:
            used_old.add(i)
            used_new.add(j)
            pairs.append((old[i], new[j]))
    return pairs


def _words(clause: StoredClause) -> Counter[str]:
    return Counter(re.findall(r"\w+", tr_lower(clause.rule)))


def _dice(left: Counter[str], right: Counter[str]) -> float:
    """Shared words divided by the average length. 1.0 means the same words."""
    total = left.total() + right.total()
    if total == 0:
        return 1.0  # both paragraphs are repealed and hold only a note
    return 2 * (left & right).total() / total


def _change(old: StoredClause | None, new: StoredClause | None) -> Change:
    if old is None and new is not None:
        return Change("added", None, new, [Segment("inserted", new.body)])
    if new is None and old is not None:
        return Change("removed", old, None, [Segment("deleted", old.body)])
    assert old is not None and new is not None
    if old.rule != new.rule:
        return Change("changed", old, new, word_diff(old.rule, new.rule))
    kind: ChangeKind = "unchanged" if old.number == new.number else "renumbered"
    return Change(kind, old, new, [Segment("equal", new.rule)])


def _position(change: Change) -> tuple[int, int]:
    clause = change.new or change.old
    assert clause is not None
    return clause.article, clause.paragraph


def word_diff(old: str, new: str) -> list[Segment]:
    before, after = old.split(), new.split()
    segments: list[Segment] = []
    matcher = SequenceMatcher(None, before, after, autojunk=False)
    for operation, i1, i2, j1, j2 in matcher.get_opcodes():
        if operation == "equal":
            segments.append(Segment("equal", " ".join(before[i1:i2])))
            continue
        if i2 > i1:
            segments.append(Segment("deleted", " ".join(before[i1:i2])))
        if j2 > j1:
            segments.append(Segment("inserted", " ".join(after[j1:j2])))
    return segments


def title_changes(old: list[StoredClause], new: list[StoredClause]) -> list[tuple[int, str, str]]:
    """(article, old title, new title) for articles whose heading changed."""
    before = {clause.article: clause.title for clause in old}
    after = {clause.article: clause.title for clause in new}
    return [
        (article, before[article], title)
        for article, title in after.items()
        if article in before and squash(before[article]) != squash(title)
    ]


# --- explanation -----------------------------------------------------------

EXPLAIN_PROMPT = f"""\
Bir ihale şartnamesi maddesinin eski ve yeni metni ile kodun bulduğu farklar veriliyor. Neyin \
değiştiğini, uygulamadaki etkisini öne çıkararak tek cümleyle Türkçe açıkla.

- Yalnızca verilen farkları anlat, başka fark arama ve yorum ekleme.
- Sayıları metinde yazdığı biçimde kullan.
- {DATA_RULE}"""


class Explanation(BaseModel):
    explanation: str


def cached_explanation(connection: Connection, settings: Settings, change: Change) -> str | None:
    row = one(
        connection,
        """SELECT explanation FROM change_explanations
           WHERE old_text_hash = %s AND new_text_hash = %s AND model = %s""",
        *_cache_key(settings, change),
    )
    return row["explanation"] if row else None


def explain(connection: Connection, llm: LLMProvider, settings: Settings, change: Change) -> str:
    """One sentence about a changed clause. Asked once, then read from the cache."""
    assert change.kind == "changed" and change.old and change.new
    if cached := cached_explanation(connection, settings, change):
        return cached
    differences = [
        {"islem": "silindi" if s.kind == "deleted" else "eklendi", "metin": s.text}
        for s in change.segments
        if s.kind != "equal"
    ]
    data = {"eski": change.old.rule, "yeni": change.new.rule, "farklar": differences}
    text = llm.complete(
        model=settings.llm.answer_model,
        system=EXPLAIN_PROMPT,
        user=data_block("degisiklik", data),
        schema=Explanation,
    ).output.explanation.strip()
    if invented := _numbers(text) - _numbers(f"{change.old.rule} {change.new.rule}"):
        raise LLMError(f"Açıklama reddedildi: metinde olmayan sayı {sorted(invented)}")
    connection.execute(
        """INSERT INTO change_explanations (old_text_hash, new_text_hash, model, explanation)
           VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
        (*_cache_key(settings, change), text),
    )
    connection.commit()
    return text


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+", text))


def _cache_key(settings: Settings, change: Change) -> tuple[str, str, str]:
    assert change.old and change.new
    hashes = [
        hashlib.sha256(clause.rule.encode()).hexdigest() for clause in (change.old, change.new)
    ]
    return hashes[0], hashes[1], settings.llm.answer_model
