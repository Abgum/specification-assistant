"""Find clause numbers mentioned in a question."""

import re

from tender_assistant.text import tr_lower

_ORDINALS = {
    "birinci": 1, "ikinci": 2, "üçüncü": 3, "dördüncü": 4, "beşinci": 5,
    "altıncı": 6, "yedinci": 7, "sekizinci": 8, "dokuzuncu": 9, "onuncu": 10,
}  # fmt: skip
_SUFFIX = r"(?:\.|\s*['’]?\s*(?:inci|ıncı|uncu|üncü|nci|ncı|ncu|ncü))?"
_PART = r"(\d{1,3})(?:[./](\d{1,2}))?(?:[./]([a-zçğıöşü]))?"
_AFTER_WORD = re.compile(rf"\bmadde\s+{_PART}\b")  # "madde 12", "madde 12.4.a"
_BEFORE_WORD = re.compile(rf"(?<![\d.,/%]){_PART}{_SUFFIX}\s+madde")  # "12 nci madde"
_BARE = re.compile(r"(?<![\d.,/%])(\d{1,2})\.(\d{1,2})(?:\.([a-zçğıöşü]))?(?![\w.,]*\d)\b")
_PARAGRAPH = re.compile(rf"\w*[\s,]+(?:(\d{{1,2}}){_SUFFIX}|({'|'.join(_ORDINALS)}))\s+fıkra")


def find_clause_references(question: str) -> list[str]:
    """Return numbers such as "12", "12.4" or "12.4.a", in order, without repeats.

    Articles of laws ("4735 sayılı Kanunun 20 nci maddesi") are not clauses of the
    specification and are skipped.
    """
    text = tr_lower(question)
    found: dict[str, None] = {}
    for pattern in (_AFTER_WORD, _BEFORE_WORD, _BARE):
        for match in pattern.finditer(text):
            if re.search(r"kanun\w*[\s\d,]*(?:ve\s+)?$", text[: match.start()]):
                continue
            article, paragraph, letter = match.groups()
            if paragraph is None and (named := _PARAGRAPH.match(text, match.end())):
                paragraph = named[1] or str(_ORDINALS[named[2]])
            found[".".join(part for part in (article, paragraph, letter) if part)] = None
    return list(found)
