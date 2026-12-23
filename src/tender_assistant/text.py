"""Turkish text helpers shared by indexing, search and comparison."""

import re

# Amendment notes such as "(Değişik fıkra: 08/08/2019-30856 R.G./24. md., ...)".
# A digit is required so that ordinary parentheses starting with "Ek" are kept.
_ANNOTATION = re.compile(r"\s*\((?:Değişik|Ek|Mülga|Yürürlüğün|Yeniden|İptal)\b[^()]*\d[^()]*\)")


def tr_lower(text: str) -> str:
    """Lower-case with Turkish rules: I -> ı, İ -> i."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def squash(text: str) -> str:
    """Collapse all whitespace, including non-breaking spaces."""
    return " ".join(text.split())


def strip_annotations(text: str) -> str:
    """Remove amendment notes. They describe the law's history, not its rule."""
    return _ANNOTATION.sub("", text).strip()
