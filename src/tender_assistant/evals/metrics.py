"""Pure functions: is the right clause there, and how good is a ranking."""

from collections.abc import Sequence

from tender_assistant.text import squash, tr_lower


def clause_matches(expected: str, actual: str) -> bool:
    """True if one number contains the other: "9.3" matches "9.3.b" but not "9.31"."""
    return f"{actual}.".startswith(f"{expected}.") or f"{expected}.".startswith(f"{actual}.")


def recall_at(expected: Sequence[str], ranked: Sequence[str], k: int) -> float:
    """Share of the expected clauses that are among the first k results."""
    found = sum(any(clause_matches(e, r) for r in ranked[:k]) for e in expected)
    return found / len(expected)


def reciprocal_rank(expected: Sequence[str], ranked: Sequence[str]) -> float:
    """1 / position of the first expected clause, 0 if it is absent."""
    for position, number in enumerate(ranked, start=1):
        if any(clause_matches(e, number) for e in expected):
            return 1 / position
    return 0.0


def passes_rules(answer: str, must_include: Sequence[Sequence[str]]) -> bool:
    """Every group needs at least one of its alternatives in the answer."""
    text = tr_lower(squash(answer))
    return all(any(tr_lower(option) in text for option in group) for group in must_include)


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def cohen_kappa(first: Sequence[int], second: Sequence[int]) -> float | None:
    """Agreement beyond chance. None when it is undefined (one label only)."""
    total = len(first)
    if total == 0:
        return None
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / total
    labels = set(first) | set(second)
    chance = sum((first.count(x) / total) * (second.count(x) / total) for x in labels)
    return None if chance == 1 else (observed - chance) / (1 - chance)
