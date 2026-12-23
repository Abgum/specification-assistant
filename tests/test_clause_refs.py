import pytest

from tender_assistant.clause_refs import find_clause_references


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Madde 12 ne diyor?", ["12"]),
        ("12. madde ne diyor?", ["12"]),
        ("12 nci maddenin 4 üncü fıkrası", ["12.4"]),
        ("9'uncu maddenin üçüncü fıkrası nedir?", ["9.3"]),
        ("MADDE 12.4.a kapsamı", ["12.4.a"]),
        ("12.1.a neyi düzenler?", ["12.1.a"]),
        ("madde 21 ve madde 22 farkı", ["21", "22"]),
        ("4735 sayılı Kanunun 20 nci maddesi", []),
        ("4735 sayılı Kanunun 19, 20 ve 21 inci maddelerine göre", []),
        ("30.07.2025 tarihinde ne değişti?", []),
        ("%2.5 muafiyet olur mu?", []),
        ("Yüklenici 10 gün içinde ne yapmalı?", []),
    ],
)
def test_references(question: str, expected: list[str]) -> None:
    assert find_clause_references(question) == expected
