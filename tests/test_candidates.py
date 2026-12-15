import pytest

from src.candidates import Span, candidates, normalize
from src.data import occurrences, serialize, token_span


def test_positions():
    chat = [{"side": i == 1, "text": "🚲 12,5К? 12,5К"} for i in range(3)]
    text, starts = serialize("Goods", chat)
    spans = candidates(chat)
    assert spans == [Span(i, j, j + 5, "12,5К") for i in (0, 2) for j in (2, 9)]
    for i, a, b, value in spans:
        assert chat[i]["text"][a:b] == text[starts[i] + a : starts[i] + b] == value
    assert occurrences(chat, "12", False) == [
        Span(i, j, j + 2, "12") for i in (0, 2) for j in (2, 9)
    ]
    assert token_span([(0, 0), (2, 4), (4, 7), (0, 0)], 3, 7) == (1, 2, False)
    assert token_span([(0, 0), (2, 4), (4, 7), (0, 0)], 2, 7) == (1, 2, True)


def test_alternatives():
    chat = [{"side": False, "text": "до 5 т.р. или 6тр?"}]
    assert [s.text for s in candidates(chat)] == ["5 т.р.", "5 т.р", "5 т", "6тр"]
    assert [s.text for s in candidates(chat, extended=False)] == ["5 т", "6"]


@pytest.mark.parametrize(
    "text,value,unit",
    [
        ("12,5к", 12500, None),
        ("2 ляма", 2000000, None),
        ("12 000 ₽", 12000, "RUB"),
        ("1.250.000", 1250000, None),
        ("6тр", 6000, "RUB"),
        ("9 т.р.", 9000, "RUB"),
        ("20 $", 20, "USD"),
        ("25€", 25, "EUR"),
        ("1500", 1500, None),
    ],
)
def test_value(text, value, unit):
    assert normalize(text) == (value, unit, "ok")


@pytest.mark.parametrize(
    "text,status", [("12", "scale"), ("12.000", "separator"), ("пять", "unsupported")]
)
def test_uncertainty(text, status):
    assert normalize(text).status == status
