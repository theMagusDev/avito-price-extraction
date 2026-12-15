import pandas as pd
import pytest

from src.metrics import score


def example():
    gold = pd.DataFrame(
        {
            "chat_id": ["007", "008", "009", "010", "011"],
            "vertical": "Goods",
            "target": ["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"],
        }
    )
    return gold, pd.DataFrame(
        {
            "chat_id": gold.chat_id,
            "target_price": ["13 тысяч", "1 лям", "8к", "NONE", "NONE"],
        }
    )


def test_stepik():
    gold, pred = example()
    macro, table = score(gold, pred.iloc[::-1])
    assert list(table.loc["Goods"]) == [3, 3, 1, 1 / 3]
    assert macro == 1 / 12
    for i, v in enumerate(["Transport", "Realty", "Services"]):
        gold.loc[len(gold)] = [str(i), v, "1"]
        pred.loc[len(pred)] = [str(i), "1"]
        if i:
            gold.loc[len(gold)] = [v, v, "1"]
            pred.loc[len(pred)] = [v, "2"]
    assert score(gold, pred)[0] == pytest.approx((1 / 3 + 1 + 0.5 + 0.5) / 4)


@pytest.mark.parametrize("value", ["13 Тысяч", "13  тысяч", "13 тысяч "])
def test_literal(value):
    gold, pred = example()
    pred.loc[0, "target_price"] = value
    assert score(gold, pred)[0] == 0


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "missing",
        "unknown",
        "numeric",
        "vertical",
        "empty",
        "gold_duplicate",
    ],
)
def test_invalid(change):
    gold, pred = example()
    if change == "missing":
        pred = pred.iloc[1:]
    elif change == "vertical":
        gold.loc[0, "vertical"] = "Other"
    elif change == "gold_duplicate":
        gold.loc[0, "chat_id"] = "008"
    else:
        pred.loc[0, "chat_id"] = {
            "duplicate": "008",
            "unknown": "7",
            "numeric": 7,
            "empty": "",
        }[change]
    with pytest.raises(ValueError):
        score(gold, pred)
