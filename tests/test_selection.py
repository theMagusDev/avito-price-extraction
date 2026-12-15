import numpy as np
import pandas as pd
import pytest

from src.candidates import candidates
from src.features import features
from src.selection import best_candidates, decide, oracle_miss


def sample():
    frame = pd.DataFrame(
        {
            "chat_id": ["007", "008", "009"],
            "messages": [
                [{"side": False, "text": s}]
                for s in ["12к или 13к? Тогда 12к", "Торг?", "15к"]
            ],
            "vertical": "Goods",
            "target": ["12к", "NONE", "17к"],
        }
    )
    return frame.assign(spans=frame.messages.map(candidates))


def test_selection():
    chats = sample()
    best = best_candidates(chats, np.array([0.25, 0.6, 0.65, 0.45]))
    assert decide(best, 0.5).target_price.tolist() == ["12к", "NONE", "NONE"]
    assert decide(best, 0.45).target_price.tolist() == ["12к", "NONE", "15к"]
    assert decide(best, 0.7).target_price.tolist() == ["NONE"] * 3
    assert np.isnan(best.score.iloc[1])
    assert [oracle_miss(r.target, r.spans) for r in chats.itertuples()] == [
        False,
        False,
        True,
    ]
    assert oracle_miss("15к", [])
    assert sum(s.text == "12к" for s in chats.spans.iloc[0]) == 2


@pytest.mark.parametrize("text", [True, False])
def test_feature_isolation(text):
    chats = sample()
    x = features(chats, text)
    assert x.equals(
        features(chats.assign(target="other", chat_id="unused", miss=True), text)
    )
    assert len(x) == 4
    if text:
        assert x.iloc[0] != x.iloc[2] and "13к" in x.iloc[0]
    else:
        assert x.repeats.tolist() == [2, 1, 2, 1]
        assert x["rank"].tolist() == [2, 1, 2, 1]
