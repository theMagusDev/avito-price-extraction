import json

import numpy as np
import pandas as pd
import pytest

from src.ensemble import NONE
from src.final_ensemble import (
    LONG,
    Q,
    answers,
    combine,
    features,
    load_final_ensemble,
    predict_final,
)
from src.final_research import crossfit
from src.final_selection import design
from src.final_spans import subset


def chats():
    return pd.DataFrame(
        {
            "chat_id": ["007", "7"],
            "messages": [[{"side": False, "text": "за 12,5К или 13 000"}]] * 2,
            "vertical": ["Goods", "Services"],
        }
    )


def raw():
    return pd.DataFrame(
        {
            "chat_id": ["7", "007"],
            "best": ["", "12,5К"],
            "best_score": ["-inf", "1"],
            "null_score": ["0", "1"],
            "margin": ["-inf", "0"],
            "target_price": ["NONE", "NONE"],
        }
    )


def test_strict_and_weighted_fallback():
    frame = pd.DataFrame(
        [
            ["a", "b", "b", "c", NONE],
            [NONE, "b", "b", "b", NONE],
            ["a", NONE, NONE, NONE, "b"],
        ],
        columns=[*LONG, Q],
    )
    cfg = {
        "models": list(frame),
        "fallback": LONG[0],
        "rule": "majority",
        "weights": [1] * 5,
    }
    assert list(combine(frame, cfg)) == ["a", "b", NONE]
    cfg.update(models=list(LONG), weights=[1] * 4)
    assert combine(frame.iloc[[0]], cfg)[0] == "a"
    cfg.update(rule="plurality")
    assert combine(frame.iloc[[0]], cfg)[0] == "b"


def test_json_inference_preserves_order_and_zero(tmp_path):
    cfg = {
        "version": "6C",
        "models": list(LONG[:3]),
        "rule": "majority",
        "thresholds": dict.fromkeys(LONG[:3], 0),
        "fallback": LONG[0],
        "weights": [1] * 3,
    }
    path = tmp_path / "selected_config.json"
    path.write_text(json.dumps(cfg))
    data = {m: raw() for m in cfg["models"]}
    loaded = load_final_ensemble(tmp_path)
    result = predict_final(loaded, chats(), data)
    assert list(result.chat_id) == ["007", "7"]
    assert list(result.target_price) == ["12,5К", NONE]
    with pytest.raises(ValueError):
        predict_final(loaded, chats().assign(target=NONE), data)
    with pytest.raises(ValueError):
        predict_final(loaded, chats(), {LONG[0]: raw()})


@pytest.mark.parametrize(
    "col,values",
    [
        ("chat_id", ["7", "7"]),
        ("chat_id", ["7", "8"]),
        ("margin", [0, 0]),
        ("best", ["", "NONE"]),
        ("best", ["", "12,5к"]),
    ],
)
def test_invalid_input(col, values):
    with pytest.raises(ValueError):
        features(chats(), {LONG[0]: raw().assign(**{col: values})})


def test_unique_options_no_gold_or_ids():
    x = features(chats(), {m: raw() for m in LONG[:3]})
    x[Q + "_best"] = ["13 000", ""]
    x[Q + "_logp_generated"] = [-1.0, -2.0]
    d = design(x, answers(x, dict.fromkeys(LONG[:3], 1)), LONG[:3])
    assert list(d.text) == [NONE, "12,5К", "13 000", NONE]
    assert list(d.chat) == [0, 0, 0, 1]
    assert not {"chat_id", "target"} & set(d)
    assert np.isfinite(d.drop(columns="text").astype(float)).all().all()
    assert d.loc[1, "support"] == 3 and d.loc[1, "votes"] == 0


def test_inner_labels_cannot_affect_own_vote():
    from src.final_research import MODELS

    x = pd.DataFrame({m + "_best": ["a"] * 6 for m in MODELS})
    for m in MODELS:
        x[m + "_margin"] = [-1.0, -2.0, -1.0, -2.0, -1.0, -2.0]
    gold = pd.DataFrame({"target": ["a", "NONE"] * 3, "vertical": ["Goods"] * 6})
    inner = np.repeat(np.arange(3), 2)
    votes = crossfit(x, gold, inner)
    gold.loc[:1, "target"] = ["NONE", "a"]
    pd.testing.assert_frame_equal(votes.iloc[:2], crossfit(x, gold, inner).iloc[:2])
    assert votes.iloc[0].eq("a").all()
    with pytest.raises(ValueError):
        crossfit(x, gold, np.full(6, -1))


def test_span_groups_remain_intact():
    extra = pd.DataFrame(
        {"chat": [0, 1, 1, 2, 2], "text": [NONE, NONE, "b", NONE, "c"]}
    )
    part, _ = subset((extra, pd.DataFrame({"x": [0, 1, 2]})), np.array([2, 0]))
    assert part.groupby("chat").text.apply(list).to_dict() == {
        0: [NONE, "c"],
        1: [NONE],
    }
