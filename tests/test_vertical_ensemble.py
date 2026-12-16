"""Synthetic chats only. Exercise split boundaries and exact decisions."""

import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

from src import vertical_ensemble as ve
from src.ensemble import NONE, vote
from src.final_ensemble import LONG, SHORT, Q


def data():
    n = 24
    x = pd.DataFrame(
        {
            "chat_id": list(map(str, range(n))),
            "vertical": ["Goods"] * 22 + ["Services"] * 2,
            "messages": [[{"side": False, "text": "10 20"}]] * n,
        }
    )
    gold = x[["chat_id", "vertical"]].assign(target=["10", NONE] * 12)
    for i, m in enumerate((*SHORT, *LONG)):
        x[m + "_best"] = np.where((x.index + i) % 7 == 0, "20", "10")
        x[m + "_margin"] = np.tile([-1.0, -2.0, 2.0, 0.0], 6)
        x[m + "_best_score"] = x[m + "_margin"]
        x[m + "_null_score"] = 0.0
        if m in SHORT:
            x[m + "_long"] = False
    x[Q + "_best"] = ["20", "", "10", ""] * 6
    x[Q + "_logp_generated"] = -0.1
    x[Q + "_contract_ok"] = 1
    return x, gold


def test_majority_and_gate():
    rows = np.array(list(product([NONE, "1", "1к", "2", "3"], repeat=5)))
    assert ve.majority(rows).tolist() == [vote(row) for row in rows]
    expected = [
        vote(row[:4]) if max(list(row[:4]).count(a) for a in row[:4]) >= 3 else row[4]
        for row in rows
    ]
    assert ve.majority(rows, fallback=4).tolist() == expected
    # With double NER, a 3:3 split still falls back to Base.
    assert (
        ve.majority(np.array([["1", NONE, NONE, "1", NONE]]), ve.WEIGHTS["ner"])[0]
        == "1"
    )


def test_rare_thresholds_and_fallback():
    x, g = data()
    ts = ve.threshold_maps(x, g)
    assert ts["tau25"]["Services"] == ts["local"]["Services"] == ts["limited"]["Goods"]
    assert ts["local"]["Realty"] == ts["limited"]["Goods"]
    opts, weak = ve.fixed(x)
    common, local = ve.choose_rule(g, opts, list(ve.FALLBACK), np.zeros_like(weak))
    assert set(local.values()) == {common}
    with pytest.raises(ValueError):
        ve.fit(x.assign(chat_id="dup"), g.assign(chat_id="dup"), np.arange(len(x)) % 3)


def test_inference_roundtrip_and_no_qwen():
    x, g = data()
    cfg, models = ve.fit(x, g, np.arange(len(x)) % 3)
    p = ve.predict(x, cfg, models)
    restored = json.loads(json.dumps(cfg))
    pd.testing.assert_frame_equal(p, ve.predict(x, restored, models))
    with pytest.raises(ValueError):
        ve.predict(x.assign(target=g.target), cfg, models)
    alt = x.assign(**{Q + "_best": "999", Q + "_logp_generated": -9.0})
    cols = ["lr_no_q", "lr_v_no_q", "encoders"]
    pd.testing.assert_frame_equal(p[cols], ve.predict(alt, cfg, models)[cols])


def test_inner_exclusion():
    x, g = data()
    folds = np.arange(len(g)) % 3
    cf = ve.crossfit(x, g, folds)
    g.loc[folds == 0, "target"] = "20"
    new = ve.crossfit(x, g, folds)
    pd.testing.assert_frame_equal(cf[folds == 0], new[folds == 0])


def test_bootstrap_and_sensitivity():
    gold = pd.DataFrame(
        {
            "vertical": ve.VERTICALS * 2,
            "target": ["10"] * 4 + [NONE] * 4,
            "chat_id": list("abcdefgh"),
        }
    )
    p = pd.DataFrame({ve.BASE: ["10"] * 3 + ["10к"] + [NONE] * 4, "new": gold.target})
    b = ve.paired(gold, p, 100)
    pd.testing.assert_frame_equal(b, ve.paired(gold, p, 100))
    macro = b[b.vertical == "macro"].set_index("method")
    assert macro.at["new", "delta"] == pytest.approx(0.25)
    assert macro.at["new", "delta"] == pytest.approx(
        ve.tables(gold, p).macro.diff().iloc[-1]
    )
    assert macro.at["new", "fixed"] == 1
    assert macro.at[ve.BASE, "high"] == 0
    s = ve.sensitivity(gold, p, macro.delta)
    assert s[s.method == "new"].low.eq(0).all()


def test_alternative_uses_only_long_models():
    x, _ = data()
    cfg = {
        "thresholds": dict.fromkeys(LONG, 0.0),
        "gate": dict.fromkeys(ve.VERTICALS, 0.5),
    }
    expected = ve.fixed(x)[0].gate50
    inputs = x.drop(columns=x.filter(regex="512").columns)
    np.testing.assert_array_equal(ve.alternative(inputs, cfg), expected)
    with pytest.raises(ValueError):
        ve.alternative(inputs.assign(target=NONE), cfg)
