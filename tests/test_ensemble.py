import json

import numpy as np
import pandas as pd
import pytest

from src.answer_selection import choose, crossfit, design, matrix, tune_threshold
from src.calibration import targets
from src.ensemble import (
    ENCODERS,
    EXTENDED,
    NONE,
    aligned,
    decisions,
    folds,
    inputs,
    load_ensemble,
    pool,
    predict,
    read_csv,
    save_ensemble,
    vote,
)
from src.ensemble_diagnostics import metrics


@pytest.fixture
def example():
    chats = pd.DataFrame(
        {
            "chat_id": ["007", "002"],
            "vertical": ["Goods", "Realty"],
            "messages": [
                [{"side": False, "text": "50 000 или 50000"}],
                [{"side": True, "text": "50000"}],
            ],
        }
    )
    p = pd.DataFrame(
        {
            "chat_id": ["002", "007"],
            "best": ["", "50 000"],
            "best_score": [-np.inf, 1.0],
            "null_score": [0.0, 0.0],
            "margin": [-np.inf, 1.0],
            "best_tokens": [0, 2],
            "target_price": [NONE, NONE],
        }
    )
    return chats, {m: p.copy() for m in ENCODERS}


def test_align_and_none(example, tmp_path):
    chats, files = example
    path = tmp_path / "example.csv"
    files["base"].to_csv(path, index=False)
    p = aligned(chats, read_csv(path))
    assert p.chat_id.tolist() == ["007", "002"]
    assert p.target_price.tolist() == [NONE, NONE]
    assert p.best.tolist() == ["50 000", ""]
    x = inputs(chats, files)
    assert decisions(x, dict.fromkeys(ENCODERS, -1e6), ENCODERS).ner.tolist() == [
        "50 000",
        NONE,
    ]


@pytest.mark.parametrize("ids", [["007"], ["007", "007"], ["007", "003"], ["007", 2]])
def test_ids(example, ids):
    with pytest.raises(ValueError):
        aligned(example[0], pd.DataFrame({"chat_id": ids}))


@pytest.mark.parametrize(
    "col,value",
    [
        ("margin", np.inf),
        ("margin", -np.inf),
        ("margin", np.nan),
        ("best", ""),
        ("best", NONE),
        ("best", "999"),
        ("best_score", 0.0),
        ("best_tokens", 0),
        ("vertical", "Transport"),
    ],
)
def test_reject_incompatible(example, col, value):
    chats, files = example
    files["ner"].loc[1, col] = value
    with pytest.raises(ValueError):
        inputs(chats, files)


def test_no_label_or_stored_threshold_leak(example):
    chats, files = example
    original = inputs(chats, files)
    files["base"] = files["base"].assign(
        is_correct=True, oracle=True, status="ok", target_price="junk"
    )
    pd.testing.assert_frame_equal(inputs(chats, files), original)
    with pytest.raises(ValueError):
        inputs(chats.assign(target=NONE), files)
    files["base"]["target"] = NONE
    with pytest.raises(ValueError):
        inputs(chats, files)
    assert list(
        matrix(pd.DataFrame({"target": [1], "is_correct": [1], "s_vote": [1]}), "s")
    ) == ["s_vote"]


def test_exact_pools_and_missing_support(example):
    f = ["50000", "50000"]
    top = ["50000", "50 000", "50 тысяч", ""]
    assert pool(f, top, "A") == ("50000",)
    assert pool(f, top, "B") == ("50000", "50 000", "50 тысяч")
    assert pool(f, top, "C") == ("NONE", "50000", "50 000", "50 тысяч")
    assert pool([NONE], [""], "C") == ("NONE",)
    chats, files = example
    files["base"].loc[1, "best"] = "50000"
    x = inputs(chats, files)
    pred = decisions(x, dict.fromkeys(ENCODERS, 0), ENCODERS)
    probs = {
        (m, "rich", k): np.array([0.7, 0.1])
        for m in ENCODERS
        for k in ["answer", "correct"]
    }
    d, _ = design(x, pred, probs, ENCODERS)
    row = d[d.text == "50000"].iloc[0]
    assert row.s_union == 1 and row.c_missing_ner and np.isnan(row.c_conf_ner)
    assert row.c_mean == pytest.approx(0.7)
    assert len(d) == 4
    winner, _ = choose(d, np.ones(len(d)), d.text.ne(NONE))
    assert winner.tolist() == ["50000", NONE]


@pytest.mark.parametrize(
    "answers,majority,plurality",
    [
        (["a", "b", "b", "c"], "a", "b"),
        (["a", "b", "b", "a"], "a", "a"),
        (["a", NONE, "b", "c"], "a", "a"),
        (["a", NONE, NONE, NONE], NONE, NONE),
        ([NONE, "b", "b"], "b", "b"),
    ],
)
def test_rules(answers, majority, plurality):
    assert vote(answers) == majority
    assert vote(answers, "plurality") == plurality


def test_weights_and_binary_votes():
    assert vote(["a", "b", NONE, NONE], "majority", 1) == "b"
    assert vote(["a", "b", NONE, NONE], "plurality", weights=[1, 3, 1, 1]) == "b"
    assert vote([NONE, "1", "2", "3"], "answerability") == "1"
    assert vote(["1", NONE, "1", NONE], "answerability") == NONE
    with pytest.raises(ValueError):
        vote(["1", NONE], "plurality", weights=[1, -1])


def test_tied_threshold_and_calibration():
    gold = pd.DataFrame(
        {
            "chat_id": list("abcd"),
            "vertical": ["Goods"] * 4,
            "target": ["2", "1", NONE, "1"],
        }
    )
    best = np.array(["2", "2", "3", ""])
    margin = np.array([2.0, 1.0, 1.0, -np.inf])
    t = tune_threshold(gold, best, margin)
    assert t == 2
    assert tune_threshold(gold, best, margin, [0.5]) == 0
    assert tune_threshold(gold, [""] * 4, [-np.inf] * 4) == 0
    assert metrics(gold, np.where(margin >= t, best, NONE))["Goods"] == 0.5
    labels = targets(gold.target, best)
    assert labels["answer"].tolist() == [True, True, False, True]
    assert labels["correct"].tolist() == [True, False, False, False]
    assert np.array_equal(labels["none"], ~labels["answer"])


def test_grouped_crossfit(example):
    chats, files = example
    x = pd.concat([inputs(chats, files)] * 30, ignore_index=True)
    x.chat_id = [str(i) for i in range(len(x))]
    g = x[["chat_id", "vertical"]].assign(
        target=["50 000", NONE, "50000", NONE, NONE, "50000"] * 10
    )
    outer = folds(g)
    assert set(outer) == set(range(5))
    assert np.array_equal(outer, folds(g))
    assert (
        g.assign(fold=outer)
        .groupby(["vertical", g.target.ne(NONE), "fold"])
        .size()
        .min()
        == 2
    )
    with pytest.raises(ValueError):
        folds(pd.concat([g, g]))
    for i in range(5):
        assert set(g.chat_id[outer == i]).isdisjoint(g.chat_id[outer != i])
    final, probs, _, inner = crossfit(x, g, ENCODERS)
    assert set(inner) == {0, 1, 2}
    assert final.shape == (60, 4)
    assert np.isfinite(probs).all().all()
    # Changing a positive string keeps the stratification fixed. Neither the
    # threshold nor the calibrator for this row can depend on its own gold.
    changed = g.copy()
    changed.loc[0, "target"] = "50000"
    new_final, new_probs, _, new_inner = crossfit(x, changed, ENCODERS)
    assert np.array_equal(inner, new_inner)
    held = inner == inner[0]
    pd.testing.assert_frame_equal(final[held], new_final[held])
    pd.testing.assert_frame_equal(probs[held], new_probs[held])


def test_optional_adapter(example):
    chats, files = example
    assert "qwen_best" not in inputs(chats, files)
    with pytest.raises(ValueError):
        inputs(chats, files, EXTENDED)
    files["qwen"] = pd.DataFrame(
        {
            "chat_id": chats.chat_id,
            "raw_response": ["50000", "9"],
            "target_price": ["50000", NONE],
            "contract_ok": [True, False],
            "format_error": [False, True],
            "absent_from_buyer": [False, True],
            "absent_from_visible": [False, True],
            "generation_truncated": [False, True],
            "prompt_truncated": False,
            "logp_none": -2,
            "p_none": np.exp(-2),
            "mean_logp": -0.2,
            "logp_generated": -0.4,
            "generated_tokens": 1,
        }
    )
    x = inputs(chats, files, EXTENDED)
    assert "qwen_margin" not in x
    assert x.qwen_best.tolist() == ["50000", ""]
    assert decisions(x, dict.fromkeys(ENCODERS, 0), EXTENDED).qwen.tolist() == [
        "50000",
        NONE,
    ]
    files["qwen"].loc[1, "target_price"] = "9"
    with pytest.raises(ValueError):
        inputs(chats, files, EXTENDED)


def test_roundtrip(example, tmp_path):
    chats, files = example
    path = tmp_path / "bundle.joblib"
    state = {
        "models": ENCODERS,
        "thresholds": {"exact": dict.fromkeys(ENCODERS, 0)},
        "voting": {"fallback": "base", "weights": {"inner": [1, 1, 1, 2]}},
    }
    save_ensemble(path, "weighted_inner", state)
    expected = predict({"state": state, "method": "weighted_inner"}, chats, files)
    actual = predict(load_ensemble(path), chats, files)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.target_price.tolist() == ["50 000", NONE]
    config = tmp_path / "selected_config.json"
    config.write_text(
        json.dumps({"method": "weighted_inner", **state}), encoding="utf8"
    )
    pd.testing.assert_frame_equal(predict(load_ensemble(config), chats, files), actual)
