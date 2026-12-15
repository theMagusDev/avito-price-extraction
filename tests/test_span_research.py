import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.data import VERTICALS
from src.ensemble import ENCODERS, NONE, folds, read_csv
from src.ensemble_audit import files, sources
from src.ensemble_diagnostics import metrics
from src.span_artifacts import write_stream
from src.span_decoder import Span, aggregate
from src.span_diagnostics import gap_report, oracle
from src.span_fusion import collect, distributions, rank_vote, summarize
from src.span_research import run, verify_folds
from src.span_selection import fit_selectors, subset


def row(chat_id, answers):
    spans = [
        Span(i, i, text, score, 0, i, i + len(text))
        for i, (text, score) in enumerate(answers)
    ]
    return {"chat_id": chat_id, **aggregate(spans, 0)}


def test_complete_soft_voting_and_none():
    # The only shared answer is rank 11 in both lists.
    records = {
        m: row("a", [(m + str(i), 1.01) for i in range(10)] + [("x", 1)])
        for m in ("base", "ner")
    }
    ids, p = distributions(records, "lse", 1)
    assert all(v.sum() == pytest.approx(1) and v[ids["x"]] > 0 for v in p.values())
    assert summarize(records, "lse")[0]["rule_soft_all_T1"] == "x"
    assert p["ner"][ids["base0"]] == 0
    records["base"] = row("a", [])
    assert summarize(records, "max")[0]["rule_soft_all_T2"] == NONE
    assert rank_vote([r["variants"]["max"] for r in records.values()], 3) == NONE


def test_support_of_alternatives():
    variants = [row("a", [(m, 2), ("x", 1)])["variants"]["max"] for m in ENCODERS]
    assert rank_vote(variants, 1) == "base"
    assert rank_vote(variants, 2) == "x"
    assert rank_vote(variants, 10, True) == "x"


def test_gap_conditions_on_reachable_prices():
    gold = pd.DataFrame({"target": ["1", "2", "3", NONE, "4", "5"]})
    data = collect(
        {
            "small": [row(str(i), [("1", 1), ("2", 1)]) for i in range(4)]
            + [row("4", []), row("5", [("5", 1)])]
        }
    )
    gap = (
        gap_report(gold, data, ("small",)).query("variant=='max'").set_index("gap_bin")
    )
    assert gap.at["close", "gold_in_two"] == 2
    assert gap.at["close", "top1_given_two"] == 0.5
    assert gap.at["single", "n"] == gap.at["empty", "n"] == 1
    assert gap.n.sum() == len(gold)


def test_ceiling_and_recovered_positives():
    gold = pd.DataFrame(
        {
            "chat_id": list("abcd"),
            "target": ["1", "2", "3", NONE],
            "vertical": VERTICALS,
        }
    )
    records = [row(i, [("1", 1), ("2", 0)]) for i in gold.chat_id]
    data = collect({m: records for m in ENCODERS})
    best = pd.DataFrame({m: ["1"] * 4 for m in ENCODERS})
    table = oracle(gold, data, ENCODERS, {"all": np.ones(4, bool)}, best)
    assert set(table.group) == {*ENCODERS, "qa", "four", "pool_c"}
    k3 = table.query("group=='four' and k==3 and variant=='max'").iloc[0]
    assert k3.hits == 2 and k3.coverage == pytest.approx(2 / 3)
    assert k3.new_vs_previous == k3.new_vs_k1 == k3.new_vs_pool_c == 1
    assert k3.macro_ceiling == metrics(gold, ["1", "2", NONE, NONE])["macro"]
    assert table.query("k==10").new_vs_previous.eq(0).all()


def test_inner_calibration_excludes_held_chats():
    records = [row(str(i), [("1", i), ("2", -i)]) for i in range(12)]
    data = collect({"small": records})
    _, d = subset(data, np.array([1, 3, 4, 7, 10, 11]))["max"]
    inner = np.arange(6) % 3
    seen = []

    class Model:
        def __init__(self, train):
            self.train = train

        def predict_proba(self, held):
            assert set(self.train.index).isdisjoint(held.index)
            seen.extend(held.index)
            return np.ones((len(held), 2)) / 2

    with patch("src.span_selection.logistic", side_effect=lambda x, y, w: Model(x)):
        fit_selectors(d, np.array(["1", NONE] * 3), inner)
    assert sorted(seen) == list(d.index)


def synthetic(split, n):
    return pd.DataFrame(
        {
            "chat_id": [split + str(i) for i in range(8 * n)],
            "vertical": VERTICALS * (2 * n),
            "target": (["1", "2", "1", "2"] + [NONE] * 4) * n,
            "messages": [[{"side": False, "text": "1 и 2"}]] * (8 * n),
        }
    )


def test_cpu_experiment(tmp_path):
    frames = {"holdout": synthetic("h", 6), "val": synthetic("v", 2)}
    folder = tmp_path / "artifacts/ensemble"
    folder.mkdir(parents=True)
    hold = frames["holdout"]
    split = hold[["chat_id"]].assign(fold=folds(hold))
    for i in range(5):
        train = split.fold != i
        split.loc[train, f"inner_{i}"] = folds(hold[train], 3)
    path = folder / "folds.csv"
    split.to_csv(path, index=False)
    for part, gold in frames.items():
        stage = (
            folder
            / "predictions"
            / ("holdout_oof" if part == "holdout" else "validation")
        )
        stage.mkdir(parents=True)
        methods = gold[["chat_id"]].assign(
            weighted_inner=NONE, majority_all=NONE, mts_limited=NONE
        )
        for j, (m, file) in enumerate(files(sources(tmp_path), part).items()):
            file.parent.mkdir(parents=True, exist_ok=True)
            gold[["chat_id"]].assign(best="1", margin=0).to_csv(file, index=False)
            methods[m + "_zero"] = methods[m + "_exact"] = NONE
            rows = [
                row(cid, [("1", i % 4 - j), ("2", j - i % 3), ("2", -1)])
                for i, cid in enumerate(gold.chat_id)
            ]
            write_stream(
                tmp_path / "artifacts/span_inference/full" / m,
                gold,
                rows,
                m,
                part,
                "full",
                {"test": True},
            )
        methods.to_csv(stage / "methods.csv", index=False)
    with patch("src.span_research.splits", return_value=(frames, {})):
        result = run(tmp_path)
    frozen = json.loads((result / "frozen.json").read_text())
    assert len(frozen["outer"]) == 5
    for name in ("cv_results", "validation"):
        methods = read_csv(result / f"{name}.csv").method
        assert frozen["selected"] in set(methods)
        assert {
            "max_lr_gap",
            "lse_lr_calibrated",
            "lse2_small_limited",
            "lse_soft_qa_T2",
        } <= set(methods)
    assert read_csv(result / "holdout_predictions.csv").chat_id.equals(hold.chat_id)
    assert len(read_csv(result / "val_confidence.csv")) > 0
    split.loc[0, "fold"] = 8
    split.to_csv(path, index=False)
    with pytest.raises(ValueError, match="outer"):
        verify_folds(hold, path)
