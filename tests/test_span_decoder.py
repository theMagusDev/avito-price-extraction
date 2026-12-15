import math
import re
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp, softmax

from src import ner, qa
from src.span_artifacts import read_stream, write_stream
from src.span_decoder import Span, aggregate, compatible, decode


class Tokenizer:
    cls_token_id, sep_token_id = 1, 2
    padding_side = "right"
    all_special_ids = (1, 2)

    def __call__(self, text, **kwargs):
        pieces = [m.span() for m in re.finditer(r" ?\S+", text)]
        return SimpleNamespace(
            input_ids=[1] + [3] * len(pieces) + [2],
            special_tokens_mask=[1] + [0] * len(pieces) + [1],
            offset_mapping=[(0, 0)] + pieces + [(0, 0)],
        )


def example(*texts, limit=64):
    messages = [{"text": t, "side": i == 1} for i, t in enumerate(texts)]
    return qa.encode("001", "Goods", messages, "NONE", Tokenizer(), limit)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("is_ner", [True, False])
def test_against_paths_and_legacy(seed, is_ner):
    ex = example("50 ? 50 000", "seller 5", "50? 60 50")
    n = len(ex.ids)
    a = np.random.default_rng(seed).integers(-2, 3, (n + 2, 3)).astype(float)
    if seed == 0:
        a[:] = 0
    a[n:] = np.nan
    if is_ner:
        result = decode(ex, 3, bio=a)
        old = ner.decode(ex, a, 3)
        assert old.pop("best_tokens") == result["variants"]["max"]["best_tokens"]
        p = softmax(a[:n], axis=1)
        base = p[:, 0].prod()
    else:
        result = decode(ex, 3, start=a[:, 0], end=a[:, 1])
        old = qa.decode(ex, a[:, 0], a[:, 1], 3)["free"]
        ps, pe = softmax(a[:n, :2], axis=0).T
        base = ps[ex.null] * pe[ex.null]
    assert compatible(result) == old

    # Independent brute force: multiply categorical probabilities for entire
    # sequences (or start/end draws) before conditioning on admissibility.
    masses = defaultdict(list)
    for i in range(n):
        for j in range(i, min(n, i + 3)):
            text = ex.extract(i, j).removesuffix("?").rstrip()
            if not text or text == "NONE":
                continue
            if is_ner:
                left = ex.text.index(text, ex.offsets[i][0])
                if qa.cuts_number(ex.text, left, left + len(text)):
                    continue
                labels = [0] * i + [1] + [2] * (j - i) + [0] * (n - j - 1)
                mass = p[np.arange(n), labels].prod()
            else:
                mass = ps[i] * pe[j]
            masses[text].append(mass)
    assert result["n_spans"] == sum(map(len, masses.values()))
    assert result["n_unique"] == len(masses)
    for key, variant in result["variants"].items():
        count = {"max": 1, "lse2": 2, "lse": n * n}[key]
        weights = {
            t: sum(sorted(values, reverse=True)[:count]) for t, values in masses.items()
        }
        z = base + sum(weights.values())
        assert variant["p_none"] == pytest.approx(base / z)
        assert variant["p_nonnull"] + variant["p_none"] == pytest.approx(1)
        for row in variant["top"]:
            assert row["probability"] == pytest.approx(weights[row["text"]] / z)
            assert row["margin"] == pytest.approx(math.log(weights[row["text"]] / base))
            assert ex.text[row["start"] : row["end"]] == row["text"]
            assert row["message"] in (0, 2)


def span(i, text, value):
    return Span(i, i, text, value, 0, i, i + len(text))


def test_distinct_exact_strings_and_pairs():
    a = span(3, "01", 1000)
    rows = [a, a, span(1, "1", 1000.5), span(2, "01", 1000), span(7, "01", 999)]
    r = aggregate(rows, 998)
    assert r["n_spans"] == 4 and r["n_unique"] == 2
    assert r["variants"]["max"]["top"][0]["text"] == "1"
    v = r["variants"]["lse"]
    expected = logsumexp([1000, 1000, 999])
    assert v["top1"] == pytest.approx(expected)
    assert v["gap"] == pytest.approx(expected - 1000.5)
    assert v["top"][0]["i"] == 2 and v["best_count"] == 3
    assert v["top"][0]["rank"] == 1 and v["top"][0]["max_score"] == 1000
    assert r["variants"]["lse2"]["top1"] == pytest.approx(1000 + math.log(2))
    with pytest.raises(ValueError, match="duplicate"):
        aggregate([a, a._replace(score=1)], 0)


def test_entropy_and_mass_before_truncation():
    v = aggregate([span(i, str(i), 0) for i in reversed(range(15))], 0, top_k=1)[
        "variants"
    ]["lse"]
    assert v["gap"] == 0 and v["top"][0]["text"] == "0"
    assert v["entropy"] == pytest.approx(math.log(16))
    assert v["top_mass"] == {"1": 1 / 16, "3": 3 / 16, "5": 5 / 16, "10": 10 / 16}
    assert v["best_share"] == pytest.approx(1 / 15)
    assert v["p_best"] == 1 / 16 and v["p_nonnull"] == 15 / 16
    v = aggregate([span(1, "A", 0), span(2, "A", 0)], 0)["variants"]["lse"]
    assert v["entropy"] == pytest.approx(math.log(3) - 2 / 3 * math.log(2))
    assert v["top2"] is None and v["gap"] is None
    assert aggregate([span(1, "A", -9999)], 0)["variants"]["max"]["best_share"] == 1


def test_numeric_boundaries_past_truncation_and_empty():
    ex = example("12 000", "seller", "14", limit=5)
    n = len(ex.ids)
    assert decode(ex, start=np.zeros(n), end=np.zeros(n))["full"] == [["12", 0, 0, 0]]
    r = decode(ex, bio=np.zeros((n, 3)))
    assert compatible(r) == {
        "chat_id": "001",
        "best": "",
        "best_score": -math.inf,
        "margin": -math.inf,
        "null_score": 0,
    }
    for v in r["variants"].values():
        assert v["top"] == [] and v["p_none"] == 1 and v["entropy"] == 0
        assert v["top1"] is v["top2"] is v["gap"] is v["margin"] is None
    with pytest.raises(FloatingPointError):
        decode(ex, bio=np.full((n, 3), np.inf))
    with pytest.raises(FloatingPointError):
        decode(ex, start=np.full(n, np.nan), end=np.zeros(n))


def test_order_and_limits():
    ex = example("1 2", "500", "3 4", "5")
    a = np.zeros(len(ex.ids))
    r = decode(ex, 2, start=a, end=a)
    assert [t["text"] for t in r["variants"]["max"]["top"]] == [
        "1",
        "1 2",
        "2",
        "3",
        "3 4",
        "4",
        "5",
    ]
    assert r["n_spans"] == 7
    assert decode(ex, 1, start=a, end=a)["n_spans"] == 5


def test_artifact_roundtrip(tmp_path):
    chats = pd.DataFrame(
        [
            {
                "chat_id": "001",
                "messages": [{"text": "1", "side": False}],
                "vertical": "Goods",
            }
        ]
    )
    row = {"chat_id": "001", **aggregate([span(1, "1", 0)], 0)}
    meta = write_stream(tmp_path, chats, [row], "small", "val", "smoke", {})
    restored, rows = read_stream(tmp_path, chats, "small", "val", "smoke")
    assert meta == restored and list(rows) == [row]
    with pytest.raises(ValueError):
        read_stream(tmp_path, chats, "small", "val")
    with pytest.raises(ValueError):
        read_stream(tmp_path, chats.assign(vertical="Realty"), "small", "val", "smoke")
    with (tmp_path / "val.jsonl.gz").open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError):
        read_stream(tmp_path, chats, "small", "val", "smoke")
