import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import prepare_splits
from src.metrics import score
from src.qa import apply_threshold, cuts_number, decode, encode, marginal_loss, tune
from src.qa_training import check_reload, collate, load_model, loader, train_epoch


@pytest.mark.parametrize("supported", [True, False])
def test_reference_compile_is_config_only(supported):
    config = SimpleNamespace(reference_compile=True) if supported else SimpleNamespace()
    with (
        patch(
            "src.qa_training.AutoConfig.from_pretrained", return_value=config
        ) as read,
        patch("src.qa_training.AutoModelForQuestionAnswering.from_pretrained") as load,
    ):
        load_model("source", "sha", torch.device("cpu"), "sdpa")
    read.assert_called_once_with("source", revision="sha")
    load.assert_called_once_with(
        "source", revision="sha", config=config, attn_implementation="sdpa"
    )
    assert vars(config) == ({"reference_compile": False} if supported else {})


class Tokenizer:
    """Synthetic token offsets with a nonzero CLS and leading whitespace."""

    cls_token_id, sep_token_id = 1, 2
    padding_side = "right"
    all_special_ids = (0, 1, 2)

    def __call__(self, text, **kwargs):
        spans = [m.span() for m in re.finditer(r" ?\S+", text)]
        return SimpleNamespace(
            input_ids=[0, 1] + [3] * len(spans) + [2],
            special_tokens_mask=[1, 1] + [0] * len(spans) + [1],
            offset_mapping=[(0, 0)] * 2 + spans + [(0, 0)],
        )


def make(target, *texts, length=64):
    messages = [{"text": t, "side": i == 1} for i, t in enumerate(texts)]
    return encode("001", "Goods", messages, target, Tokenizer(), length)


def test_pairs_and_offsets():
    e = make("Пять  тысяч", "За Пять  тысяч", "Пять  тысяч", "Пять  тысяч")
    assert len(e.gold) == 2 and e.status == "ok" and e.coverage == "missing"
    (a, b), (c, d) = e.gold
    assert e.extract(a, b) == e.extract(c, d) == "Пять  тысяч"
    assert not e.extract(a, d) and not e.extract(0, b)
    start = np.zeros(len(e.ids) + 2)
    end = start.copy()
    start[a] = end[d] = 10
    end[b] = 2
    for i, k in enumerate(e.owner):
        if k in (-1, 1):
            start[i] = end[i] = 100
    start[-1] = end[-1] = 200
    result = decode(e, start, end, 5)
    assert result["free"]["best"] == "Пять  тысяч"
    assert result["free"]["best_score"] == 12
    assert result["constrained"]["best"] == ""
    assert (
        apply_threshold(
            pd.DataFrame([result["constrained"]]), -1000
        ).target_price.item()
        == "NONE"
    )


def test_status_and_padding():
    none = make("NONE", "Торг?")
    assert none.gold == [(1, 1)]
    assert make("12", "12000").status == "alignment"
    assert make("12", "Торг?", "12").status == "absent"
    lost = make("12", "отдам за 12", length=6)
    assert lost.status == lost.coverage == "truncated" and not lost.gold
    batch, _ = collate([none, make("12", "отдам за 12")], 0)
    assert batch["input_ids"].shape == (2, 8)
    assert batch["attention_mask"].sum(1).tolist() == [6, 8]


def test_candidate_boundaries():
    e = make("12К", "за 12К?", "15К")
    assert e.status == "alignment" and e.coverage == "ok"
    logits = np.zeros(len(e.ids))
    logits[e.options[0][0]] = 2
    result = decode(e, logits, logits, 3)
    assert result["free"]["best"] == "12К"
    assert result["constrained"]["best"] == "12К"
    p = pd.DataFrame([result["constrained"]])
    assert apply_threshold(p, 4).target_price.item() == "12К"
    assert apply_threshold(p, 4.1).target_price.item() == "NONE"


@pytest.mark.parametrize(
    "text, expected",
    [("12,5К  руб. ?", "12,5К  руб."), ("1  500 ₽?", "1  500 ₽"), ("12К!", "12К!")],
)
def test_free_answer_suffix(text, expected):
    e = make(expected, text)
    positions = [i for i, owner in enumerate(e.owner) if owner == 0]
    start, end = np.zeros((2, len(e.ids)))
    start[positions[0]] = end[positions[-1]] = 2
    assert decode(e, start, end, 10)["free"]["best"] == expected


def test_joint_likelihood():
    logits = torch.tensor([[0.0, 0.0, 0.0, 100.0]], requires_grad=True)
    loss = marginal_loss(
        logits, logits, torch.tensor([[1, 1, 1, 0]]), [[(0, 0), (2, 2)]]
    )
    assert loss.item() == pytest.approx(-np.log(2 / 9))
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0, -1] == 0


def test_threshold_sweep():
    gold = pd.DataFrame(
        {
            "chat_id": list("abcd"),
            "vertical": "Goods",
            "target": ["1", "NONE", "2", "NONE"],
        }
    )
    p = pd.DataFrame(
        {
            "chat_id": list("abcd"),
            "best": ["1", "3", "2", "4"],
            "margin": [1.0, -0.5, -0.5, -0.6],
        }
    )
    assert tune(gold, p) == -0.5
    assert score(gold, apply_threshold(p, -0.5))[0] == pytest.approx(0.2)


def test_overlap_after_split():
    train = pd.DataFrame(
        {
            "chat_id": list("abcdefghij"),
            "vertical": "Goods",
            "target": "NONE",
            "messages": [[{"side": False, "text": str(i)}] for i in range(10)],
        }
    )
    val = train.iloc[[0, 1]].assign(chat_id=["other", "different"])
    fit, hold, stats = prepare_splits(train, val)
    assert stats["fit_overlap"] + stats["hold_overlap"] == 2
    assert set(fit.chat_id) | set(hold.chat_id) == set("cdefghij")


@pytest.mark.parametrize(
    "text, target",
    [
        ("12000", "12"),
        ("12,5k", "12"),
        ("12 000", "12"),
        ("1 500", "500"),
        ("12.5", "12"),
        ("1\u202f500", "500"),
        ("1\u00a0500", "1"),
    ],
)
def test_numeric_fragment(text, target):
    a = text.index(target)
    assert cuts_number(text, a, a + len(target))
    e = make(target, text)
    assert e.status == "alignment" and not e.gold


def test_standalone_number():
    for text in ("12", "12 ₽", "12k", "12 тыс", "12-15"):
        assert not cuts_number(text, 0, 2)
    for text in ("12,5k / 12", "12 000 / 12", "12 рублей"):
        e = make("12", text)
        assert len(e.gold) == 1 and e.extract(*e.gold[0]) == "12"
    assert make("12 000", "12 000 ₽").status == "ok"


def test_nonfinite_logits_and_empty_sentinel():
    e = make("NONE", "Торг?")
    logits = np.zeros(len(e.ids) + 1)
    logits[-1] = np.nan
    assert decode(e, logits, logits, 10)["constrained"]["margin"] == -np.inf
    start = logits.copy()
    start[e.null] = np.nan
    with pytest.raises(FloatingPointError, match="start"):
        decode(e, start, logits, 10)
    logits[2] = np.inf
    with pytest.raises(FloatingPointError, match="end"):
        decode(e, np.zeros_like(logits), logits, 10)


def test_reload_checks_decisions_and_margins():
    gold = pd.DataFrame({"chat_id": ["1"], "vertical": ["Goods"], "target": ["12"]})
    p = pd.DataFrame({"chat_id": ["1"], "best": ["12"], "margin": [0.001]})
    for margin, valid in [(0.002, True), (-0.001, False), (1.0, False)]:
        actual = {"free": p.assign(margin=margin)}
        if valid:
            assert check_reload(gold, {"free": p}, actual, 0.25, True) == 0.25
        else:
            with pytest.raises(RuntimeError):
                check_reload(gold, {"free": p}, actual, 0.25, True)


def test_skip_retry_uses_full_accumulation_groups(capsys):
    class Tiny(torch.nn.Module):
        device = torch.device("cpu")
        calls = 0

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, input_ids, attention_mask):
            self.calls += 1
            x = self.weight * input_ids
            return SimpleNamespace(start_logits=x, end_logits=x)

    class FakeScaler:
        # Simulate an AMP skip without requiring CUDA.
        scale_value = 128
        attempts = 0

        def is_enabled(self):
            return False

        def get_scale(self):
            return self.scale_value

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            pass

        def step(self, optimizer):
            if self.attempts == 1 or self.attempts >= 3:
                optimizer.step()
            else:
                self.scale_value /= 2

        def update(self):
            self.attempts += 1

    model = Tiny()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1)
    batches = loader([make("NONE", "Торг?")] * 4, 1, 0)
    args = (model, batches, opt, schedule)
    stats = train_epoch(*args, FakeScaler(), 2, epoch=1, smoke_steps=2, max_skips=2)
    assert stats["updated"] == schedule.last_epoch == 2
    assert stats["skipped"] == 2 and stats["streak"] == 0 and model.calls == 8
    with pytest.raises(FloatingPointError, match="consecutive"):
        train_epoch(*args, FakeScaler(), 2, epoch=2, streak=1, max_skips=2)
    full = loader([make("NONE", "Торг?")] * 100, 1, 0)
    train_epoch(model, full, opt, schedule, FakeScaler(), 2, epoch=3)
    assert "attempt=50/50" in capsys.readouterr().out
