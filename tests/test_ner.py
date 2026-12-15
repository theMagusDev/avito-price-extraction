from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from src.ner import B, I, O, alternatives, bio_loss, buyer_mask, decode
from src.ner_eval import compare_saved, error_type, evaluate
from src.ner_training import availability, load_model, summary
from src.qa import apply_threshold, encode
from src.qa_training import collate, loader, train_epoch


@pytest.fixture
def make():
    backend = Tokenizer(
        models.WordLevel({"[CLS]": 0, "[SEP]": 1, "X": 2}, unk_token="X")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 0), ("[SEP]", 1)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, cls_token="[CLS]", sep_token="[SEP]"
    )

    def example(target, *texts, length=64):
        return encode(
            "007",
            "Goods",
            [{"side": i == 1, "text": t} for i, t in enumerate(texts)],
            target,
            tokenizer,
            length,
        )

    return example


def test_marginal_matches_explicit_paths_and_masks(make):
    a = make("Пять  тысяч", "За Пять  тысяч", "Пять  тысяч", "Пять  тысяч")
    b = make("NONE", "123")
    inputs, batch = collate([a, b], 0)
    mask = inputs["attention_mask"]
    logits = torch.randn(*mask.shape, 3)
    logits[~mask.bool()] = float("nan")
    logits.requires_grad_()
    loss = bio_loss(SimpleNamespace(logits=logits), mask, batch, max_span=10)
    lp = logits[0, buyer_mask(a)].log_softmax(-1)
    assert len(lp) == 5 and len(alternatives(a, 10)) == 2
    paths = torch.stack(
        [lp[range(5), labels].sum() for labels in ([O, B, I, O, O], [O, O, O, B, I])]
    )
    neg = logits[1, : len(b.ids)][buyer_mask(b)].log_softmax(-1)[0, O]
    torch.testing.assert_close(loss, -(paths.logsumexp(0) / 5 + neg) / 2)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    for grad, ex in zip(logits.grad, batch, strict=True):
        assert grad.abs().sum(-1).ne(0).tolist() == buyer_mask(ex) + [False] * (
            len(grad) - len(ex.ids)
        )


@pytest.mark.parametrize(
    "target,texts,length,status",
    [
        ("12", ("нет", "12"), 64, "absent"),
        ("12", ("12 000",), 64, "alignment"),
        ("12", ("12к",), 64, "alignment"),
        ("12", ("за 12",), 5, "truncated"),
        ("12 к", ("12 к",), 64, "too_long"),
        ("NONE", ("нет",), 3, "empty_none"),
    ],
)
def test_unavailable(make, target, texts, length, status):
    e = make(target, *texts, length=length)
    assert not alternatives(e, 1)
    assert summary(availability([e], 1))["counts"] == {status: 1}
    inputs, batch = collate([e], 0)
    with pytest.raises(ValueError, match="supervised"):
        bio_loss(
            SimpleNamespace(logits=torch.zeros(1, len(e.ids), 3)),
            inputs["attention_mask"],
            batch,
            max_span=1,
        )


def test_decode_free_bio(make):
    e = make("NONE", "Пять  ТЫС?", "100", "два")
    a, b, c = np.flatnonzero(buyer_mask(e))
    logits = np.full((len(e.ids) + 1, 3), 100.0)
    logits[:, O] = 0
    logits[[a, b, c]] = [[-3, 2, 500], [0, -1, 2], [0, 6, 900]]
    logits[-1] = np.nan
    row = decode(e, logits, 10)
    assert row["best"] == "Пять  ТЫС" and row["margin"] == 7
    assert decode(e, logits, 1)["best"] == "два"
    decision = apply_threshold(pd.DataFrame([row]), 8)
    assert (
        decision.target_price.item() == "NONE" and decision.best.item() == row["best"]
    )
    logits[a, I] = np.inf
    with pytest.raises(FloatingPointError):
        decode(e, logits, 10)
    with pytest.raises(FloatingPointError):
        bio_loss(
            SimpleNamespace(logits=torch.tensor(logits[:-1])[None]),
            torch.ones(1, len(e.ids)),
            [e],
            max_span=10,
        )


def test_number_guard_and_no_span(make):
    e = make("NONE", "12 000 / 12")
    x = np.zeros((len(e.ids), 3))
    a, b, _, d = np.flatnonzero(buyer_mask(e))
    x[a, B] = 20
    x[b, I] = -30
    x[b, B] = 40
    x[d, B] = 1
    assert decode(e, x, 10)["margin"] == 1
    e = make("NONE", "12 000", length=5)
    assert any(buyer_mask(e))
    assert decode(e, np.zeros((5, 3)), 10)["margin"] == -np.inf


def test_train_callback_partial_group(make):
    class Tiny(torch.nn.Module):
        device = torch.device("cpu")

        def __init__(self):
            super().__init__()
            self.head = torch.nn.Embedding(3, 3)

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(logits=self.head(input_ids))

    model = Tiny()
    opt = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    examples = [make("NONE", "торг"), make("12", "за 12"), make("12", "12 12")]
    stats = train_epoch(
        model,
        loader(examples, 2, 0),
        opt,
        scheduler,
        torch.amp.GradScaler("cuda", enabled=False),
        2,
        epoch=1,
        loss_fn=partial(bio_loss, max_span=10),
    )
    assert stats["updated"] == scheduler.last_epoch == 1
    assert np.isfinite(stats["loss"])


@pytest.mark.parametrize("supported", [True, False])
def test_ner_config(supported):
    cfg = SimpleNamespace(_attn_implementation="sdpa")
    if supported:
        cfg.reference_compile = True
    with (
        patch("src.ner_training.AutoConfig.from_pretrained", return_value=cfg),
        patch(
            "src.ner_training.AutoModelForTokenClassification.from_pretrained"
        ) as load,
    ):
        load.return_value.config = cfg
        load_model("a", "sha", torch.device("cpu"), "sdpa")
        load.assert_called_once_with(
            "a", revision="sha", config=cfg, attn_implementation="sdpa"
        )
    assert getattr(cfg, "reference_compile", None) is (False if supported else None)
    assert cfg.id2label == {0: "O", 1: "B-PRICE", 2: "I-PRICE"}


@pytest.fixture
def report_dir():
    # Keep transient reports in the writable checkout on sandboxed Windows.
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        yield Path(directory)


def test_comparison_by_id(report_dir):
    tmp_path = report_dir
    gold = pd.DataFrame(
        {
            "chat_id": ["007", "01", "8"],
            "vertical": ["Goods"] * 3,
            "target": ["12", "NONE", "30"],
        }
    )
    info = gold[["chat_id"]].assign(
        status=["ok", "none", "absent"], multi=True, v2_miss=False
    )
    raw = gold[["chat_id"]].assign(
        best=["12", "1", "5"], margin=[1, 2, -1], best_tokens=1
    )
    directory = tmp_path / "vk-base"
    directory.mkdir()
    path = directory / "val_predictions_free.csv"
    gold.assign(target_price=["12 к", "NONE", "NONE"]).iloc[::-1].to_csv(
        path, index=False
    )
    result = evaluate(tmp_path, "val", gold, info, raw, 0, tmp_path)
    assert (
        compare_saved(gold, "val", tmp_path, tmp_path, tmp_path / "paired")["qa"]
        == result["qa"]
    )
    assert result["qa"]["vk-base"]["all"] == {
        "ner_only": 1,
        "qa_only": 1,
        "both": 0,
        "neither": 1,
    }
    assert result["multiple_v2"]["verticals"]["Goods"]["T"] == 2
    assert error_type("12", "12 к") == "possible_boundary"
    assert error_type("12", "30") == "other_price"
    gold.iloc[:1].assign(target_price="NONE").to_csv(path, index=False)
    with pytest.raises(ValueError, match="ID mismatch"):
        evaluate(tmp_path, "val", gold, info, raw, 0, tmp_path)
