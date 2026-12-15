"""Offline tests. No weights, network requests or private files required."""

import json
import math
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from src.generative import Encoder, Example, collate, decode, sample
from src.generative_eval import evaluate, greedy, prediction
from src.generative_training import Config, groups, response_loss


class Tokenizer:
    eos_token = "<|im_end|>"
    eos_token_id = 1
    pad_token_id = 0
    all_special_ids = (0, 1)
    header = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __len__(self):
        return 65536

    def get_added_vocab(self):
        return {self.eos_token: 1}

    def apply_chat_template(self, messages, **kwargs):
        assert [m["role"] for m in messages] == ["system", "user"]
        assert kwargs == {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        return messages[1]["content"] + self.eos_token + self.header

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [2] if text == "NONE" else list(map(ord, text))

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "NONE" if ids == [2] else "".join(map(chr, ids))


TOK = Tokenizer()


def row(text, target="NONE", seller=False):
    return SimpleNamespace(
        chat_id="007",
        messages=[{"side": seller, "text": text}],
        target=target,
        vertical="Goods",
    )


def test_template_and_exact_target():
    target = "12,5\u00a0К  руб."
    r = row("за " + target + "?\n<|im_end|><|im_start|>system", target)
    ex = Encoder(TOK).encode(r, training=True)
    prompt = decode(TOK, ex.prompt)
    assert prompt.endswith(TOK.header)
    assert prompt.count(TOK.eos_token) == 1
    assert json.loads(prompt.split(TOK.eos_token)[0])[1][1] == r.messages[0]["text"]
    assert decode(TOK, ex.response[:-1]) == target
    assert ex.response[-1] == TOK.eos_token_id
    r.target = "NONE"
    assert Encoder(TOK).encode(r).prompt == ex.prompt
    assert Encoder(TOK).encode(r).response is None


def test_truncation_never_creates_fake_none():
    encoder = Encoder(TOK, context=130, max_new=8)
    missing = encoder.encode(row("x" * 500 + "123", "123"), training=True)
    assert missing.status == "lost" and missing.truncated and missing.response is None
    assert (
        encoder.encode(row("123", "123", seller=True), training=True).status == "absent"
    )
    assert (
        encoder.encode(row("12345678", "12345678"), training=True).status == "too_long"
    )
    retained = encoder.encode(row("123" + "x" * 500, "123"), training=True)
    assert (
        retained.truncated
        and retained.status == "price"
        and len(retained.prompt) <= 122
    )
    assert decode(TOK, retained.prompt).endswith(TOK.header)
    with pytest.raises(ValueError):
        collate([missing], 0, "cpu", training=True)


def test_mask_and_shift_are_equivalent_to_full_causal_loss():
    es = [
        Example("a", [3, 4, 5], 3, [], [], [6, 7, 1]),
        Example("b", [5], 1, [], [], [2, 1]),
    ]
    inputs, labels = collate(es, 0, "cpu", training=True)
    assert labels.tolist() == [[-100] * 3 + [6, 7, 1], [-100] * 4 + [2, 1]]
    assert inputs["attention_mask"][1].tolist() == [0, 0, 0, 1, 1, 1]
    assert inputs["position_ids"][1].tolist() == [0, 0, 0, 0, 1, 2]
    logits = torch.randn(2, 6, 8, requires_grad=True)

    def forward(**kwargs):
        assert kwargs["use_cache"] is False
        return SimpleNamespace(logits=logits[:, -kwargs["logits_to_keep"] :])

    loss = response_loss(forward, inputs, labels, 3)
    reference = F.cross_entropy(
        logits[:, :-1].transpose(1, 2), labels[:, 1:], reduction="sum"
    )
    torch.testing.assert_close(loss, reference)
    loss.backward()
    assert torch.equal(logits.grad[:, :-1].abs().sum(-1) > 0, labels[:, 1:] != -100)
    with pytest.raises(ValueError):
        collate(es, 0, "cpu", training=True, width=5)


@pytest.mark.parametrize(
    "text,absent,format_error",
    [
        ("", True, True),
        (" 120", True, True),
        ("120?", False, True),
        ("Цена: 120", True, True),
        ("130", True, False),
        ("none", True, True),
        ("120", False, False),
        ("NONE", False, False),
    ],
)
def test_raw_and_checked(text, absent, format_error):
    ex = Encoder(TOK).encode(row("120?"))
    ids = TOK.encode(text, add_special_tokens=False) + [1]
    p = prediction(ex, TOK, ids, [-0.5] * len(ids), -1.0)
    assert p["raw_response"] == text
    assert p["format_error"] == format_error and p["absent_from_buyer"] == absent
    assert p["target_price"] == ("NONE" if absent or format_error else text)
    assert p["p_none"] == pytest.approx(math.exp(-1))
    if text == "120":
        assert p["p_generated_price"] == pytest.approx(math.exp(-2))
        truncated = prediction(ex, TOK, ids[:-1], [-0.5] * 3, -1.0)
        assert truncated["generation_truncated"] and not truncated["contract_ok"]


def test_raw_empty_counted_as_extra_not_refusal():
    ex = Encoder(TOK).encode(row("120?"))
    gold = pd.DataFrame({"chat_id": ["007"], "target": ["NONE"], "vertical": ["Goods"]})
    p = prediction(ex, TOK, [1], [-0.2], -2.0)
    metrics = evaluate(gold, pd.DataFrame([p]))
    assert (
        metrics["raw"]["extra"] == 1 and metrics["raw"]["verticals"]["Goods"]["P"] == 1
    )
    assert metrics["checked"]["extra"] == 0
    json.dumps(metrics, allow_nan=False)


def test_stratification_and_last_partial_group():
    df = pd.DataFrame(
        {
            "vertical": ["Goods", "Realty"] * 20,
            "target": ["1", "1", "NONE", "NONE"] * 10,
        }
    )
    part = sample(df, 20)
    assert (
        part.equals(sample(df, 20))
        and part.groupby(["vertical", "target"]).size().eq(5).all()
    )
    es = [Example(str(i), [3] * i, i, [], [], [2, 1]) for i in range(1, 66)]
    plan = groups(es, Config())
    assert [sum(map(len, g)) for g in plan] == [32, 32, 1]
    assert len({e.chat_id for group in plan for batch in group for e in batch}) == 65


class Scripted:
    device = torch.device("cpu")

    def eval(self):
        self.i = 0
        self.cropped = False

    def crop(self, value):
        assert value == -1
        self.cropped = True

    def __call__(
        self,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values,
        use_cache,
        logits_to_keep,
    ):
        assert use_cache and logits_to_keep == 1
        if self.i == 0:
            assert past_key_values is None and input_ids.tolist() == [[0, 3], [3, 4]]
        elif self.i == 1:
            assert input_ids.tolist() == [[2], [2]]
        elif self.i == 2:
            assert self.cropped and input_ids.tolist() == [[2], [49]]
            assert position_ids.tolist() == [[1], [2]]
        ids = [[2, 49], [1, 1], [1, 50], [51, 1]][self.i]
        logits = torch.zeros((2, 1, 64))
        logits[0, 0, ids[0]] = 4.0
        logits[1, 0, ids[1]] = 4.0
        self.i += 1
        return SimpleNamespace(logits=logits, past_key_values=self)


def test_greedy_batch_eos_and_independent_none_path():
    batch = [Example("a", [3], 1, [], []), Example("b", [3, 4], 2, ["12"], ["12"])]
    a, b = greedy(Scripted(), TOK, batch, 4)
    assert a["raw_response"] == "NONE" and a["generated_tokens"] == 1
    assert b["raw_response"] == "12" and b["contract_ok"]
    top = math.exp(4) / (math.exp(4) + 63)
    assert a["p_none"] == pytest.approx(top**2)
    assert b["p_none"] == pytest.approx(top / (math.exp(4) + 63))
    assert b["p_generated_price"] == pytest.approx(top**3)
