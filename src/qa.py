"""Buyer-only extractive QA with a shared encoder and two decoding policies."""

import re
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from transformers import PreTrainedTokenizerBase

from .candidates import NUMBER, candidates
from .data import VERTICALS, occurrences, serialize, token_span
from .metrics import score

Pair = tuple[int, int]


def cuts_number(message: str, start: int, end: int) -> bool:
    """Reject a boundary inside a numeric core, independently of currency and scale."""
    return any(
        m.start() < start < m.end() or m.start() < end < m.end()
        for m in re.finditer(NUMBER, message)
    )


@dataclass
class Example:
    chat_id: str
    ids: list[int]
    text: str
    starts: list[int]
    seller: list[bool]
    offsets: list[Pair]
    owner: list[int]
    null: int
    gold: list[Pair]
    status: str
    options: list[tuple[int, int, str]]
    coverage: str
    unique: int

    def extract(self, i: int, j: int) -> str:
        """Recover a contiguous original slice. Owner -1 marks non-message tokens."""
        if not 0 <= i <= j < len(self.ids):
            return ""
        k = self.owner[i]
        if k < 0 or self.seller[k] or any(v != k for v in self.owner[i : j + 1]):
            return ""
        return self.text[self.offsets[i][0] : self.offsets[j][1]].strip()


def encode(
    chat_id: str,
    vertical: str,
    messages: list[dict],
    target: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> Example:
    """Map before truncating so alignment failures remain distinct from window loss."""
    text, starts = serialize(vertical, messages)
    enc = tokenizer(text, return_offsets_mapping=True, return_special_tokens_mask=True)
    ids, offsets = enc.input_ids, enc.offset_mapping
    special = set(tokenizer.all_special_ids)
    nulls = [
        i
        for i, v in enumerate(ids)
        if v == tokenizer.cls_token_id and enc.special_tokens_mask[i]
    ]
    if (
        len(nulls) != 1
        or ids[-1] != tokenizer.sep_token_id
        or tokenizer.padding_side != "right"
    ):
        raise ValueError("Expected one CLS, trailing SEP and right padding")
    owner = []
    for token, (a, b) in zip(ids, offsets):
        # Byte-level tokens may absorb the space after BUYER: or a trailing newline.
        piece = text[a:b]
        left = b - len(piece.lstrip()) if piece.strip() else a
        right = a + len(piece.rstrip()) if piece.strip() else b
        k = bisect_right(starts, left) - 1
        inside = k >= 0 and left < right <= starts[k] + len(messages[k]["text"])
        owner.append(k if inside and token not in special else -1)
    null = nulls[0]
    ex = Example(
        chat_id,
        ids,
        text,
        starts,
        [m["side"] for m in messages],
        offsets,
        owner,
        null,
        [],
        "none",
        [],
        "none",
        0,
    )
    limit = min(max_length, len(ids)) - 1
    if not null < limit:
        raise ValueError("No room for CLS and SEP")
    if target == "NONE":
        ex.gold = [(null, null)]
    else:
        pairs = set()
        matches = occurrences(messages, target, False)
        for k, a, b, _ in matches:
            if cuts_number(messages[k]["text"], a, b):
                continue
            pair = token_span(offsets, starts[k] + a, starts[k] + b)
            if pair and ex.extract(*pair[:2]) == target:
                pairs.add(pair[:2])
        ex.gold = sorted((i, j) for i, j in pairs if j < limit)
        if pairs:
            ex.status = "ok" if ex.gold else "truncated"
        else:
            ex.status = "alignment" if matches else "absent"

    spans = candidates(messages)
    ex.unique = len({s.text for s in spans})
    if target != "NONE":
        ex.coverage = "missing"
    for k, a, b, value in spans:
        left, right = starts[k] + a, starts[k] + b
        pair = token_span(offsets, left, right)
        if not pair or not ex.extract(*pair[:2]):
            if value == target and ex.coverage == "missing":
                ex.coverage = "alignment"
            continue
        if pair[1] < limit:
            ex.options.append((pair[0], pair[1], text[left:right]))
            if value == target:
                ex.coverage = "ok"
        elif value == target and ex.coverage != "ok":
            ex.coverage = "truncated"
    # Right truncation keeps the original suffix SEP at the final position.
    ex.ids = ids[:limit] + ids[-1:]
    ex.offsets = offsets[:limit] + offsets[-1:]
    ex.owner = owner[:limit] + [-1]
    return ex


def marginal_loss(
    start: torch.Tensor, end: torch.Tensor, mask: torch.Tensor, gold: list[list[Pair]]
) -> torch.Tensor:
    """Mean negative log mass of exact start/end pairs, excluding padded logits."""
    log_s, log_e = [
        x.float().masked_fill(~mask.bool(), -torch.inf).log_softmax(1)
        for x in (start, end)
    ]
    if not all(gold):
        raise ValueError("Unanswerable positive passed to training")
    width = max(map(len, gold))
    pairs = torch.tensor(
        [g + [(-1, -1)] * (width - len(g)) for g in gold], device=start.device
    )
    i, j = pairs.unbind(-1)
    joint = log_s.gather(1, i.clamp_min(0)) + log_e.gather(1, j.clamp_min(0))
    return -joint.masked_fill(i < 0, -torch.inf).logsumexp(1).mean()


def decode(ex: Example, start: np.ndarray, end: np.ndarray, max_span: int) -> dict:
    """Exact bounded search over buyer tokens. Padding never enters the search."""
    for name, logits in (("start", start), ("end", end)):
        if not np.isfinite(logits[: len(ex.ids)]).all():
            raise FloatingPointError(
                f"Non-finite {name} logits on unpadded tokens (including CLS)"
            )
    null = float(start[ex.null] + end[ex.null])
    free = (-np.inf, "")
    for i, k in enumerate(ex.owner):
        if k < 0 or ex.seller[k]:
            continue
        for j in range(i, min(i + max_span, len(ex.ids))):
            if ex.owner[j] != k:
                break
            value = float(start[i] + end[j])
            if value > free[0]:
                answer = ex.extract(i, j).removesuffix("?").rstrip()
                if answer and answer != "NONE":
                    free = value, answer
    constrained = max(
        ((float(start[i] + end[j]), s) for i, j, s in ex.options),
        key=lambda t: t[0],
        default=(-np.inf, ""),
    )
    return {
        mode: {
            "chat_id": ex.chat_id,
            "best": answer,
            "best_score": value,
            "null_score": null,
            "margin": value - null,
        }
        for mode, (value, answer) in [("free", free), ("constrained", constrained)]
    }


def apply_threshold(pred: pd.DataFrame, threshold: float) -> pd.DataFrame:
    return pred.assign(
        target_price=pred.best.where(
            pred.margin.ge(threshold) & pred.best.ne(""), "NONE"
        )
    )


def tune(gold: pd.DataFrame, pred: pd.DataFrame) -> float:
    """Sweep actual margins in descending tied groups. Prefer zero in a tie."""
    base = score(gold, apply_threshold(pred, 0))[0]
    rows = pred.set_index("chat_id").join(
        gold.set_index("chat_id")[["target", "vertical"]]
    )
    rows = rows[np.isfinite(rows.margin)].sort_values("margin", ascending=False)
    if rows.empty:
        return 0.0
    counts = pd.get_dummies(rows.vertical, dtype=int).reindex(
        columns=VERTICALS, fill_value=0
    )
    correct = counts.mul(
        rows.best.eq(rows.target) & rows.target.ne("NONE"), axis=0
    ).cumsum()
    totals = (
        gold.loc[gold.target != "NONE", "vertical"]
        .value_counts()
        .reindex(VERTICALS, fill_value=0)
    )
    macro = (2 * correct / (counts.cumsum() + totals).clip(lower=1)).mean(axis=1)
    scores = macro[~rows.margin.duplicated(keep="last")]
    return float(rows.loc[scores.idxmax(), "margin"]) if scores.max() > base else 0.0
