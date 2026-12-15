"""Single target BIO tagging over the same input and alignment as free QA."""

import re

import numpy as np
import torch

from .candidates import NUMBER
from .qa import Example, Pair

O, B, I = range(3)
LABELS = {O: "O", B: "B-PRICE", I: "I-PRICE"}


def buyer_mask(ex: Example) -> list[bool]:
    return [k >= 0 and not ex.seller[k] for k in ex.owner]


def alternatives(ex: Example, max_span: int) -> list[Pair | None]:
    """Inclusive pairs. None represents the single all-O path, [] no supervision."""
    if ex.status == "none":
        return [None] if any(buyer_mask(ex)) else []
    return [(i, j) for i, j in ex.gold if j - i + 1 <= max_span]


def bio_loss(out, attention_mask, examples, *, max_span: int) -> torch.Tensor:
    """Marginal token CE per buyer token, averaged over chats in FP32."""
    mask = attention_mask.bool()
    if not torch.isfinite(out.logits[mask]).all():
        raise FloatingPointError("Non-finite training logits")
    paths = [alternatives(e, max_span) for e in examples]
    if not all(paths):
        raise ValueError("No supervised BIO path")
    width = max(map(len, paths))
    # Materialize only alternative labels, with -100 for context and padding.
    labels = []
    for ex, options in zip(examples, paths, strict=True):
        base = [O if valid else -100 for valid in buyer_mask(ex)]
        base.extend([-100] * (mask.size(1) - len(base)))
        rows = []
        for pair in options:
            row = base.copy()
            if pair is not None:
                i, j = pair
                row[i : j + 1] = [B] + [I] * (j - i)
            rows.append(row)
        labels.append(rows + [[-100] * len(base)] * (width - len(rows)))
    y = torch.tensor(labels, device=mask.device)
    valid = y.ne(-100)
    logits = out.logits.float().masked_fill(~mask.unsqueeze(-1), 0)
    logp = logits.log_softmax(-1).transpose(1, 2)
    joint = logp.gather(1, y.clamp_min(0)).masked_fill(~valid, 0).sum(-1)
    mass = joint.masked_fill(~valid.any(-1), -torch.inf).logsumexp(1)
    return -(mass / valid[:, 0].sum(1)).mean()


def decode(ex: Example, logits: np.ndarray, max_span: int) -> dict:
    """One B I* in one buyer turn vs all O. First pair wins ties."""
    scores = logits[: len(ex.ids)].astype(np.float64)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite inference logits")
    # Apply the QA NUMBER rule to full original text, even beyond truncation.
    inside = {
        pos
        for m in re.finditer(NUMBER, ex.text)
        for pos in range(m.start() + 1, m.end())
    }
    delta = scores - scores[:, :1]
    margin, best, length = -np.inf, "", 0
    for i, valid in enumerate(buyer_mask(ex)):
        if not valid:
            continue
        left = ex.offsets[i][0]
        value = 0.0
        for j in range(i, min(i + max_span, len(ex.ids))):
            if ex.owner[j] != ex.owner[i]:
                break
            value += delta[j, B if j == i else I]
            if value <= margin:
                continue
            raw = ex.text[left : ex.offsets[j][1]]
            answer = raw.strip().removesuffix("?").rstrip()
            start = left + len(raw) - len(raw.lstrip())
            if (
                answer
                and answer != "NONE"
                and start not in inside
                and start + len(answer) not in inside
            ):
                margin, best, length = float(value), answer, j - i + 1
    return {
        "chat_id": ex.chat_id,
        "best": best,
        "best_score": margin,
        "null_score": 0.0,
        "margin": margin,
        "best_tokens": length,
    }
