"""Exact single-window inference. No gold labels or candidate generator required."""

import math
import re
from collections import defaultdict
from typing import NamedTuple

import numpy as np

from .candidates import NUMBER
from .ner import B, I, O
from .qa import Example

KS = (1, 3, 5, 10)
MODES = ("max", "lse", "lse2")


class Span(NamedTuple):
    i: int
    j: int
    text: str
    score: float
    message: int
    start: int  # absolute in serialized text, after historical cleanup
    end: int


def enumerate_spans(ex: Example, max_span, *, start=None, end=None, bio=None):
    """Return the null score and a stream in legacy (i, j) order."""
    n = len(ex.ids)
    if max_span < 1:
        raise ValueError("Expected a positive span limit")
    if bio is None:
        start, end = [np.asarray(a)[:n] for a in (start, end)]
        if start.shape != (n,) or end.shape != (n,):
            raise ValueError("Expected two unpadded QA vectors or longer")
        start, end = [
            a.astype(np.result_type(a, np.float32), copy=False) for a in (start, end)
        ]
        if not (np.isfinite(start).all() and np.isfinite(end).all()):
            raise FloatingPointError("Nonfinite QA logits")
        null = float(start[ex.null] + end[ex.null])
        inside = set()
    else:
        logits = np.asarray(bio[:n], dtype=np.float64)
        if start is not None or end is not None or logits.shape != (n, 3):
            raise ValueError("Expected only BIO logits")
        if not np.isfinite(logits).all():
            raise FloatingPointError("Nonfinite BIO logits")
        delta = logits - logits[:, O, None]
        null = 0.0
        # Only BIO enforces NUMBER at inference, including past the window.
        inside = {
            p
            for m in re.finditer(NUMBER, ex.text)
            for p in range(m.start() + 1, m.end())
        }

    def pairs():
        for i, k in enumerate(ex.owner):
            if k < 0 or ex.seller[k]:
                continue
            left = ex.offsets[i][0]
            value = 0.0
            for j in range(i, min(n, i + max_span)):
                if ex.owner[j] != k:
                    break
                if bio is None:
                    value = float(start[i] + end[j])
                else:
                    value += float(delta[j, B if i == j else I])
                raw = ex.text[left : ex.offsets[j][1]]
                text = raw.strip().removesuffix("?").rstrip()
                a = left + len(raw) - len(raw.lstrip())
                b = a + len(text)
                if text and text != "NONE" and a not in inside and b not in inside:
                    yield Span(i, j, text, value, k, a, b)

    return null, pairs()


def _summarize(answers, scores, null, spans, top_k):
    # Normalize over ALL distinct answers plus one null. Center non-null scores
    # separately so that share is defined even when non-null mass underflows.
    ranking = sorted(
        range(len(scores)), key=lambda i: (-scores[i], answers[i].i, answers[i].j)
    )
    peak = max(scores, default=-math.inf)
    weights = np.exp(np.asarray(scores, dtype=np.float64) - peak)
    total = weights.sum()
    shift = max(null, peak)
    z_none = math.exp(null - shift)
    z_prices = math.exp(peak - shift) * total
    z = z_none + z_prices
    p_none, p_prices = z_none / z, float(z_prices / z)
    p = weights / total * p_prices if ranking else weights
    positive = p[p > 0]
    entropy = -float(positive @ np.log(positive))
    if p_none:
        entropy -= p_none * math.log(p_none)
    top = []
    for rank, idx in enumerate(ranking[:top_k], 1):
        s = answers[idx]
        top.append(
            {
                "text": s.text,
                "rank": rank,
                "max_score": s.score,
                "score": scores[idx],
                "margin": scores[idx] - null,
                "count": spans[idx],
                "probability": float(p[idx]),
                "i": s.i,
                "j": s.j,
                "tokens": s.j - s.i + 1,
                "message": s.message,
                "start": s.start,
                "end": s.end,
            }
        )
    second = scores[ranking[1]] if len(ranking) > 1 else None
    return {
        "top": top,
        "top1": peak if top else None,
        "top2": second,
        "gap": peak - second if second is not None else None,
        "margin": peak - null if top else None,
        "entropy": entropy,
        "p_none": float(p_none),
        "p_nonnull": p_prices,
        "p_best": float(p[ranking[0]]) if top else 0.0,
        "best_share": float(1 / total) if top else None,
        "top_mass": {str(k): float(p[ranking[:k]].sum()) for k in KS},
        "best_count": top[0]["count"] if top else 0,
        "best_tokens": top[0]["tokens"] if top else 0,
        "best_chars": len(top[0]["text"]) if top else 0,
    }


def aggregate(spans, null, top_k=10):
    """Distinct token pairs are outcomes. Equal text at different pairs adds mass."""
    if not math.isfinite(null) or top_k < 1:
        raise ValueError("Invalid null or top_k")
    pairs = {}
    groups = defaultdict(list)
    for s in spans:
        if not math.isfinite(s.score):
            raise FloatingPointError("Nonfinite span score")
        key = s.i, s.j
        if key in pairs:
            if pairs[key] != s:
                raise ValueError("Inconsistent duplicate token pair")
            continue
        pairs[key] = s
        groups[s.text].append(s)

    answers, counts, full = [], [], []
    for text, group in groups.items():
        group.sort(key=lambda s: (-s.score, s.i, s.j))
        best = group[0]
        peak = best.score
        lse = restricted = peak
        if len(group) > 1:
            restricted += math.log1p(math.exp(group[1].score - peak))
            lse += math.log1p(math.fsum(math.exp(s.score - peak) for s in group[1:]))
        full.append([text, peak, lse, restricted])
        answers.append(best)
        counts.append(len(group))
    return {
        "null_score": null,
        "n_spans": len(pairs),
        "n_unique": len(groups),
        "full": full,
        "variants": {
            name: _summarize(answers, [r[col] for r in full], null, counts, top_k)
            for col, name in enumerate(MODES, 1)
        },
    }


def decode(ex, max_span=10, *, start=None, end=None, bio=None, top_k=10):
    null, spans = enumerate_spans(ex, max_span, start=start, end=end, bio=bio)
    return dict(chat_id=ex.chat_id, **aggregate(spans, null, top_k))


def compatible(row):
    """Project the max variant to the historical free decoder schema."""
    result = row["variants"]["max"]
    return {
        "chat_id": row["chat_id"],
        "best": result["top"][0]["text"] if result["top"] else "",
        "best_score": result["top1"] if result["top"] else -math.inf,
        "null_score": row["null_score"],
        "margin": result["margin"] if result["top"] else -math.inf,
    }
