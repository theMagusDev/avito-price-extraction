import re
from collections import Counter

import numpy as np
import pandas as pd

from .candidates import EXTENDED, Span, comparable_values, normalize

NUMERIC = ["literal", "value", "status", "rank", "maximum"]
LEXICAL = {
    "offer": r"заб[еи]р|возьм|купл|готов|отдад|отдашь|предлаг|беру|соглас",
    "budget": r"бюджет|максим|предел|располага|на руках|есть только",
    "extra": r"достав|пересыл|скид|скин|доплат|обмен|торг",
    "quantity": r"штук|шт\b|метр|см\b|км\b|год|размер|час|дн[ея]|месяц",
}


def marked_context(vertical: str, messages: list[dict], span: Span) -> str:
    """Mark only this occurrence. Limit neighbouring turns to the nearest 60 characters."""
    i, a, b, text = span
    msg = messages[i]["text"]
    parts = [vertical, f"amount {text}"]
    for j in range(max(0, i - 1), min(len(messages), i + 2)):
        other = messages[j]["text"]
        if j == i:
            other = f"{msg[max(0, a - 90) : a]} PRICE {msg[b : b + 90]}"
        else:
            other = other[-60:] if j < i else other[:60]
        parts.extend(["SELLER" if messages[j]["side"] else "BUYER", other])
    return " | ".join(parts)


def tabular(vertical: str, messages: list[dict], spans: list[Span]) -> list[dict]:
    """One row per occurrence. Rank requires a comparable set under EDA's literal policy."""
    counts = Counter(s.text for s in spans)
    amounts = [normalize(s.text) for s in spans]
    values = comparable_values(messages, spans, amounts, literal=True)
    ranks = {v: i for i, v in enumerate(sorted(set(values.values()), reverse=True), 1)}
    rows = []
    for order, (span, amount) in enumerate(zip(spans, amounts, strict=True)):
        i, a, b, text = span
        msg = messages[i]["text"]
        left, right = msg[max(0, a - 36) : a].lower(), msg[b : b + 36].lower()
        match = EXTENDED.fullmatch(text.removesuffix("."))
        raw = match["number"] if match else ""
        literal = (
            float(raw.replace(",", "."))
            if re.fullmatch(r"\d+(?:[.,]\d{1,2})?", raw)
            else np.nan
        )
        rank = ranks.get(values.get(text), np.nan)
        rows.append(
            dict(
                vertical=vertical,
                turns=len(messages),
                turn=i,
                relative=i / len(messages),
                length=len(text),
                digits=sum(c.isdigit() for c in text),
                currency=amount.currency or "unknown",
                scale=bool(match and (match["scale"] or match["tr"])),
                decimal=bool(re.search(r"[.,]\d{1,2}$", raw)),
                grouped=bool(re.search(r"\D\d{3}", raw)),
                literal=literal,
                value=float(amount.value) if amount.value is not None else np.nan,
                status=amount.status,
                rank=rank,
                maximum=float(rank == 1) if values else np.nan,
                candidates=len(spans),
                unique=len(counts),
                repeats=counts[text],
                first=order == 0,
                last=order == len(spans) - 1,
                before=a,
                after=len(msg) - b,
                question="?" in msg,
                price_prep=bool(re.search(r"\b(за|до|по|на)\s*$", left)),
                adjacent_letter=msg[b : b + 1].isalpha()
                or msg[max(0, a - 1) : a].isalpha(),
                **{
                    k: bool(re.search(pattern, left + " " + right))
                    for k, pattern in LEXICAL.items()
                },
            )
        )
    return rows


def features(chats: pd.DataFrame, text: bool) -> pd.Series | pd.DataFrame:
    """Preserve dialogue and span order for both feature sets and labels."""
    if text:
        return pd.Series(
            [
                marked_context(r.vertical, r.messages, s)
                for r in chats.itertuples()
                for s in r.spans
            ],
            dtype=str,
        )
    return pd.DataFrame(
        [
            row
            for r in chats.itertuples()
            for row in tabular(r.vertical, r.messages, r.spans)
        ]
    )
