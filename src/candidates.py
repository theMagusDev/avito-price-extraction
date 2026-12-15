import re
from decimal import Decimal
from typing import NamedTuple


class Span(NamedTuple):
    message_idx: int
    char_start: int
    char_end: int
    text: str


NUMBER = r"(?:\d{1,3}(?:[ .,\u00a0\u202f]\d{3}(?!\d))+|\d+)(?:[.,]\d{1,2}(?!\d))?"
THOUSAND = r"тыс(?:яч(?:и|у|а)?)?|[кkтt]"
MILLION = r"млн|миллион(?:а|ов)?|лям(?:а|ов)?|[кk]{2}"
CURRENCY = r"₽|руб(?:ль|ля|лей)?|р|\$|usd|€|eur"
PRICE = re.compile(
    rf"(?P<number>{NUMBER})(?:\s*(?P<scale>{MILLION}|{THOUSAND})(?![а-яёa-z]))?"
    rf"(?:\s*(?P<currency>{CURRENCY})(?![а-яёa-z]))?",
    re.IGNORECASE,
)


EXTENDED = re.compile(
    rf"(?P<number>{NUMBER})(?:\s*(?P<scale>{MILLION}|{THOUSAND}|тыщ|мл|лимон(?:а|ов)?)"
    rf"(?![а-яёa-z])|(?P<tr>\s*т)(?=р\b))?"
    rf"(?:\.?\s*(?P<currency>{CURRENCY})(?![а-яёa-z]))?",
    re.IGNORECASE,
)


def candidates(messages: list[dict], *, extended: bool = True) -> list[Span]:
    """Buyer spans in message-local Unicode coordinates [start, end)."""
    result = []
    pattern = EXTENDED if extended else PRICE
    for i, m in enumerate(messages):
        if m["side"]:
            continue
        text = m["text"]
        for match in pattern.finditer(text):
            start, end = match.span()
            ends = {end}
            if extended and end > match.end("number"):
                if text[end : end + 1] == ".":
                    ends.add(end + 1)
                if (
                    match["currency"]
                    and match["scale"]
                    and match["currency"].lower() not in {"usd", "eur", "$", "€"}
                ):
                    ends.add(match.end("scale"))
            for stop in sorted(ends, reverse=True):
                result.append(Span(i, start, stop, text[start:stop]))
    return result


class Amount(NamedTuple):
    value: Decimal | None
    currency: str | None
    status: str


def normalize(text: str) -> Amount:
    """Conservative lexical value. Unmarked currency is a separate comparison group."""
    m = EXTENDED.fullmatch(text.removesuffix("."))
    if not m:
        return Amount(None, None, "unsupported")
    scale = (m["scale"] or m["tr"] or "").strip().lower()
    unit = (m["currency"] or "").lower()
    currency = {"$": "USD", "usd": "USD", "€": "EUR", "eur": "EUR"}.get(
        unit, "RUB" if unit else None
    )
    raw = re.sub(r"\s", "", m["number"])
    if re.search(r"[.,]\d{3}$", raw) and len(re.findall(r"[.,]", raw)) == 1:
        return Amount(None, currency, "separator")
    number = Decimal(re.sub(r"[.,](?=\d{3}(?:\D|$))", "", raw).replace(",", "."))
    if scale == "мл" or (not unit and not scale and number < 1000):
        return Amount(None, currency, "scale")
    if scale:
        number *= (
            1_000_000 if re.fullmatch(MILLION + "|лимон(?:а|ов)?", scale) else 1000
        )
    return Amount(number, currency, "ok")


def comparable_values(
    messages: list[dict],
    spans: list[Span],
    amounts: list[Amount],
    literal: bool = False,
) -> dict[str, Decimal]:
    """EDA comparison policy. Abstain for mixed units or any unresolved value."""
    if (
        any(
            re.search(r"[$€]|usd|eur|доллар|евро", m["text"], re.IGNORECASE)
            for m in messages
            if not m["side"]
        )
        or len({a.currency for a in amounts}) > 1
    ):
        return {}
    values = {}
    for span, amount in zip(spans, amounts, strict=True):
        if (
            literal
            and amount.status == "scale"
            and re.fullmatch(r"\d+(?:[.,]\d+)?", span.text)
        ):
            values[span.text] = Decimal(span.text.replace(",", "."))
        elif amount.value is not None:
            values[span.text] = amount.value
        else:
            return {}
    return values
