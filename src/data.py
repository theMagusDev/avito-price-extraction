import json
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .candidates import Span

VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def dialogue_key(messages: list[dict]) -> tuple:
    return tuple((m["side"], m["text"]) for m in messages)


def prepare_splits(
    train: pd.DataFrame, val: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Replay stage 2 first. Removing overlaps before splitting would reshuffle other chats."""
    keys = train.messages.map(dialogue_key)
    conflict = train.groupby(keys, sort=False).target.transform("nunique") > 1
    duplicate = keys.duplicated() & ~conflict
    clean = train[~(conflict | duplicate)]
    fit, hold = train_test_split(
        clean,
        test_size=0.2,
        random_state=42,
        stratify=clean.vertical + (clean.target != "NONE").astype(str),
    )
    blocked = set(val.messages.map(dialogue_key))
    stats = {
        "conflicts": int(conflict.sum()),
        "copies": int(duplicate.sum()),
        "clean": len(clean),
    }
    parts = []
    for name, part in [("fit", fit), ("hold", hold)]:
        overlap = part.messages.map(dialogue_key).isin(blocked)
        stats[name + "_overlap"] = int(overlap.sum())
        parts.append(part.loc[~overlap].copy())
    for a, b in combinations([*parts, val], 2):
        if set(a.chat_id) & set(b.chat_id) or set(a.messages.map(dialogue_key)) & set(
            b.messages.map(dialogue_key)
        ):
            raise ValueError("Split overlap by ID or dialogue")
        if not a.chat_id.is_unique or not b.chat_id.is_unique:
            raise ValueError("Duplicate chat_id")
    return parts[0], parts[1], stats


def read_split(
    path: Path, *, test: bool = False, with_messages: bool = False
) -> pd.DataFrame:
    """Test remains ID-only unless explicitly requested for inference."""
    columns = {"chat_id", "vertical", "payload"}
    if not test:
        columns.add("target")
    if set(pd.read_csv(path, nrows=0)) != columns:
        raise ValueError("Unexpected columns")
    df = pd.read_csv(
        path,
        dtype=str,
        na_filter=False,
        usecols=["chat_id"] if test and not with_messages else None,
    )
    if df.map(lambda s: not s.strip()).any().any():
        raise ValueError("Empty field")
    if not test or with_messages:
        if not df.vertical.isin(VERTICALS).all():
            raise ValueError("Unknown vertical")
        df["messages"] = df.pop("payload").map(json.loads)
        for chat in df.messages:
            if (
                not isinstance(chat, list)
                or not chat
                or not all(
                    isinstance(m, dict)
                    and isinstance(m.get("side"), bool)
                    and isinstance(m.get("text"), str)
                    and m["text"].strip()
                    for m in chat
                )
            ):
                raise ValueError("Invalid message structure")
    return df


def serialize(vertical: str, messages: list[dict]) -> tuple[str, list[int]]:
    """Return dialogue and absolute start of each verbatim message."""
    text = vertical
    starts = []
    for m in messages:
        text += "\nSELLER: " if m["side"] else "\nBUYER: "
        starts.append(len(text))
        text += m["text"]
    return text, starts


def occurrences(messages: list[dict], target: str, seller: bool) -> list[Span]:
    """Include overlapping literal matches. No semantic or boundary filtering."""
    result = []
    for i, m in enumerate(messages):
        if m["side"] != seller or target in ("NONE", ""):
            continue
        start = m["text"].find(target)
        while start >= 0:
            result.append(Span(i, start, start + len(target), target))
            start = m["text"].find(target, start + 1)
    return result


def token_span(
    offsets: list[tuple[int, int]], start: int, end: int
) -> tuple[int, int, bool] | None:
    """Inclusive token pair covering both endpoints, plus boundary exactness."""
    indices = [i for i, (a, b) in enumerate(offsets) if a < b and a < end and b > start]
    if not indices:
        return None
    first, last = indices[0], indices[-1]
    left, right = offsets[first][0], offsets[last][1]
    if left <= start and right >= end:
        return first, last, (left, right) == (start, end)
    return None
