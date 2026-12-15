import numpy as np
import pandas as pd

from .candidates import Span


def oracle_miss(target: str, spans: list[Span]) -> bool:
    return target != "NONE" and all(s.text != target for s in spans)


def best_candidates(chats: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Max across occurrences equals max across text maxima. First occurrence wins ties."""
    if len(scores) != chats.spans.map(len).sum() or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per occurrence")
    rows = []
    offset = 0
    for r in chats.itertuples():
        group = scores[offset : offset + len(r.spans)]
        offset += len(group)
        if len(group):
            i = group.argmax()
            rows.append((r.chat_id, r.spans[i].text, group[i]))
        else:
            rows.append((r.chat_id, "NONE", np.nan))
    return pd.DataFrame(rows, columns=["chat_id", "best", "score"])


def decide(best: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Keep the best score even when abstaining. Empty dialogues have no score."""
    return best.assign(target_price=best.best.where(best.score >= threshold, "NONE"))
