import pandas as pd

from .data import VERTICALS


def score(gold: pd.DataFrame, predictions: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Stepik exact match. Assign zero for an empty denominator, including absent groups."""
    for frame, label in [(gold, "target"), (predictions, "target_price")]:
        if not frame.chat_id.is_unique or not all(
            isinstance(x, str) and x.strip()
            for col in ("chat_id", label)
            for x in frame[col]
        ):
            raise ValueError("Expected unique IDs and nonempty strings")
    if set(gold.chat_id) != set(predictions.chat_id):
        raise ValueError("ID mismatch")
    if not gold.vertical.isin(VERTICALS).all():
        raise ValueError("Invalid vertical")
    truth = gold.set_index("chat_id")
    pred = predictions.set_index("chat_id").target_price.reindex(truth.index)
    counts = (
        pd.DataFrame(
            {
                "P": pred != "NONE",
                "T": truth.target != "NONE",
                "C": (pred != "NONE") & pred.eq(truth.target),
            }
        )
        .groupby(truth.vertical, observed=True)
        .sum()
        .reindex(VERTICALS, fill_value=0)
    )
    counts["F1"] = 2 * counts.C / (counts.P + counts["T"]).clip(lower=1)
    return float(counts.F1.mean()), counts
