"""Target-free Stage 6C inference, with explicit checkpoint keys and exact prices."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import VERTICALS
from .ensemble import NONE, aligned, encoder, generative, read_csv, voting

FAMILIES = ("vk_base", "mts", "vk_small", "ner")
SHORT = tuple(m + "_512" for m in FAMILIES)
LONG = tuple(m + "_1024" for m in FAMILIES)
Q = "qwen_sft"


def features(chats, raw):
    if "target" in chats or not chats.vertical.isin(VERTICALS).all():
        raise ValueError("Expected unlabeled chats")
    x = chats[["chat_id", "vertical", "messages"]].reset_index(drop=True)
    for m, source in raw.items():
        if m not in (*SHORT, *LONG, Q):
            raise ValueError("Unknown checkpoint")
        p = aligned(x, source if isinstance(source, pd.DataFrame) else read_csv(source))
        if m == Q:
            f = generative(p)
            for col in ("generated_chars", "min_logp"):
                f[col] = p[col].astype(float)
            price = p.target_price.ne(NONE)
            if (
                not p.p_generated_price.ne("").equals(price)
                or not f.generated_chars.eq(p.raw_response.str.len()).all()
            ):
                raise ValueError("Invalid generated answer metadata")
            f["p_generated_price"] = p.p_generated_price.replace("", 0).astype(float)
            f["has_price"] = price.astype(int)
            if (
                not np.allclose(f.p_generated_price, np.exp(f.logp_generated) * price)
                or not np.isfinite(f.drop(columns="best")).all().all()
            ):
                raise ValueError("Invalid generation probability")
        else:
            f = encoder(p, m.startswith("ner"))
        if not all(
            not t or any(not msg["side"] and t in msg["text"] for msg in ms)
            for t, ms in zip(f.best, x.messages, strict=True)
        ):
            raise ValueError(f"{m}: price outside buyer text")
        x = x.join(f.add_prefix(m + "_"))
    return x


def answers(x, thresholds):
    out = {}
    for m, t in thresholds.items():
        best = x[m + "_best"]
        out[m] = best.where(best.ne("") & x[m + "_margin"].ge(t), NONE)
    if Q + "_best" in x:
        out[Q] = x[Q + "_best"].replace("", NONE)
    return pd.DataFrame(out)


def combine(frame, cfg):
    return voting(
        frame[cfg["models"]],
        cfg["rule"],
        fallback=cfg["fallback"],
        weights=cfg["weights"],
    )


def load_final_ensemble(path):
    path = Path(path)
    if path.is_dir():
        path = path / "selected_config.json"
    cfg = json.loads(path.read_text(encoding="utf8"))
    if cfg["version"] != "6C":
        raise ValueError("Unsupported ensemble")
    if cfg["rule"] == "selector":
        cfg["estimator"] = joblib.load(path.with_name("ensemble.joblib"))
    return cfg


def predict_final(ensemble, chats, model_predictions):
    if set(model_predictions) != set(ensemble["models"]):
        raise ValueError("Incorrect checkpoint inputs")
    x = features(chats, model_predictions)
    frame = answers(x, ensemble["thresholds"])
    if ensemble["rule"] == "selector":
        from .final_selection import design, select

        prices = select(ensemble["estimator"], design(x, frame), ensemble["features"])
    else:
        prices = combine(frame, ensemble)
    return pd.DataFrame({"chat_id": x.chat_id, "target_price": prices})
