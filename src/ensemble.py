"""Stage 6A. Gold-free inputs, exact-string pools, voting and deployment API."""

import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .candidates import candidates
from .data import VERTICALS

QA = ("base", "mts", "small")
ENCODERS = (*QA, "ner")
EXTENDED = (*ENCODERS, "qwen")
GROUPS = {
    "qa": QA,
    "base_mts": QA[:2],
    "base_ner": ("base", "ner"),
    "trio": ("base", "mts", "ner"),
    "four": ENCODERS,
}
SEED = 42
NONE = "NONE"
GEN_SCORES = ("logp_generated", "mean_logp", "logp_none", "p_none", "generated_tokens")
GEN_FLAGS = (
    "contract_ok",
    "format_error",
    "absent_from_buyer",
    "absent_from_visible",
    "generation_truncated",
    "prompt_truncated",
)


def read_csv(path):
    return pd.read_csv(path, dtype=str, na_filter=False, encoding="utf8")


def aligned(chats, predictions):
    for frame in (chats, predictions):
        if not frame.chat_id.is_unique or not all(
            isinstance(x, str) and x.strip() for x in frame.chat_id
        ):
            raise ValueError("Duplicate or invalid chat_id")
    if set(chats.chat_id) != set(predictions.chat_id):
        raise ValueError("Missing or extra chat_id")
    p = predictions.set_index("chat_id").loc[chats.chat_id].reset_index()
    for col in ("vertical", "target"):
        if col in p and (col not in chats or not np.array_equal(p[col], chats[col])):
            raise ValueError(f"Incompatible {col}")
    return p


def folds(gold, k=5):
    if not gold.chat_id.is_unique:
        raise ValueError("Split chats before expanding candidates")
    strata = gold.vertical + "_" + gold.target.ne(NONE).astype(str)
    if strata.value_counts().min() < k:
        raise ValueError("Too few chats in a stratum")
    result = np.full(len(gold), -1)
    for i, (_, idx) in enumerate(
        StratifiedKFold(k, shuffle=True, random_state=SEED).split(gold, strata)
    ):
        result[idx] = i
    return result


def encoder(p, ner):
    best = p.best
    if not all(
        isinstance(t, str) and (t == "" or t.strip() and t != NONE) for t in best
    ):
        raise ValueError("Invalid best")
    f = p[["best_score", "null_score", "margin"]].astype(float)
    for col in ("margin", "best_score"):
        if not np.where(best.eq(""), np.isneginf(f[col]), np.isfinite(f[col])).all():
            raise ValueError("Inconsistent missing best or infinite score")
    if not np.isfinite(f.null_score).all() or not np.allclose(
        f.best_score - f.null_score, f.margin, atol=1e-7, rtol=1e-7
    ):
        raise ValueError("Invalid margin")
    if ner:
        n = p.best_tokens.astype(float)
        if (f.null_score != 0).any() or not (
            (n % 1 == 0) & n.between(0, 10) & (n.eq(0) == best.eq(""))
        ).all():
            raise ValueError("Inconsistent NER path")
        f["best_tokens"] = n
    f["best"] = best
    return f


def generative(p):
    f = p[list(GEN_SCORES)].astype(float)
    for col in GEN_FLAGS:
        f[col] = p[col].map({True: 1, False: 0, "True": 1, "False": 0})
    if not np.isfinite(f).all().all() or not np.allclose(np.exp(f.logp_none), f.p_none):
        raise ValueError("Invalid generative scores or flags")
    ok = f.contract_ok.eq(1)
    if (
        not ok.eq(
            (f.format_error + f.absent_from_buyer + f.generation_truncated) == 0
        ).all()
        or not p.raw_response.where(ok, NONE).eq(p.target_price).all()
        or p.target_price.str.strip().eq("").any()
        or (f.generated_tokens < 0).any()
        or (f[["logp_generated", "mean_logp", "logp_none"]] > 0).any().any()
    ):
        raise ValueError("Inconsistent generative contract")
    f["best"] = p.target_price.replace(NONE, "")
    return f


def inputs(chats, files, models=ENCODERS):
    """Allowlist columns on both sides. Stored encoder decisions never enter CV."""
    if (
        set(chats) != {"chat_id", "vertical", "messages"}
        or not chats.vertical.isin(VERTICALS).all()
    ):
        raise ValueError("Expected only chat_id, vertical and messages")
    if set(files) != set(models) or not set(models) <= set(EXTENDED):
        raise ValueError("Missing or unexpected model artifacts")
    x = chats.reset_index(drop=True).copy()
    x["v2"] = x.messages.map(lambda ms: frozenset(s.text for s in candidates(ms)))
    x["chars"] = x.messages.map(lambda ms: sum(len(m["text"]) for m in ms))
    for model in models:
        source = files[model]
        p = aligned(
            chats, source if isinstance(source, pd.DataFrame) else read_csv(source)
        )
        f = generative(p) if model == "qwen" else encoder(p, model == "ner")
        if not all(
            not t or any(not m["side"] and t in m["text"] for m in ms)
            for t, ms in zip(f.best, x.messages, strict=True)
        ):
            raise ValueError(f"{model}: answer outside buyer messages")
        x = x.join(f.add_prefix(model + "_"))
    return x


def decisions(x, thresholds, models):
    out = {}
    for m in models:
        b = x[m + "_best"]
        valid = b.ne("")
        if m != "qwen":
            valid &= x[m + "_margin"].ge(thresholds[m])
        out[m] = b.where(valid, NONE).to_numpy()
    return pd.DataFrame(out)


def pool(final, best, kind):
    if kind not in ("A", "B", "C"):
        raise ValueError("Unknown pool")
    values = list(final) if kind != "C" else [NONE]
    if kind != "A":
        values.extend(t for t in best if t)
    return tuple(dict.fromkeys(values))


def vote(answers, rule="majority", fallback=0, weights=None):
    """Tied plurality chooses the first contributor in fixed model order."""
    n = len(answers)
    if weights is None:
        weights = [1.0] * n
    if (
        len(weights) != n
        or min(weights) < 0
        or not np.isfinite(weights).all()
        or sum(weights) <= 0
    ):
        raise ValueError("Invalid votes")
    counts = Counter(answers)
    if rule == "majority":
        answer, count = counts.most_common(1)[0]
        return answer if 2 * count > n else answers[fallback]
    if rule == "answerability":
        if 2 * counts[NONE] >= n:
            return NONE
        answers = [t for t in answers if t != NONE]
        weights = [1.0] * len(answers)
    elif rule != "plurality":
        raise ValueError(rule)
    totals = Counter()
    for a, w in zip(answers, weights, strict=True):
        totals[a] += w
    return max(totals, key=totals.get)


def voting(frame, rule="majority", fallback="base", weights=None):
    idx = list(frame).index(fallback)
    return np.array(
        [
            vote(row, rule, idx, weights)
            for row in frame.itertuples(index=False, name=None)
        ],
        object,
    )


def save_ensemble(path, method, state):
    joblib.dump(
        {"version": 1, "method": method, "state": state}, Path(path), compress=3
    )


def load_ensemble(path):
    """Use JSON for weighted voting or a trusted local joblib for the full stack."""
    if Path(path).suffix == ".json":
        config = json.loads(Path(path).read_text(encoding="utf8"))
        if config["method"] != "weighted_inner":
            raise ValueError("Load models/ensemble.joblib for other policies")
        return {"version": 1, "method": config["method"], "state": config}
    bundle = joblib.load(path)
    if bundle["version"] != 1:
        raise ValueError("Unsupported ensemble version")
    return bundle


def predict(bundle, chats, files):
    """Return predictions in input chat order, using only persisted parameters."""
    state = bundle["state"]
    x = inputs(chats, files, state["models"])
    if bundle["method"] == "weighted_inner":
        final = decisions(x, state["thresholds"]["exact"], state["models"])
        prices = voting(final, "plurality", weights=state["voting"]["weights"]["inner"])
    else:
        from .answer_selection import apply_models

        prices = apply_models(state, x, method=bundle["method"])[0][bundle["method"]]
    return pd.DataFrame({"chat_id": x.chat_id, "target_price": prices})
