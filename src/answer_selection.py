"""Nested stacking over chats. The selector sees cross-fitted decisions and probabilities."""

import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .calibration import fit_calibration, logistic, probabilities
from .candidates import normalize
from .data import VERTICALS
from .ensemble import GROUPS, NONE, QA, SEED, decisions, folds, pool, voting
from .metrics import score

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
GRID = (-1.0, -0.5, 0.0, 0.5, 1.0)
# One change per step where possible. B adds rejected prices, C guarantees NONE.
VARIANTS = {
    "agree": ("A", "s"),
    "raw": ("A", "sr"),
    "calibrated": ("A", "sc"),
    "length": ("A", "scl"),
    "final": ("A", "sclt"),
    "best": ("B", "sclt"),
    "joint": ("C", "sclt"),
    "unweighted": ("C", "sclt"),
    "emphasis": ("C", "sclt"),
    "disagree": ("C", "sclt"),
    "cat": ("C", "sclt"),
    "price": ("C", "sclt"),
}
CAT_PARAMS = {
    "depth": 4,
    "iterations": 80,
    "learning_rate": 0.07,
    "l2_leaf_reg": 5,
    "random_seed": SEED,
    "thread_count": 2,
    "verbose": False,
    "allow_writing_files": False,
    "task_type": "CPU",
}


def metric(gold, p):
    return score(
        gold, pd.DataFrame({"chat_id": gold.chat_id.to_numpy(), "target_price": p})
    )[0]


def tune_threshold(gold, best, margin, grid=None, default=0.0):
    """Sweep tied groups, including zero and all gold positives in the denominator."""
    best, margin = np.asarray(best), np.asarray(margin)
    valid = (best != "") & np.isfinite(margin)
    if not valid.any():
        return default
    idx = np.flatnonzero(valid)
    idx = idx[np.argsort(-margin[idx])]
    y = gold.target.to_numpy()
    vert = gold.vertical.to_numpy()[:, None] == np.array(VERTICALS)
    total = vert[y != NONE].sum(0)
    correct = (best[idx] == y[idx]) & (y[idx] != NONE)
    tp = np.cumsum(vert[idx] * correct[:, None], 0)
    values = (2 * tp / np.maximum(1, np.cumsum(vert[idx], 0) + total)).mean(1)
    levels = -margin[idx]
    options = np.r_[default, np.unique(margin[idx])[::-1] if grid is None else grid]
    counts = np.searchsorted(levels, -options, side="right")
    return float(options[np.r_[0.0, values][counts].argmax()])


def thresholds(x, gold, models, grid=None):
    return {
        m: tune_threshold(gold, x[m + "_best"], x[m + "_margin"], grid)
        for m in models
        if m != "qwen"
    }


def scale(ts, alpha):
    return {m: t * alpha for m, t in ts.items()}


def committees(final, settings, models):
    groups = dict(GROUPS, all=models)
    out = {
        f"majority_{k}": voting(final[list(ms)])
        for k, ms in groups.items()
        if k != "four" or len(models) > 4
    }
    out["majority_mts"] = voting(final, fallback="mts")
    out["majority_train"] = voting(final, fallback=settings["fallback"])
    out["plurality"] = voting(final, "plurality")
    out["answer_vote"] = voting(final, "answerability")
    for k, w in settings["weights"].items():
        out["weighted_" + k] = voting(final, "plurality", weights=w)
    return out


def crossfit(x, gold, models):
    inner = folds(gold, 3)
    finals, cal, scaled = [], [], []
    for i in range(3):
        train, held = inner != i, inner == i
        a, b = x[train], x[held]
        y = gold[train]
        ts = thresholds(a, y, models)
        parts = [
            decisions(b, scale(ts, alpha), models).set_axis(np.flatnonzero(held))
            for alpha in ALPHAS
        ]
        finals.append(parts[-1])
        scaled.append(pd.concat(parts, axis=1, keys=ALPHAS))
        pred = probabilities(b, models, fit_calibration(a, y, models))
        cal.append(pd.DataFrame(pred, index=np.flatnonzero(held)))
    return (
        pd.concat(finals).sort_index(),
        pd.concat(cal).sort_index(),
        pd.concat(scaled).sort_index(),
        inner,
    )


def voting_config(gold, final, scaled, models):
    quality = np.array([metric(gold, final[m].to_numpy()) for m in models])
    # Scores from inner held-out predictions only. Prefer uniform weights on ties.
    options = [[1] * len(models)] + [
        [2 if m == key else 1 for m in models] for key in ("base", "mts", "ner")
    ]
    chosen = max(
        options, key=lambda w: metric(gold, voting(final, "plurality", weights=w))
    )
    alpha = {
        m: max(ALPHAS, key=lambda a: metric(gold, scaled[a, m].to_numpy()))
        for m in models
        if m != "qwen"
    }
    return {
        "fallback": models[quality.argmax()],
        "alpha": alpha,
        "weights": {
            "equal": options[0],
            "quality": quality.tolist(),
            "shrunk": ((quality + quality.mean()) / 2).tolist(),
            "inner": chosen,
        },
    }


def candidate_text(text, messages, v2, others):
    if text == NONE:
        return [0] * 10
    hits = [i for i, m in enumerate(messages) if not m["side"] and text in m["text"]]
    amount = normalize(text)
    return [
        any(c.isdigit() for c in text),
        bool(re.search(r"руб|₽|р\b|usd|eur|[$€]", text, re.IGNORECASE)),
        bool(re.search(r"тыс|тыщ|[кkт]\b|млн|лям", text, re.IGNORECASE)),
        text in v2,
        sum(m["text"].count(text) for m in messages if not m["side"]),
        hits[-1] / len(messages),
        any(m["side"] and text in m["text"] for m in messages),
        any(text in t or t in text for t in others),
        max((SequenceMatcher(None, text, t).ratio() for t in others), default=0.0),
        amount.value is not None and any(normalize(t) == amount for t in others),
    ]


def design(x, final, probs, models):
    """Construct C once. A/B membership is explicit, and support is never imputed."""
    best = x[[m + "_best" for m in models]].to_numpy()
    votes = final.to_numpy()
    memberships = []
    for i, (row, top) in enumerate(zip(votes, best, strict=True)):
        a = pool(row, top, "A")
        b = pool(row, top, "B")
        for t in pool(row, top, "C"):
            memberships.append((i, t, t in a, t in b, True, len(a)))
    d = pd.DataFrame(memberships, columns=["chat", "text", "A", "B", "C", "s_unique"])
    idx = d.chat.to_numpy()
    t = d.text.to_numpy()
    null = t == NONE
    support = best[idx] == t[:, None]
    emitted = votes[idx] == t[:, None]
    positive = (votes != NONE).sum(1)
    answer = np.column_stack([probs[m, "rich", "answer"] for m in models])
    correct = np.column_stack([probs[m, "rich", "correct"] for m in models])
    confidence = np.where(
        null[:, None], 1 - answer[idx], np.where(support, correct[idx], np.nan)
    )
    d["s_none"] = null
    d["s_final"] = emitted.sum(1)
    d["s_best"] = support.sum(1)
    d["s_union"] = (emitted | support).sum(1)
    d["s_positive"] = positive[idx]
    d["s_reject"] = len(models) - positive[idx]
    d["s_mixed"] = (positive[idx] > 0) & (positive[idx] < len(models))
    d["s_qa_ner"] = emitted[:, : len(QA)].any(1) & emitted[:, models.index("ner")]
    d["s_weighted"] = emitted.sum(1) + emitted[:, 0]
    d["c_max"] = np.nanmax(confidence, 1)
    d["c_mean"] = np.nanmean(confidence, 1)
    d["c_gap"] = d.c_max - d.groupby("chat").c_max.transform("max")
    d["c_answer"] = answer.mean(1)[idx]
    d["l_chars"] = np.where(null, 0, d.text.str.len())
    d["l_dialogue"] = np.log1p(x.chars.to_numpy()[idx])
    d["l_turns"] = x.messages.map(len).to_numpy()[idx]
    d["l_tokens"] = np.where(
        support[:, models.index("ner")], x.ner_best_tokens.to_numpy()[idx], 0
    )
    gate = pd.DataFrame(
        {
            "positive": positive,
            "none": len(models) - positive,
            "unique": d.groupby("chat").s_unique.first(),
            "chars": np.log1p(x.chars),
            "v2": x.v2.map(len),
            "turns": x.messages.map(len),
        }
    )
    for j, m in enumerate(models):
        d["s_vote_" + m] = emitted[:, j]
        d["s_top_" + m] = support[:, j]
        d["c_conf_" + m] = confidence[:, j]
        d["c_missing_" + m] = np.isnan(confidence[:, j])
        d["c_answer_" + m] = answer[idx, j]
        gate["a_" + m] = answer[:, j]
        gate["q_" + m] = correct[:, j]
        gate["missing_" + m] = x[m + "_best"].eq("")
        for col in ["mean_logp", "logp_none"] if m == "qwen" else ["margin"]:
            signal = x[m + "_" + col].replace(-np.inf, 0).to_numpy()
            gate[m + "_" + col] = signal
            d["r_" + m + "_" + col] = np.where(
                support[:, j] | null, signal[idx], np.nan
            )
            d["r_empty_" + m] = best[idx, j] == ""
    for v in VERTICALS:
        gate[v] = x.vertical.eq(v)
        d["t_" + v] = gate[v].to_numpy()[idx]
    d["t_count"] = gate.v2.to_numpy()[idx]
    texts = [
        candidate_text(s, x.messages.iat[i], x.v2.iat[i], set(best[i]) - {"", s})
        for i, s in zip(idx, t, strict=True)
    ]
    cols = [
        "digit",
        "currency",
        "scale",
        "v2",
        "occurrences",
        "position",
        "seller",
        "nested",
        "similar",
        "equivalent",
    ]
    d[["t_" + c for c in cols]] = texts
    return d, gate


def matrix(d, groups):
    cols = [k for k in d if k.startswith(tuple(g + "_" for g in groups))]
    return d[cols].astype(float).fillna(0.0)


def choose(d, scores, mask):
    sub = d.loc[mask, ["chat", "text"]].assign(value=scores[mask])
    winners = sub.loc[sub.groupby("chat").value.idxmax()].set_index("chat")
    n = d.chat.max() + 1
    return (
        winners.text.reindex(range(n), fill_value=NONE).to_numpy(),
        winners.value.reindex(range(n), fill_value=-np.inf).to_numpy(),
    )


def fit_models(x, gold, models):
    final, cal, scaled, inner = crossfit(x, gold, models)
    config = voting_config(gold, final, scaled, models)
    ts = thresholds(x, gold, models)
    policies = {
        "zero": scale(ts, 0),
        "exact": ts,
        "limited": thresholds(x, gold, models, GRID),
        "inner": {m: v * config["alpha"][m] for m, v in ts.items()},
        **{f"shrink{a}": scale(ts, a) for a in ALPHAS[1:-1]},
    }
    d, gate = design(x, final, cal, models)
    y = d.text.to_numpy() == gold.target.to_numpy()[d.chat]
    estimators = {}
    for name, (kind, groups) in VARIANTS.items():
        mask = d[kind].copy()
        if name == "disagree":
            mask &= d.s_unique.gt(1)
        if name == "price":
            mask &= d.text.ne(NONE)
        rows = d[mask]
        f = matrix(rows, groups)
        w = 1 / rows.groupby("chat").chat.transform("size").to_numpy()
        if name == "emphasis":
            w *= np.where(rows.s_unique.gt(1), 3.0, 1.0)
        if name == "cat":
            estimator = CatBoostClassifier(**CAT_PARAMS).fit(
                f, y[mask].astype(int), sample_weight=w
            )
        else:
            estimator = logistic(f, y[mask], None if name == "unweighted" else w)
        estimators[name] = estimator
    # Train-only decision rule, shrunk halfway to 0.5. Scores here are fitted
    # selector outputs on cross-fitted base features, not reported OOF estimates.
    price = d.text.ne(NONE)
    scores = estimators["price"].predict_proba(matrix(d, "sclt"))[:, 1]
    selected, values = choose(d, scores, price)
    opt = tune_threshold(gold, selected, values, default=0.5)
    state = {
        "models": models,
        "thresholds": policies,
        "voting": config,
        "selectors": estimators,
        "gate": logistic(gate, gold.target.ne(NONE)),
        "decision": (0.5 + opt) / 2,
        "calibration": fit_calibration(x, gold, models, True),
    }
    return state, inner


def apply_models(state, x, method=None):
    """Reuse the same scoring path for evaluation and persisted inference."""
    models = state["models"]
    out = {}
    for policy, ts in state["thresholds"].items():
        f = decisions(x, ts, models)
        for m in models:
            if m != "qwen" or policy == "exact":
                out[m + "_" + policy] = f[m].to_numpy()
        if policy == "exact":
            final = f
        elif policy in ("zero", "inner", "shrink0.5"):
            out["vote_" + policy] = voting(f)
    out.update(committees(final, state["voting"], models))
    if method in out:
        return out, None, None
    probs = probabilities(x, models, state["calibration"])
    d, gate = design(x, final, probs, models)
    out["confidence"] = choose(d, d.c_mean.to_numpy(), d.C)[0]
    for name, (kind, groups) in VARIANTS.items():
        if method and method != name and name != "price":
            continue
        scores = state["selectors"][name].predict_proba(matrix(d, groups))[:, 1]
        if name == "price":
            price, value = choose(d, scores, d.text.ne(NONE))
            a = state["gate"].predict_proba(gate)[:, 1]
            out["two_stage"] = np.where(a >= 0.5, price, NONE)
            out["verify"] = np.where(value >= 0.5, price, NONE)
            out["compare"] = np.where(value > 1 - a, price, NONE)
            out["regularized"] = np.where(value >= state["decision"], price, NONE)
        else:
            answer = choose(d, scores, d[kind])[0]
            if name == "disagree":
                answer = np.where(final.nunique(axis=1) > 1, answer, final.base)
            out[name] = answer
    return out, probs, d
