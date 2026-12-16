"""Candidate ranking. Threshold votes supplied by the caller must be cross-fitted."""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calibration import logistic
from .data import VERTICALS
from .ensemble import NONE, SEED, pool
from .final_ensemble import LONG, Q


def q_features(x):
    return x.filter(regex=f"^{Q}_").drop(columns=Q + "_best")


def design(x, final, models=LONG, extra=None):
    """One row per unique answer. Each final is either NONE or an unthresholded best."""
    keys = (*models, Q)
    best = x[[m + "_best" for m in keys]].to_numpy()
    options = [pool([], row, "C") for row in best]
    if extra is not None:
        for i, values in extra.groupby("chat", sort=False).text:
            options[i] = tuple(dict.fromkeys((*options[i], *values)))
    text = pd.Series(options).explode()
    idx = text.index.to_numpy()
    t = text.to_numpy()
    flags = {
        "chat": idx,
        "text": t,
        "none": t == NONE,
        "length": text.str.len().to_numpy(),
        "pool_size": np.repeat(list(map(len, options)), list(map(len, options))),
    }
    for v in VERTICALS:
        flags[v] = x.vertical.eq(v).to_numpy()[idx]
    flags["chars"] = x.messages.map(
        lambda ms: sum(len(m["text"]) for m in ms)
    ).to_numpy()[idx]
    support = []
    margins = []
    votes = []
    for m in models:
        b = x[m + "_best"].to_numpy()[idx]
        present = b != ""
        match = b == t
        prefix = m + "_"
        margin = x[prefix + "margin"].to_numpy()[idx]
        zero = np.where(present & (margin >= 0), b, NONE) == t
        vote = final[m].to_numpy()[idx] == t
        for col in ("best_score", "null_score", "margin"):
            flags[prefix + col] = np.where(
                present | (col == "null_score"), x[prefix + col].to_numpy()[idx], 0
            )
        for col, values in {
            "match": match,
            "zero": zero,
            "vote": vote,
            "present": present,
            "length": x[prefix + "best"].str.len().to_numpy()[idx],
        }.items():
            flags[prefix + col] = values
        signed = np.where(match, 1, np.where(t == NONE, -1, 0)) * np.tanh(margin / 4)
        flags[prefix + "signed"] = signed
        margins.append(signed)
        support.append(match)
        votes.append(vote)
    flags.update(
        support=np.sum(support, axis=0),
        votes=np.sum(votes, axis=0),
        strength=np.mean(margins, axis=0),
    )
    q = final[Q].to_numpy()[idx] == t
    flags["checked_match"] = q
    for c, series in q_features(x).items():
        flags[c] = series.to_numpy()[idx]
    flags[Q + "_match_conf"] = np.exp(flags[Q + "_logp_generated"]) * q
    frame = pd.DataFrame(flags)
    if extra is not None:
        frame = frame.merge(
            extra, on=["chat", "text"], how="left", validate="1:1"
        ).fillna(0)
    return frame


def train_model(kind, frame, gold, confidence=True):
    cols = [
        c
        for c in frame
        if c not in ("chat", "text") and (confidence or not c.startswith(Q + "_"))
    ]
    y = frame.text.to_numpy() == gold.target.to_numpy()[frame.chat]
    w = 1 / frame.pool_size.to_numpy()
    X = frame[cols].astype(float)
    if kind == "lr":
        model = logistic(X, y, w)
    elif kind == "cat":
        model = CatBoostClassifier(
            iterations=80,
            depth=4,
            learning_rate=0.07,
            l2_leaf_reg=5,
            random_seed=SEED,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(X, y, sample_weight=w)
    elif kind == "mlp":
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(16,),
                activation="relu",
                alpha=0.1,
                random_state=SEED,
                max_iter=100,
            ),
        )
        model.fit(X, y, mlpclassifier__sample_weight=w)
    else:
        raise ValueError(kind)
    return model, cols


def select(model, frame, cols):
    prob = pd.Series(model.predict_proba(frame[cols].astype(float))[:, 1])
    winners = prob.groupby(frame.chat).idxmax()
    return frame.loc[winners, "text"].to_numpy()


def confidence_models(x, gold):
    y = x[Q + "_best"].replace("", NONE).eq(gold.target)
    return {
        "platt": logistic(x[[Q + "_logp_generated"]], y),
        "correct": logistic(q_features(x), y),
    }


def gate_predictions(x, final, base, models):
    """Only substitute a conflicting checked answer. No gold or tuned threshold."""
    q = final[Q].to_numpy()
    votes = final[list(LONG)].eq(base, axis=0).sum(axis=1).to_numpy()
    prob = {
        "raw": np.exp(x[Q + "_logp_generated"].to_numpy()),
        "platt": models["platt"].predict_proba(x[[Q + "_logp_generated"]])[:, 1],
        "correct": models["correct"].predict_proba(q_features(x))[:, 1],
    }
    gates = {
        "disagree": votes < 4,
        "weak": votes <= 2,
        "conflict": (votes < 4) & ((q == NONE) != (base == NONE)),
    }
    for name, p in prob.items():
        gates[name] = (votes <= 2) & (p >= 0.9)
    return {"gate_" + k: np.where(mask, q, base) for k, mask in gates.items()}, prob
