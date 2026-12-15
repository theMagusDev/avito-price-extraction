"""Binary events are distinct. Conditional correctness is fit on positives only."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import VERTICALS
from .ensemble import GEN_FLAGS, GEN_SCORES, NONE, SEED


def targets(gold, best):
    positive = np.asarray(gold) != NONE
    exact = positive & (np.asarray(best) == np.asarray(gold))
    return {
        "answer": positive,
        "correct": exact,
        "conditional": exact,
        "none": ~positive,
    }


def logistic(frame, y, weights=None, c=0.1):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=1 / c, max_iter=500, random_state=SEED),
    ).fit(frame, y, logisticregression__sample_weight=weights)


def features(x, m, models, variant):
    best = x[m + "_best"]
    f = pd.DataFrame({"missing": best.eq("").astype(int)})
    if m == "qwen":
        for col in GEN_SCORES + GEN_FLAGS:
            f[col] = x[m + "_" + col]
    else:
        f["margin"] = x[m + "_margin"].replace(-np.inf, 0)
        if variant == "platt":
            return f
        if m == "ner":
            n = x[m + "_best_tokens"]
            f["tokens"] = n
            if variant == "rich":
                f["per_token"] = f.margin / n.clip(lower=1)
                f["interaction"] = f.margin * n
        else:
            # null and margin span the same information as best and null.
            f["null"] = x[m + "_null_score"]
    f["length"] = best.str.len()
    f["chars"] = np.log1p(x.chars)
    f["n_v2"] = x.v2.map(len)
    f["agreement"] = sum(
        (best.eq(x[k + "_best"]) & best.ne("")).astype(int) for k in models if k != m
    )
    for v in VERTICALS:
        f[v] = x.vertical.eq(v).astype(int)
    return f


def fit_calibration(x, gold, models, diagnostics=False):
    fitted = {}
    for m in models:
        labels = targets(gold.target, x[m + "_best"])
        variants = ["rich"]
        if diagnostics and m != "qwen":
            variants += ["platt"]
            if m == "ner":
                variants += ["no_interaction"]
        for variant in variants:
            f = features(x, m, models, variant)
            for name in (
                ("answer", "correct", "conditional")
                if diagnostics
                else ("answer", "correct")
            ):
                mask = (
                    labels["answer"] if name == "conditional" else np.ones(len(x), bool)
                )
                y = labels[name][mask]
                fitted[m, variant, name] = logistic(
                    f.loc[mask], y, c=10 if variant == "platt" else 0.1
                )
                if variant == "platt":
                    margin = x[m + "_margin"].to_numpy()[mask]
                    valid = np.isfinite(margin)
                    signed = margin[valid] * (1 - 2 * y[valid].astype(float))
                    opt = minimize_scalar(
                        lambda log_t, z=signed: np.logaddexp(
                            0, z / np.exp(log_t)
                        ).mean(),
                        bounds=(-4, 4),
                        method="bounded",
                    )
                    if not opt.success:
                        raise RuntimeError(opt.message)
                    fitted[m, "temperature", name] = float(np.exp(opt.x))
                    fitted[m, "sigmoid", name] = 1.0
    return fitted


def probabilities(x, models, fitted):
    out = {}
    cache = {}
    for (m, variant, event), est in fitted.items():
        if isinstance(est, float):
            p = expit(x[m + "_margin"].to_numpy() / est)
        else:
            if (m, variant) not in cache:
                cache[m, variant] = features(x, m, models, variant)
            p = est.predict_proba(cache[m, variant])[:, 1]
        if event != "answer":
            p = np.where(x[m + "_best"].ne(""), p, 0.0)
        out[m, variant, event] = p
        if event == "answer":
            out[m, variant, "none"] = 1 - p
        if event == "conditional":
            out[m, variant, "product"] = out[m, variant, "answer"] * p
    return out


def calibration_report(x, gold, probs):
    rows, bins, curves = [], [], []
    for (m, variant, event), p in probs.items():
        labels = targets(gold.target, x[m + "_best"])
        y = labels["correct" if event == "product" else event]
        if event == "conditional":
            y, p = y[labels["answer"]], p[labels["answer"]]
        key = {"model": m, "variant": variant, "event": event}
        indices = np.minimum((p * 10).astype(int), 9)
        ece = 0.0
        for i in np.unique(indices):
            sel = indices == i
            freq, mean = y[sel].mean(), p[sel].mean()
            bins.append(dict(**key, bin=i, n=sel.sum(), observed=freq, estimated=mean))
            ece += sel.mean() * abs(freq - mean)
        clipped = p.clip(1e-12, 1 - 1e-12)
        rows.append(
            dict(
                **key,
                n=len(y),
                positives=y.sum(),
                brier=np.mean((p - y) ** 2),
                nll=-np.mean(np.where(y, np.log(clipped), np.log1p(-clipped))),
                ece=ece,
                auroc=roc_auc_score(y, p),
                auprc=average_precision_score(y, p),
            )
        )
        if event == "correct":
            order = np.argsort(-p, kind="stable")
            for frac in np.arange(1, 21) / 20:
                idx = order[: round(len(p) * frac)]
                curves.append(
                    dict(**key, coverage=len(idx) / len(p), risk=1 - y[idx].mean())
                )
    return {"calibration_metrics": rows, "reliability": bins, "risk": curves}
