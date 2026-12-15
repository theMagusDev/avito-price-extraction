"""Small regularized selectors. Only fit() consumes labels."""

import numpy as np

from .answer_selection import GRID, choose, thresholds
from .calibration import logistic
from .ensemble import QA, decisions, folds, voting
from .span_fusion import PRIMARY

AGREEMENT = ["none", "votes", "first", "support"]
EXTRA = {
    "agreement": [],
    "gap": ["gap", "missing_gap"],
    "margin": ["margin", "missing_margin"],
    "calibrated": ["calibrated"],
    "entropy_mass": ["entropy", "mass"],
}
CALIBRATION = ["raw", "none", *EXTRA["margin"], *EXTRA["gap"], *EXTRA["entropy_mass"]]


def subset(data, indices):
    """Split by chat and map candidate rows back to contiguous local IDs."""
    result = {}
    for variant, (x, d) in data.items():
        frame = x.iloc[indices].reset_index(drop=True)
        if not d.empty:
            remap = np.full(len(x), -1)
            remap[indices] = np.arange(len(indices))
            ids = remap[d.chat]
            d = d.loc[ids >= 0].assign(chat=ids[ids >= 0]).reset_index(drop=True)
        result[variant] = frame, d
    return result


def fit_selectors(d, target, inner):
    y = d.text.to_numpy() == target[d.chat]
    # Every chat contributes unit weight, independent of pool size.
    weights = 1 / d.groupby("chat").chat.transform("size").to_numpy()
    assignments = inner[d.chat]
    calibrated = np.empty(len(d))
    for i in range(3):
        train = assignments != i
        model = logistic(d.loc[train, CALIBRATION], y[train], weights[train])
        calibrated[~train] = model.predict_proba(d.loc[~train, CALIBRATION])[:, 1]
    rows = d.assign(calibrated=calibrated)
    return {
        "calibrator": logistic(d[CALIBRATION], y, weights),
        "selectors": {
            name: logistic(rows[AGREEMENT + extra], y, weights)
            for name, extra in EXTRA.items()
        },
    }


def fit(gold, data, models):
    inner = folds(gold, 3)
    state = {"models": tuple(models), "variants": {}}
    for name, (x, d) in data.items():
        params = {
            "exact": thresholds(x, gold, models),
            "limited": thresholds(x, gold, models, GRID),
        }
        if name in PRIMARY:
            params.update(fit_selectors(d, gold.target.to_numpy(), inner))
        state["variants"][name] = params
    return state


def predict(state, data):
    """Same path for outer evaluation, frozen validation and unlabeled chats."""
    models = state["models"]
    predictions = {}
    confidence = {}
    for variant, (x, d) in data.items():
        if tuple(k.removesuffix("_top") for k in x if k.endswith("_top")) != models:
            raise ValueError("Model set or order differs from the fitted policy")
        params = state["variants"][variant]
        rules = {
            k.removeprefix("rule_"): x[k].to_numpy() for k in x if k.startswith("rule_")
        }
        for name, ts in (
            ("zero", dict.fromkeys(models, 0)),
            ("exact", params["exact"]),
            ("limited", params["limited"]),
        ):
            f = decisions(x, ts, models)
            for m in models:
                rules[m + "_" + name] = f[m].to_numpy()
            rules["majority_" + name] = voting(f, fallback=models[0])
            if set(QA) < set(models):
                rules["majority_qa_" + name] = voting(f[list(QA)])
        if variant in PRIMARY:
            cal = params["calibrator"].predict_proba(d[CALIBRATION])[:, 1]
            rows = d.assign(calibrated=cal)
            scores = {"raw": d.raw.to_numpy(), "calibrated": cal}
            for name, model in params["selectors"].items():
                p = model.predict_proba(rows[AGREEMENT + EXTRA[name]])[:, 1]
                scores["lr_" + name] = p
                rules["lr_" + name] = choose(d, p, d.chat.ge(0))[0]
            confidence[variant] = d[["chat", "text"]].assign(**scores)
        predictions.update({variant + "_" + k: p for k, p in rules.items()})
    return predictions, confidence
