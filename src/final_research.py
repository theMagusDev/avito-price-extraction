"""Run from repository root with python -m src.final_research. CPU only."""

import platform
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .answer_selection import thresholds
from .calibration import logistic
from .ensemble import NONE, SEED, voting
from .ensemble_audit import save
from .ensemble_diagnostics import metrics, paired_bootstrap, tables
from .final_ensemble import (
    LONG,
    SHORT,
    Q,
    answers,
    combine,
)
from .final_evaluation import Result, check_reload, evaluate
from .final_inputs import OUT, load_split, metadata, splits
from .final_selection import (
    confidence_models,
    design,
    gate_predictions,
    select,
    train_model,
)
from .final_spans import stream_features, subset

GRID = np.arange(-4, 4.1, 0.5)
RULE = {
    "tolerance": 0.002,
    "eligible": "standard majority / weighted and full 1024 selectors",
    "priority": [
        "within tolerance and no positive leader CI against candidate",
        "fewest checkpoints",
        "majority zero, limited, exact, weighted, selector",
        "lower fold SD",
        "higher macro",
    ],
}
FIXED = (SHORT[2], LONG[0], LONG[1], LONG[3])
MODELS = SHORT + LONG


def policies(x, gold):
    return {
        "zero": dict.fromkeys(MODELS, 0.0),
        "limited": thresholds(x, gold, MODELS, GRID),
        "exact": thresholds(x, gold, MODELS),
    }


def crossfit(x, gold, inner):
    parts = []
    if len(set(inner)) not in (2, 3, 5) or min(inner) < 0:
        raise ValueError("Invalid inner folds")
    for f in sorted(set(inner)):
        mask = inner == f
        ts = thresholds(x[~mask], gold[~mask], MODELS, GRID)
        parts.append(answers(x[mask], ts))
    return pd.concat(parts, verify_integrity=True).loc[x.index]


def groups(zero, gold):
    quality = {m: metrics(gold, zero[m])["macro"] for m in MODELS}
    mixed = tuple(max(pair, key=quality.get) for pair in zip(SHORT, LONG, strict=True))
    groups = {}
    for label, group in [("512", SHORT), ("1024", LONG), ("mix", mixed)]:
        groups[label] = group
        groups[label + "q"] = (*group, Q)
    groups["trio"] = (*LONG[:2], Q)
    return groups


def voting_configs(x, gold, inner, ts):
    configs = {}
    for label, models in groups(answers(x, ts["zero"]), gold).items():
        for policy in (*ts, "weighted"):
            weighted = policy == "weighted"
            weights = [1] * len(models)
            if weighted:
                grid = [weights] + [
                    [1 + int(i == j) for i in range(len(models))]
                    for j in range(len(models))
                ]
                weights = max(
                    grid,
                    key=lambda w: metrics(
                        gold, voting(inner[list(models)], "plurality", models[0], w)
                    )["macro"],
                )
            t = ts["limited" if weighted else policy]
            configs[label + "_" + policy] = {
                "models": list(models),
                "thresholds": {m: t[m] for m in models if m != Q},
                "weights": weights,
                "fallback": models[0],
                "rule": "plurality" if weighted else "majority",
            }
    return configs


def fit(x, gold, inner, spans=None):
    ts = policies(x, gold)
    cf = crossfit(x, gold, inner)
    configs = voting_configs(x, gold, cf, ts)
    frame = design(x, cf)
    estimators = {}
    for kind in ("lr", "cat", "mlp"):
        for full in (True, False) if spans is not None else (True,):
            name = kind if full else kind + "_no_conf"
            model, cols = train_model(kind, frame, gold, full)
            estimators[name] = (model, cols)
            if full:
                configs[name] = {
                    "models": [*LONG, Q],
                    "thresholds": {m: ts["limited"][m] for m in LONG},
                    "features": cols,
                    "rule": "selector",
                    "fallback": "NONE first on equal probability",
                    "weights": None,
                }
    if spans is None:
        return {"configs": configs, "ts": ts, "estimators": estimators}
    none = frame[frame.none].drop(columns=["chat", "text"]).astype(float)
    binary = logistic(none, gold.target.ne(NONE))
    positive = frame[~frame.none & frame.chat.isin(gold.index[gold.target.ne(NONE)])]
    ranker = train_model("lr", positive, gold)
    for prefix, extra in [("standard512", None), ("span", spans)]:
        frame = design(x, cf, SHORT, extra)
        for kind in ("lr", "cat"):
            estimators[prefix + "_" + kind] = train_model(kind, frame, gold)
    return {
        "ts": ts,
        "configs": configs,
        "estimators": estimators,
        "calibration": confidence_models(x, gold),
        "binary": binary,
        "ranker": ranker,
    }


def infer(state, x, spans=None):
    frames = {k: answers(x, t) for k, t in state["ts"].items()}
    zero, limited = frames["zero"], frames["limited"]
    pred = {m: zero[m].to_numpy() for m in (*MODELS, Q)}
    for name, cfg in state["configs"].items():
        if cfg["rule"] != "selector":
            policy = name.split("_")[-1]
            pred[name] = combine(
                frames["limited" if policy == "weighted" else policy], cfg
            )
    frame = design(x, limited)
    for kind in ("lr", "cat", "mlp"):
        model, cols = state["estimators"][kind]
        pred[kind] = select(model, frame, cols)
    if spans is None:
        return {k: pred[k] for k in state["configs"]}
    accept = (
        state["binary"].predict_proba(
            frame[frame.none].drop(columns=["chat", "text"]).astype(float)
        )[:, 1]
        >= 0.5
    )
    positive = frame[~frame.none].reset_index(drop=True)
    model, cols = state["ranker"]
    ranked = pd.Series(
        select(model, positive, cols), index=positive.chat.unique()
    ).reindex(x.index, fill_value=NONE)
    pred["two_stage"] = np.where(accept, ranked, NONE)
    for group in (FIXED, (*FIXED, Q)):
        pred["pilot" + str(len(group))] = voting(zero[list(group)], fallback=LONG[0])
    for m in (*LONG, Q):
        group = [k for k in (*LONG, Q) if k != m]
        pred["drop_" + m] = voting(limited[group], fallback=group[0])
    pred["all9"] = voting(zero[[*MODELS, Q]], "plurality", LONG[0], [0.5] * 8 + [1])
    extra, rules = spans
    for prefix, models, data in [
        ("", LONG, None),
        ("standard512_", SHORT, None),
        ("span_", SHORT, extra),
    ]:
        if prefix:
            frame = design(x, limited, models, data)
        for kind in (
            ("lr", "cat") if prefix else ("lr_no_conf", "cat_no_conf", "mlp_no_conf")
        ):
            name = prefix + kind
            model, cols = state["estimators"][name]
            pred[name] = select(model, frame, cols)
    gates, prob = gate_predictions(x, zero, pred["1024_zero"], state["calibration"])
    pred.update(gates)
    pred.update({k: rules[k].to_numpy() for k in ("rrf", "rrf_q")})
    pred["span_gate"] = np.where(
        rules.uncertain & (prob["correct"] >= 0.9), pred[Q], pred["512_zero"]
    )
    return pred, prob


def cross_validate(x, gold, folds, spans):
    pred, prob, results, settings = [], [], [], []
    for f in range(5):
        print("Outer fold", f, flush=True)
        train = np.flatnonzero(folds.fold != f)
        held = np.flatnonzero(folds.fold == f)
        state = fit(
            x.iloc[train].reset_index(drop=True),
            gold.iloc[train].reset_index(drop=True),
            folds[f"inner_{f}"].to_numpy()[train],
            subset(spans, train)[0],
        )
        forecasts, scores = infer(
            state, x.iloc[held].reset_index(drop=True), subset(spans, held)
        )
        pred.append(pd.DataFrame(forecasts, index=held))
        prob.append(pd.DataFrame(scores, index=held))
        results.append(tables(gold.iloc[held], forecasts).assign(fold=f))
        settings.append(state["configs"])
    oof = pd.concat(pred, verify_integrity=True).sort_index()
    if not oof.index.equals(gold.index) or oof.isna().any().any():
        raise ValueError("Incomplete OOF")
    fold = pd.concat(results)
    fold.to_csv(OUT / "fold_metrics.csv")
    save(OUT / "fold_config.json", settings)
    cv = tables(gold, oof).join(fold.groupby(level=0).macro.std().rename("sd"))
    cv["eligible"] = cv.index.isin(settings[0])
    cv.sort_values("macro", ascending=False).to_csv(OUT / "cv_results.csv")
    return oof, pd.concat(prob).sort_index(), cv, settings[0]


def choose(cv, configs, gold, pred):
    eligible = cv[cv.eligible]
    leader = eligible.macro.idxmax()
    near = eligible[eligible.macro >= eligible.macro.max() - RULE["tolerance"]]
    intervals = paired_bootstrap(
        gold,
        {m: pred[m].to_numpy() for m in near.index},
        [(m, leader) for m in sorted(near.index) if m != leader],
    )
    excluded = {
        r["reference"] for r in intervals if r["vertical"] == "macro" and r["low"] > 0
    }

    def key(m):
        kind = m.split("_")[-1]
        priority = (
            ["zero", "limited", "exact", "weighted"].index(kind) if "_" in m else 4
        )
        return len(configs[m]["models"]), priority, cv.at[m, "sd"], -cv.at[m, "macro"]

    return leader, min((m for m in near.index if m not in excluded), key=key), intervals


def nested(x, gold, folds, oof):
    """Repeat the complete primary competition inside each saved outer training set."""
    chosen = []
    pooled = pd.Series(index=gold.index, dtype=object)
    for f in range(5):
        print("Nested selection", f, flush=True)
        mask = folds.fold != f
        inner = folds.loc[mask, f"inner_{f}"].to_numpy()
        a = x[mask].reset_index(drop=True)
        y = gold[mask].reset_index(drop=True)
        parts = []
        scores = []
        for j in range(3):
            train = inner != j
            state = fit(
                a[train].reset_index(drop=True),
                y[train].reset_index(drop=True),
                inner[train],
            )
            held = ~train
            values = infer(state, a[held].reset_index(drop=True))
            parts.append(pd.DataFrame(values, index=np.flatnonzero(held)))
            scores.append(tables(y[held], values))
        preds = pd.concat(parts, verify_integrity=True).sort_index()
        cv = tables(y, preds).assign(
            eligible=True, sd=pd.concat(scores).groupby(level=0).macro.std()
        )
        leader, winner, _ = choose(cv, state["configs"], y, preds)
        pooled.loc[~mask] = oof.loc[~mask, winner]
        chosen.append(
            {
                "fold": f,
                "leader": leader,
                "winner": winner,
                **metrics(gold[~mask], pooled[~mask]),
            }
        )
    save(OUT / "nested.json", {"folds": chosen, "pooled": metrics(gold, pooled)})
    return pooled


def freeze(state, meta, leader, winner):
    cfg = state["configs"][winner]
    cfg = dict(
        cfg,
        version="6C",
        method=winner,
        formal_leader=leader,
        selection=RULE,
        seed=SEED,
        top_k=False,
        checkpoints={
            m: {
                k: v
                for k, v in meta[m].items()
                if k
                in (
                    "model",
                    "revision",
                    "max_length",
                    "archive",
                    "checkpoint",
                    "weights_crc32",
                    "environment",
                    "config_sha256",
                )
            }
            for m in cfg["models"]
        },
        encoder="free, max_span 10, best if nonempty and margin >= threshold else NONE",
        qwen="greedy checked target_price" if Q in cfg["models"] else None,
        candidates="NONE and all distinct nonempty bests including checked Qwen"
        if cfg["rule"] == "selector"
        else "exact answers including NONE",
        tie="strict majority else fallback"
        if cfg["rule"] == "majority"
        else "first maximum in insertion order",
        calibration=None,
        dependencies={
            p: version(p)
            for p in (
                "numpy",
                "pandas",
                "scikit-learn",
                "joblib",
                "catboost",
                "tokenizers",
                "transformers",
                "torch",
            )
        },
        python=platform.python_version(),
    )
    if cfg["rule"] == "selector":
        joblib.dump(state["estimators"][winner][0], OUT / "ensemble.joblib")
    else:
        cfg["features"] = [
            "best",
            "best_score",
            "null_score",
            "margin",
            "best_tokens for NER",
            "Stage 5 checked CSV for Qwen if present",
        ]
    return cfg


def prepare(gold, split, meta):
    x, raw, rows, historical = load_split(gold, split, meta)
    print("Verified", split, flush=True)
    spans = stream_features(x, split, meta)
    return x, raw, rows, historical, spans


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True)
    save(OUT / "protocol.json", RULE)
    h, v, folds, hashes = splits()
    meta = metadata(hashes)
    x, _, rows, hist, spans = prepare(h, "holdout", meta)
    oof, prob, cv, configs = cross_validate(x, h, folds, spans)
    leader, winner, intervals = choose(cv, configs, h, oof)
    print("Leader / recommendation", leader, winner, flush=True)
    state = fit(x, h, folds.fold.to_numpy(), spans[0])
    if not answers(x, state["ts"]["exact"]).equals(hist):
        raise ValueError("Full refit disagrees with historical encoder decisions")
    save(OUT / "refit_config.json", state["configs"])
    cfg = freeze(state, meta, leader, winner)
    cfg["diagnostic_leader"] = cv.macro.idxmax()
    save(OUT / "selected_config.json", cfg)
    oof["nested"] = nested(x, h, folds, oof)
    z, raw, individual, tuned, val_spans = prepare(v, "val", meta)
    val, proba = infer(state, z, val_spans)
    validation = Result(
        v, z, pd.DataFrame(val), pd.DataFrame(proba), val_spans[1], tuned, individual
    )
    check_reload(cfg, v, raw, validation.predictions)
    holdout = Result(h, x, oof, prob, spans[1], hist, rows)
    evaluate(holdout, validation, meta, cv, cfg, intervals, hashes)


if __name__ == "__main__":
    run()
