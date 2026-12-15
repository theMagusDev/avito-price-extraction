"""Run from repository root with python -m src.ensemble_research."""

import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .answer_selection import (
    ALPHAS,
    CAT_PARAMS,
    GRID,
    VARIANTS,
    apply_models,
    fit_models,
)
from .calibration import calibration_report
from .data import VERTICALS
from .ensemble import (
    ENCODERS,
    EXTENDED,
    SEED,
    decisions,
    folds,
    load_ensemble,
    predict,
    save_ensemble,
)
from .ensemble_audit import audit, digest, files, save, sources
from .ensemble_diagnostics import (
    alignment,
    bootstrap,
    complementarity,
    confidence_groups,
    errors,
    pool_stats,
    tables,
    transitions,
)

# Fixed before validation. Avoid cherry-picking exploratory ablations.
SIMPLE = [
    "majority_qa",
    "majority_trio",
    "majority_all",
    "plurality",
    "vote_zero",
    "vote_shrink0.5",
    "vote_inner",
    "answer_vote",
    "weighted_inner",
]
LEARNED = ["calibrated", "final", "joint", "two_stage", "regularized", "cat"]
ABLATIONS = [
    "agree",
    "raw",
    "calibrated",
    "length",
    "final",
    "best",
    "joint",
    "two_stage",
]


def select(cv):
    """Penalize dispersion and require 0.002 gain to add a learned layer."""
    adjusted = cv.macro - 0.25 * cv.fold_std
    simple = adjusted.loc[SIMPLE].idxmax()
    learned = adjusted.loc[LEARNED].idxmax()
    return learned if adjusted[learned] > adjusted[simple] + 0.002 else simple


def configuration(state):
    return {k: state[k] for k in ("models", "thresholds", "voting", "decision")}


def cross_validate(gold, x, models, folder):
    ids = folds(gold)
    split = gold[["chat_id"]].assign(fold=ids)
    results = []
    preds = []
    confidence = []
    candidates = []
    configs = []
    for i in range(5):
        fit, hold = ids != i, ids == i
        print(f"Outer fold {i + 1}/5", flush=True)
        state, inner = fit_models(
            x[fit].reset_index(drop=True), gold[fit].reset_index(drop=True), models
        )
        split.loc[fit, f"inner_{i}"] = inner
        configs.append(configuration(state))
        pred, probs, d = apply_models(state, x[hold].reset_index(drop=True))
        idx = np.flatnonzero(hold)
        preds.append(pd.DataFrame(pred, index=idx))
        confidence.append(pd.DataFrame(probs, index=idx))
        candidates.append(d.assign(chat=idx[d.chat]))
        results.append(tables(gold[hold], pred).assign(fold=i))
    split.to_csv(folder / "folds.csv", index=False)
    save(folder / "fold_config.json", configs)
    metrics = pd.concat(results)
    metrics.to_csv(folder / "fold_metrics.csv")
    oof = {k: v.to_numpy() for k, v in pd.concat(preds).sort_index().items()}
    probs = {k: v.to_numpy() for k, v in pd.concat(confidence).sort_index().items()}
    cv = tables(gold, oof).join(
        metrics.groupby(level=0).macro.agg(fold_mean="mean", fold_std="std")
    )
    cv.to_csv(folder / "cv_results.csv")
    return cv, oof, probs, pd.concat(candidates, ignore_index=True), configs


def diagnostics(
    root, folder, split, gold, x, models, pred, prob, d, single, selected, best_policy
):
    output = folder / "predictions" / split
    private = folder / "private_error_analysis" / split
    for path in (output, private):
        path.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(pred).assign(chat_id=gold.chat_id).to_csv(
        output / "methods.csv", index=False
    )
    gold[["chat_id"]].assign(target_price=pred[selected]).to_csv(
        output / "selected.csv", index=False
    )
    d["chat_id"] = gold.chat_id.to_numpy()[d.chat]
    d["is_correct"] = gold.target.to_numpy()[d.chat] == d.text
    d.to_csv(private / "candidates.csv", index=False)
    final = pd.DataFrame({m: pred[m + "_exact"] for m in models})
    status = alignment(gold, root / "artifacts/neural/vk-base/best_checkpoint")
    summary = complementarity(gold, final, x)
    summary.update(calibration_report(x, gold, prob))
    summary.update(errors(gold, x, pred, final, selected, private, status))
    summary["bootstrap_results"] = bootstrap(gold, pred, single, selected, best_policy)
    summary["confidence_groups"] = confidence_groups(gold, final, x)
    return summary, pool_stats(gold, final, x)


def threshold_report(cv, val, oof, pred, configs, state, hold, gold):
    rows = []
    for policy, ts in state["thresholds"].items():
        for m, t in ts.items():
            key = m + "_" + policy
            levels = [c["thresholds"][policy][m] for c in configs]
            row = {
                "method": key,
                "model": m,
                "policy": policy,
                "threshold": t,
                "fold_std": np.std(levels, ddof=1),
                "levels": levels,
                "oof": cv.at[key, "macro"],
                "validation": val.at[key, "macro"],
            }
            for stage, y, p in (("oof", hold, oof), ("val", gold, pred)):
                row.update(
                    {
                        stage + "_" + k: v
                        for k, v in transitions(y, p[m + "_zero"], p[key]).items()
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows).fillna(0)


def run(root=Path("."), ner=None, qwen=None):
    with threadpool_limits(limits=1):
        return experiment(Path(root), ner, qwen)


def experiment(root, ner, qwen):
    paths = sources(root, ner, qwen)
    models = ENCODERS if qwen is None else EXTENDED
    folder = root / "artifacts" / ("ensemble" if qwen is None else "ensemble_extended")
    (folder / "models").mkdir(parents=True, exist_ok=True)
    frames, provenance, results, oracle = audit(root, paths)
    save(folder / "individual_metrics.json", results)
    save(folder / "oracle_metrics.json", oracle)
    save(
        folder / "environment.json",
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "versions": {
                n: version(n)
                for n in (
                    "scikit-learn",
                    "numpy",
                    "pandas",
                    "catboost",
                    "scipy",
                    "joblib",
                    "transformers",
                    "tokenizers",
                    "threadpoolctl",
                )
            },
        },
    )
    save(
        folder / "config.json",
        {
            "models": models,
            "seed": SEED,
            "outer": 5,
            "inner": 3,
            "alphas": ALPHAS,
            "limited": GRID,
            "variants": VARIANTS,
            "cat": CAT_PARAMS,
            "simple": SIMPLE,
            "learned": LEARNED,
            "selection": "max pooled F1 - 0.25 sample fold SD, require >0.002 gain for learned",
            "features": "s support, r raw, c calibrated, l lengths, t text. See src.answer_selection.design",
            "missing": "empty best => unavailable, -inf => 0 with empty flag, unsupported confidence => 0 with flag",
            "ties": "first supporting model in configured order for plurality, first candidate for LR, NONE first in C",
            "calibration": "LR alpha=10 (Platt 0.1), temperature positive, 10 equal-width bins",
            "selector": "LR alpha=10, chat weight 1, emphasis x3, see variants",
            "bootstrap": "10000 paired within vertical. Percentile intervals conditional on predictions.",
        },
    )
    hold, x = frames["holdout"]
    cv, oof, probs, d, configs = cross_validate(hold, x, models, folder)
    selected = select(cv)
    single = cv.loc[[m + "_exact" for m in models]].macro.idxmax()
    best_policy = cv.loc[
        cv.index.str.startswith(tuple(m + "_" for m in models))
    ].macro.idxmax()
    provenance["folds_sha256"] = digest(folder / "folds.csv")
    provenance["source_sha256"] = {
        p.name: digest(p) for p in (root / "src").glob("*.py")
    }
    save(folder / "provenance.json", provenance)
    print("Frozen from holdout:", selected, cv.at[selected, "macro"], flush=True)
    state, _ = fit_models(x, hold, models)
    save(
        folder / "selected_config.json",
        dict(
            method=selected,
            single=single,
            best_policy=best_policy,
            **configuration(state),
        ),
    )
    bundle = folder / "models/ensemble.joblib"
    save_ensemble(bundle, selected, state)
    save(
        folder / "models/features.json",
        {
            "selectors": {
                k: list(v.feature_names_) if k == "cat" else list(v.feature_names_in_)
                for k, v in state["selectors"].items()
            },
            "gate": list(state["gate"].feature_names_in_),
            "calibration": {
                "/".join(k): v if isinstance(v, float) else list(v.feature_names_in_)
                for k, v in state["calibration"].items()
            },
        },
    )
    gold, val_x = frames["val"]
    pred, val_probs, val_d = apply_models(state, val_x)
    loaded = load_ensemble(bundle)
    replay = apply_models(loaded["state"], val_x)[0]
    if any(not np.array_equal(replay[m], p) for m, p in pred.items()):
        raise ValueError("Reload changed research predictions")
    if selected == "weighted_inner":
        loaded = load_ensemble(folder / "selected_config.json")
    restored = predict(loaded, gold.drop(columns="target"), files(paths, "val"))
    if not np.array_equal(
        pred[selected], restored.target_price
    ) or not restored.chat_id.equals(gold.chat_id):
        raise ValueError("Inference API changed decisions")
    val = tables(gold, pred)
    val.to_csv(folder / "validation.csv")
    threshold_report(cv, val, oof, pred, configs, state, hold, gold).to_csv(
        folder / "threshold_analysis.csv", index=False
    )
    ab = cv.loc[ABLATIONS].copy()
    cols = ["macro", *VERTICALS, "miss", "wrong", "extra"]
    ab = ab.join(ab[cols].diff().add_prefix("delta_"))
    ab["features"] = [
        len(state["selectors"][m].feature_names_in_)
        if m != "two_stage"
        else len(state["gate"].feature_names_in_)
        + len(state["selectors"]["price"].feature_names_in_)
        for m in ab.index
    ]
    ab.to_csv(folder / "ablation_results.csv")
    historical = decisions(x, state["thresholds"]["exact"], models)
    outputs = {
        k: [pd.DataFrame(rows).assign(split="historical_holdout")]
        for k, rows in complementarity(hold, historical, x).items()
    }
    pools = {}
    for split, frame, features, p, q, design in [
        ("holdout_oof", hold, x, oof, probs, d),
        ("validation", gold, val_x, pred, val_probs, val_d),
    ]:
        print("Diagnostics", split, flush=True)
        stats, pools[split] = diagnostics(
            root,
            folder,
            split,
            frame,
            features,
            models,
            p,
            q,
            design,
            single,
            selected,
            best_policy,
        )
        for key, rows in stats.items():
            outputs.setdefault(key, []).append(pd.DataFrame(rows).assign(split=split))
    for key, parts in outputs.items():
        pd.concat(parts).to_csv(folder / (key + ".csv"), index=False)
    save(folder / "candidate_pool_metrics.json", pools)
    print("Reload verified", selected, val.at[selected, "macro"])
    return folder


if __name__ == "__main__":
    run()
