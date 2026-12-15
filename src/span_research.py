"""Stage 6B on CPU. Freeze on holdout before reading validation predictions."""

from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .ensemble import ENCODERS, SEED, folds, read_csv
from .ensemble_audit import save
from .ensemble_diagnostics import tables
from .ner_training import splits
from .span_artifacts import sha256
from .span_diagnostics import diagnostics
from .span_fusion import PRIMARY, load_split
from .span_selection import fit, predict, subset


def verify_folds(gold, path):
    original = read_csv(path)
    outer = folds(gold)
    if not (
        original.chat_id.equals(gold.chat_id)
        and np.array_equal(original.fold.astype(int), outer)
    ):
        raise ValueError("Stage 6A outer split mismatch")
    for i in range(5):
        train = outer != i
        inner = original[f"inner_{i}"]
        if inner[~train].ne("").any() or not np.array_equal(
            inner[train].astype(float), folds(gold[train], 3)
        ):
            raise ValueError("Stage 6A inner split mismatch")
    return outer


def parameters(state):
    return {
        v: {k: params[k] for k in ("exact", "limited")}
        for v, params in state["variants"].items()
    }


def cross_validate(gold, data, models, outer):
    predictions, metrics, settings = [], [], []
    confidence = {v: [] for v in PRIMARY}
    for i in range(5):
        train = np.flatnonzero(outer != i)
        held = np.flatnonzero(outer == i)
        state = fit(
            gold.iloc[train].reset_index(drop=True), subset(data, train), models
        )
        pred, conf = predict(state, subset(data, held))
        settings.append(parameters(state))
        predictions.append(pd.DataFrame(pred, index=held))
        metrics.append(tables(gold.iloc[held], pred).assign(fold=i))
        for variant, d in conf.items():
            confidence[variant].append(d.assign(chat=held[d.chat]))
    oof = pd.concat(predictions).sort_index()
    if not oof.index.equals(pd.RangeIndex(len(gold))) or oof.isna().any().any():
        raise ValueError("Incomplete outer predictions")
    combined = {
        v: pd.concat(parts, ignore_index=True) for v, parts in confidence.items()
    }
    return (
        {k: col.to_numpy() for k, col in oof.items()},
        combined,
        pd.concat(metrics),
        settings,
    )


def select(cv):
    """Prespecified family, same complexity penalty as Stage 6A."""
    adjusted = cv.macro - 0.25 * cv.fold_std
    simple = [
        v + "_" + rule
        for v in PRIMARY
        for rule in (
            "majority_exact",
            "majority_limited",
            "majority_zero",
            "soft_all_T1",
            "soft_all_T2",
            "support_all_1",
            "support_all_2",
            "support_all_3",
            "rrf_all",
        )
    ]
    learned = [m for m in adjusted.index if "_lr_" in m]
    a, b = adjusted.loc[simple].idxmax(), adjusted.loc[learned].idxmax()
    return b if adjusted[b] > adjusted[a] + 0.002 else a


def report(root, folder, split, gold, data, models, pred, confidence):
    previous = diagnostics(root, folder, split, gold, data, models, pred, confidence)
    frame = pd.DataFrame(pred).assign(chat_id=gold.chat_id)
    frame.to_csv(folder / f"{split}_predictions.csv", index=False)
    return tables(gold, {**pred, **previous})


def predict_selected(bundle, data):
    """Use only trusted local bundles. Data is the first result of load_split()."""
    frozen = joblib.load(bundle)
    return predict(frozen["state"], data)[0][frozen["selected"]]


def run(root=Path("."), inputs=None, run_name="four"):
    root = Path(root)
    base = root / "artifacts"
    if inputs is None:
        inputs = {m: base / "span_inference/full" / m for m in ENCODERS}
    if Path(run_name).name != run_name or run_name in ("", ".."):
        raise ValueError("Expected a new run name")
    folder = base / "span_ensemble" / run_name
    frames, _ = splits(root / "data")
    gold = frames["holdout"].reset_index(drop=True)
    path = base / "ensemble/folds.csv"
    outer = verify_folds(gold, path)
    with threadpool_limits(limits=1):
        data, manifests = load_split(inputs, gold.drop(columns="target"), "holdout")
        models = tuple(manifests)
        folder.mkdir(parents=True, exist_ok=False)
        oof, confidence, metrics, settings = cross_validate(gold, data, models, outer)
        cv = report(root, folder, "holdout", gold, data, models, oof, confidence)
        cv = cv.join(
            metrics.groupby(level=0).macro.agg(fold_mean="mean", fold_std="std")
        )
        selected = select(cv)
        metrics.to_csv(folder / "fold_metrics.csv")
        cv.to_csv(folder / "cv_results.csv")
        state = fit(gold, data, models)
        save(
            folder / "frozen.json",
            {
                "selected": selected,
                "models": models,
                "seed": SEED,
                "folds_sha256": sha256(path),
                "outer": settings,
                "refit": parameters(state),
                "holdout": manifests,
                "versions": {
                    p: version(p)
                    for p in ("numpy", "pandas", "scikit-learn", "scipy", "joblib")
                },
                "source": {p.name: sha256(p) for p in (root / "src").glob("*.py")},
            },
        )
        bundle = folder / "ensemble.joblib"
        joblib.dump({"state": state, "selected": selected}, bundle, compress=3)
        print("Frozen from holdout", selected, cv.at[selected, "macro"], flush=True)
        del data, confidence
        val = frames["val"].reset_index(drop=True)
        data, meta = load_split(
            inputs, val.drop(columns="target"), "val", expected=manifests
        )
        pred, confidence = predict(state, data)
        if not np.array_equal(pred[selected], predict_selected(bundle, data)):
            raise ValueError("Selected policy changed on reload")
        validation = report(root, folder, "val", val, data, models, pred, confidence)
        validation.to_csv(folder / "validation.csv")
        save(folder / "val_manifest.json", meta)
    return folder
