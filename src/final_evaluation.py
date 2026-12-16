"""Gold-dependent comparisons and private outputs after the holdout freeze."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import VERTICALS
from .ensemble import voting
from .ensemble_audit import digest, save
from .ensemble_diagnostics import (
    error_labels,
    metrics,
    paired_bootstrap,
    tables,
    transitions,
)
from .final_ensemble import LONG, SHORT, Q, load_final_ensemble, predict_final
from .final_inputs import FOLDS, OUT, availability
from .final_spans import coverage


def difference(gold, a, b):
    y = gold.target.to_numpy()
    return dict(
        agreement=np.mean(a == b),
        fixed=sum((a != y) & (b == y)),
        broken=sum((a == y) & (b != y)),
        **transitions(gold, a, b),
    )


def context(gold, pred, split, meta):
    rows = []
    for a, b, (long, short_ok, long_ok) in availability(gold, meta):
        p, q = pred[a].to_numpy(), pred[b].to_numpy()
        adaptive = np.where(long, q, p)
        for group, mask in [
            ("all", np.ones(len(p), bool)),
            ("long", long),
            ("fits", ~long),
            ("shared_gold", short_ok & long_ok),
            ("new_gold", long_ok & ~short_ok),
            ("services", gold.vertical.eq("Services").to_numpy()),
        ]:
            if not mask.any():
                continue
            for m, values in [(a, p), (b, q), ("adaptive", adaptive)]:
                rows.append(
                    dict(
                        split=split,
                        family=a[:-4],
                        model=m,
                        group=group,
                        available512=sum(short_ok & mask),
                        available1024=sum(long_ok & mask),
                        **metrics(gold[mask], values[mask]),
                        **difference(gold[mask], p[mask], values[mask]),
                    )
                )
    return rows


def history(gold, frame, split):
    results = []
    for label, group in [("512", SHORT), ("1024", LONG)]:
        for q in (False, True):
            keys = [*group, Q] if q else list(group)
            results.append(
                dict(
                    split=split,
                    context=label,
                    qwen=q,
                    **metrics(gold, voting(frame[keys], fallback=group[0])),
                )
            )
    return results


def comparisons(cv, cfg):
    simple = cv[cv.eligible & cv.index.str.contains("_")].macro.idxmax()
    learned = cv.loc[["lr", "cat", "mlp"]].macro.idxmax()
    pairs = [
        *zip(SHORT, LONG, strict=True),
        ("512_zero", "1024_zero"),
        ("512q_zero", "1024q_zero"),
        ("1024_limited", "1024q_limited"),
        (simple, learned),
        ("standard512_lr", "span_lr"),
        ("standard512_cat", "span_cat"),
        ("rrf", "rrf_q"),
        ("1024q_limited", cfg["method"]),
    ]
    pairs.extend((k + "_zero", k + "q_zero") for k in ["512", "1024", "mix"])
    pairs.extend(("1024_zero", k) for k in cv.index if k.startswith("gate_"))
    pairs.extend(("1024q_limited", k) for k in cv.index if k.startswith("drop_"))
    pairs.extend((k + "_no_conf", k) for k in ("lr", "cat", "mlp"))
    pairs.extend(
        [
            ("512_zero", "span_gate"),
            ("1024_zero", Q),
            (cfg["method"], "gate_weak"),
            (cfg["method"], "lr"),
            (cfg["method"], "all9"),
        ]
    )
    return list(dict.fromkeys((a, b) for a, b in pairs if a != b))


def diagnostics(gold, pred, prob, split, pairs, winner):
    errors = pd.DataFrame(
        {"chat_id": gold.chat_id, "vertical": gold.vertical, "target": gold.target}
    )
    changes = []
    for a, b in pairs:
        for v in ["all", *VERTICALS]:
            idx = (
                np.ones(len(gold), bool)
                if v == "all"
                else gold.vertical.eq(v).to_numpy()
            )
            changes.append(
                dict(
                    split=split,
                    reference=a,
                    method=b,
                    vertical=v,
                    **difference(
                        gold[idx], pred[a].to_numpy()[idx], pred[b].to_numpy()[idx]
                    ),
                )
            )
    correct = pred[Q].eq(gold.target)
    cal = []
    for k, p in prob.items():
        cal.append(
            dict(
                split=split,
                method=k,
                brier=np.mean((correct.astype(float) - p) ** 2),
                **metrics(gold, pred["gate_" + k]),
            )
        )
    for k in (winner, "1024_zero", "1024q_zero", Q, "gate_correct", "span_gate"):
        errors[k] = error_labels(gold.target.to_numpy(), pred[k].to_numpy())
    errors["q_unique_vs_1024"] = correct & ~pred[list(LONG)].eq(
        gold.target, axis=0
    ).any(axis=1)
    return changes, cal, errors


def check_reload(cfg, v, raw, pred):
    reloaded = load_final_ensemble(OUT)
    model_inputs = {
        m: raw[m].iloc[::-1].drop(columns="target", errors="ignore")
        for m in cfg["models"]
    }
    actual = predict_final(reloaded, v.drop(columns="target"), model_inputs)
    if (
        not actual.chat_id.equals(v.chat_id)
        or not actual.target_price.equals(pred[cfg["method"]])
        or metrics(v, actual.target_price) != metrics(v, pred[cfg["method"]])
    ):
        raise ValueError("Reload mismatch")


@dataclass
class Result:
    gold: pd.DataFrame
    inputs: pd.DataFrame
    predictions: pd.DataFrame
    confidence: pd.DataFrame
    span_rules: pd.DataFrame
    historical: pd.DataFrame
    individual: list


def evaluate(holdout, validation, meta, cv, cfg, intervals, hashes):
    tables(validation.gold, validation.predictions).to_csv(
        OUT / "validation_results.csv"
    )
    pairs = comparisons(cv, cfg)
    results = {
        "individual_metrics": holdout.individual + validation.individual,
        "context_comparison": [],
        "historical": [],
        "coverage": [],
        "calibration": [],
        "ablations": [],
        "bootstrap_results": [],
    }
    for split, result in [("holdout", holdout), ("val", validation)]:
        gold, pred = result.gold, result.predictions
        print("Diagnostics", split, flush=True)
        name = "holdout_oof" if split == "holdout" else "val"
        pred.assign(chat_id=gold.chat_id).to_csv(
            OUT / f"{name}_predictions.csv", index=False
        )
        results["historical"] += history(gold, result.historical, split)
        results["bootstrap_results"].extend(
            dict(split=split, **r)
            for r in paired_bootstrap(
                gold, {k: p.to_numpy() for k, p in pred.items()}, pairs
            )
        )
        cov, missing = coverage(gold, result.inputs, result.span_rules, split)
        results["coverage"] += cov
        changes, cal, errors = diagnostics(
            gold, pred, result.confidence, split, pairs, cfg["method"]
        )
        results["ablations"] += changes
        results["calibration"] += cal
        errors.join(missing).to_csv(OUT / f"{name}_errors.csv", index=False)
        results["context_comparison"] += context(gold, pred, split, meta)
    for name, records in results.items():
        pd.DataFrame(records).to_csv(OUT / f"{name}.csv", index=False)
    save(
        OUT / "manifest.json",
        {
            "splits": hashes,
            "folds": digest(FOLDS),
            "inputs": meta,
            "config": digest(OUT / "selected_config.json"),
            "reload_verified": True,
            "selection_intervals": intervals,
        },
    )
