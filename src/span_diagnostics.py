"""Post-selection diagnostics. Historical data never enter features or fitting."""

import numpy as np
import pandas as pd

from .candidates import candidates
from .data import VERTICALS
from .ensemble import ENCODERS, NONE, QA, aligned, read_csv
from .ensemble_audit import files, sources
from .span_decoder import KS


def reference(root, gold, split):
    name = {"holdout": "holdout_oof", "val": "validation"}[split]
    folder = root / "artifacts/ensemble/predictions" / name
    old = aligned(gold, read_csv(folder / "methods.csv"))
    best, margin = {}, {}
    for m, path in files(sources(root), split).items():
        raw = aligned(gold, read_csv(path))
        best[m] = raw.best
        margin[m] = raw.margin.astype(float)
    final = old[[m + "_exact" for m in ENCODERS]]
    y = gold.target.to_numpy()
    masks = {
        "all": np.ones(len(gold), bool),
        "positive": y != NONE,
        "disagreement": final.nunique(axis=1).gt(1).to_numpy(),
        "long": gold.messages.map(
            lambda ms: sum(len(m["text"]) for m in ms) > 500
        ).to_numpy(),
        "competing": gold.messages.map(
            lambda ms: len({c.text for c in candidates(ms)}) > 1
        ).to_numpy(),
        "common_error": (final.to_numpy() != y[:, None]).all(axis=1),
        **{v: gold.vertical.eq(v).to_numpy() for v in VERTICALS},
    }
    return masks, pd.DataFrame(best), pd.DataFrame(margin), old


def oracle(gold, data, models, masks, best):
    """With NONE available, emit exactly reachable positives and abstain elsewhere."""
    y = gold.target.to_numpy()
    positive = y != NONE
    vert = gold.vertical.to_numpy()[:, None] == np.array(VERTICALS)
    pool = positive & (best.to_numpy() == y[:, None]).any(axis=1)
    rows = []

    def record(variant, group, k, hit, previous, first):
        for section, mask in masks.items():
            selected = positive & mask
            n = selected.sum()
            tp = selected & hit
            totals = vert[selected].sum(0)
            covered = vert[tp].sum(0)
            f1 = 2 * covered / np.maximum(1, covered + totals)
            rows.append(
                {
                    "variant": variant,
                    "group": group,
                    "k": k,
                    "section": section,
                    "chats": mask.sum(),
                    "positives": n,
                    "hits": tp.sum(),
                    "coverage": tp.sum() / n if n else np.nan,
                    "new_vs_previous": (tp & ~previous).sum(),
                    "new_vs_k1": (tp & ~first).sum(),
                    "new_vs_pool_c": (tp & ~pool).sum(),
                    "lost_vs_pool_c": (selected & pool & ~hit).sum(),
                    "macro_ceiling": f1.mean() if section not in VERTICALS else np.nan,
                    "vertical_ceiling": f1[VERTICALS.index(section)]
                    if section in VERTICALS
                    else np.nan,
                }
            )

    record("stage6a", "pool_c", 1, pool, pool, pool)
    groups = {m: (m,) for m in models}
    if set(QA) <= set(models):
        groups["qa"] = QA
    if set(models) == set(ENCODERS):
        groups["four"] = ENCODERS
    for variant, (x, _) in data.items():
        ranks = {
            m: np.array(
                [
                    a.index(t) + 1 if t in a else np.inf
                    for t, a in zip(y, x[m + "_top"], strict=True)
                ]
            )
            for m in models
        }
        for group, members in groups.items():
            rank = np.minimum.reduce([ranks[m] for m in members])
            previous = rank <= 1
            for k in KS:
                hit = rank <= k
                record(variant, group, k, hit, previous, rank <= 1)
                previous = hit
    return pd.DataFrame(rows)


def repetitions(gold, data, models):
    rows = []
    baseline = data["max"][0]
    y = gold.target.to_numpy()
    for m in models:
        old = baseline[m + "_best"].to_numpy()
        for variant, (x, _) in data.items():
            new = x[m + "_best"].to_numpy()
            counts = x[m + "_count"].to_numpy()
            for group, mask in {
                "all": counts >= 0,
                "single": counts == 1,
                "repeated": counts > 1,
                "changed": old != new,
            }.items():
                positive = mask & (y != NONE)
                rows.append(
                    {
                        "model": m,
                        "variant": variant,
                        "group": group,
                        "n": mask.sum(),
                        "repeated": (mask & (counts > 1)).sum(),
                        "more_pairs": (
                            mask & (counts > baseline[m + "_count"].to_numpy())
                        ).sum(),
                        "mean_bonus": x.loc[mask, m + "_bonus"].mean(),
                        "changed": (mask & (old != new)).sum(),
                        "fixed_positive": (positive & (old != y) & (new == y)).sum(),
                        "lost_positive": (positive & (old == y) & (new != y)).sum(),
                        "extra_at_zero": (
                            mask & (y == NONE) & (x[m + "_margin"].to_numpy() >= 0)
                        ).sum(),
                    }
                )
    return pd.DataFrame(rows)


def gap_report(gold, data, models):
    """Condition choice accuracy on gold being one of two competing strings."""
    rows = []
    y = gold.target.to_numpy()
    for variant, (x, _) in data.items():
        for m in models:
            gap = x[m + "_gap"].to_numpy()
            first = x[m + "_best"].to_numpy()
            p = x[m + "_p_best"].to_numpy()
            second = np.array([a[1] if len(a) > 1 else "" for a in x[m + "_top"]])
            correct = first == y
            competing = (correct | (second == y)) & (second != "")
            for name, mask in {
                "empty": first == "",
                "single": (first != "") & np.isnan(gap),
                "close": gap < 0.5,
                "middle": (gap >= 0.5) & (gap < 2),
                "wide": gap >= 2,
            }.items():
                if not mask.any():
                    continue
                eligible = mask & competing
                rows.append(
                    {
                        "variant": variant,
                        "model": m,
                        "gap_bin": name,
                        "n": mask.sum(),
                        "mean_p_best": p[mask].mean(),
                        "best_exact": correct[mask].mean(),
                        "best_brier": ((p[mask] - correct[mask]) ** 2).mean(),
                        "gold_in_two": eligible.sum(),
                        "top1_given_two": correct[eligible].mean()
                        if eligible.any()
                        else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def confidence_report(gold, confidence, masks):
    y = gold.target.to_numpy()
    results = []
    for variant, d in confidence.items():
        d = d.reset_index(drop=True)
        chat = d.chat.to_numpy()
        exact = d.text.to_numpy() == y[chat]
        counts = np.bincount(chat)
        reachable = np.bincount(chat, weights=exact) > 0
        for method in d.columns.difference(["text", "chat"]):
            p = d[method].to_numpy()
            win = d.groupby("chat")[method].idxmax().to_numpy()
            brier = np.bincount(chat, weights=(p - exact) ** 2) / counts
            nll = (
                np.bincount(
                    chat, weights=-np.log(np.where(exact, p, 1 - p).clip(1e-15))
                )
                / counts
            )
            correct = exact[win]
            answer = d.text.to_numpy()[win]
            for section, mask in masks.items():
                if not mask.any():
                    continue
                eligible = mask & reachable & (y != NONE)
                results.append(
                    {
                        "variant": variant,
                        "method": method,
                        "section": section,
                        "chats": mask.sum(),
                        "candidate_brier": brier[mask].mean(),
                        "candidate_nll": nll[mask].mean(),
                        "winner_brier": ((p[win] - correct) ** 2)[mask].mean(),
                        "winner_exact": correct[mask].mean(),
                        "reachable_positive": eligible.sum(),
                        "choice_accuracy": correct[eligible].mean()
                        if eligible.any()
                        else np.nan,
                        "wrong_price": (eligible & ~correct & (answer != NONE)).sum(),
                        "miss": (eligible & (answer == NONE)).sum(),
                    }
                )
    return pd.DataFrame(results)


def diagnostics(root, folder, split, gold, data, models, pred, confidence):
    masks, best, margin, old = reference(root, gold, split)
    checks = []
    x = data["max"][0]
    for m in models:
        same = x[m + "_best"].eq(best[m])
        finite = np.isfinite(margin[m]) & np.isfinite(x[m + "_margin"])
        diff = (margin.loc[finite, m] - x.loc[finite, m + "_margin"]).abs()
        checks.append(
            {
                "model": m,
                "n": len(gold),
                "best_changed": (~same).sum(),
                "zero_changed": (pred["max_" + m + "_zero"] != old[m + "_zero"]).sum(),
                "max_abs_margin_delta": diff.max(),
                "median_abs_margin_delta": diff.median(),
            }
        )
    reports = {
        "oracle": oracle(gold, data, models, masks, best),
        "confidence": confidence_report(gold, confidence, masks),
        "gap": gap_report(gold, data, models),
        "repetitions": repetitions(gold, data, models),
        "legacy": pd.DataFrame(checks),
    }
    for name, report in reports.items():
        report.to_csv(folder / f"{split}_{name}.csv", index=False)
    return {
        "stage6a_" + k: old[k].to_numpy()
        for k in ("weighted_inner", "majority_all", "mts_limited")
    }
