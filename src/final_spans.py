"""Small Stage 6B follow-up. Qwen has one vote and no encoder distribution."""

import numpy as np
import pandas as pd

from .data import VERTICALS
from .ensemble import ENCODERS, NONE
from .ensemble_diagnostics import metrics
from .final_ensemble import SHORT, Q
from .final_inputs import ROOT
from .span_artifacts import read_stream
from .span_fusion import rank_vote


def stream_features(x, split, meta):
    streams = []
    for name, m in zip(ENCODERS, SHORT, strict=True):
        info, stream = read_stream(ROOT / "span_inference/full" / name, x, name, split)
        provenance = info["provenance"]["checkpoint"]
        if (
            provenance["tokenizer.json"] != meta[m]["tokenizer_sha256"]
            or meta[m].setdefault("span_checkpoint", provenance) != provenance
        ):
            raise ValueError("Inconsistent span provenance")
        meta[m][split + "_stream"] = info["sha256"]
        streams.append(stream)
    rows = []
    rules = []
    for i, batch in enumerate(zip(*streams, strict=True)):
        views = [r["variants"]["max"] for r in batch]
        q = x.at[i, Q + "_best"]
        single = {"margin": None, "top": []}
        if q:
            single = {"margin": 0, "top": [{"text": q, "rank": 1}]}
        rrf = rank_vote(views, 10, True)
        combined = rank_vote([*views, single], 10, True)
        record = {"rrf": rrf, "rrf_q": combined}
        options = {NONE: {}}
        for m, r, v in zip(SHORT, batch, views, strict=True):
            lse = {t: s for t, _, s, _ in r["full"]}
            for a in v["top"][:3]:
                row = options.setdefault(a["text"], {})
                row[m + "_rank"] = 1 / a["rank"]
                row[m + "_max"] = a["max_score"]
                row[m + "_lse"] = lse[a["text"]]
                row[m + "_count"] = a["count"]
                row["top_support"] = row.get("top_support", 0) + 1
        for text, features in options.items():
            for m, v in zip(SHORT, views, strict=True):
                features[m + "_entropy"] = v["entropy"]
                features[m + "_gap"] = v["gap"] or 0.0
                features[m + "_mass"] = v["p_nonnull"]
            rows.append(dict(chat=i, text=text, **features))
        for k in (1, 3, 5, 10):
            record[k] = {a["text"] for v in views for a in v["top"][:k]}
        record["uncertain"] = (
            sum(
                v["gap"] is None or v["gap"] < 1 or 0.2 < v["p_nonnull"] < 0.8
                for v in views
            )
            >= 2
        )
        rules.append(record)
    return pd.DataFrame(rows).fillna(0), pd.DataFrame(rules)


def coverage(gold, x, rules, split):
    y = gold.target.to_numpy()
    q = x[Q + "_best"].to_numpy()
    pos = y != NONE
    rows = []
    missed = {}
    for k in (1, 3, 5, 10):
        hit = np.array([t in opts for t, opts in zip(y, rules[k], strict=True)]) & pos
        new = ~hit & (y == q) & pos
        missed[f"missing_{k}"] = pos & ~hit
        missed[f"recovered_{k}"] = new
        for include in (False, True):
            available = hit | (include & new)
            oracle = metrics(gold, np.where(available, y, NONE))
            rows.append(
                dict(
                    split=split,
                    k=k,
                    qwen=include,
                    recall=available.sum() / pos.sum(),
                    oracle=oracle["macro"],
                    missing=sum(pos & ~available),
                    unique_q=sum(new) if include else 0,
                    **{
                        v: sum(new & gold.vertical.eq(v)) if include else 0
                        for v in VERTICALS
                    },
                )
            )
    return rows, pd.DataFrame(missed)


def subset(data, idx):
    extra, rules = data
    mapping = pd.Series(np.arange(len(idx)), index=idx)
    part = extra[extra.chat.isin(idx)].copy()
    part["chat"] = part.chat.map(mapping)
    return part, rules.iloc[idx].reset_index(drop=True)
