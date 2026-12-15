"""Gold-free streaming fusion and compact candidate features for Stage 6B."""

from collections import Counter

import numpy as np
import pandas as pd
from scipy.special import softmax

from .ensemble import ENCODERS, NONE, QA
from .span_artifacts import read_stream
from .span_decoder import MODES

PRIMARY = ("max", "lse")


def distributions(records, variant, temperature):
    """Map full answer spaces onto their union. Column zero is NONE."""
    col = MODES.index(variant) + 1
    indices = {NONE: 0}
    local = {}
    for m, r in records.items():
        scores = [r["null_score"]]
        ids = [0]
        for item in r["full"]:
            ids.append(indices.setdefault(item[0], len(indices)))
            scores.append(item[col])
        local[m] = ids, softmax(np.asarray(scores, dtype=float) / temperature)
    probs = {}
    for m, (ids, p) in local.items():
        probs[m] = np.zeros(len(indices))
        probs[m][ids] = p
    return indices, probs


def rank_vote(variants, k, reciprocal=False):
    """Use natural answerability votes first, including all ties in NONE."""
    active = sum(v["margin"] is not None and v["margin"] >= 0 for v in variants)
    if 2 * active <= len(variants):
        return NONE
    support = Counter()
    for v in variants:
        for item in v["top"][:k]:
            support[item["text"]] += 1 / (1 + item["rank"]) if reciprocal else 1
    return max(support, key=support.get)


def candidates(variants, indices, mean):
    """One row per chat and exact string in the union of top-3 and NONE."""
    options = {NONE: []}
    votes = Counter()
    for v in variants:
        top = v["top"]
        votes[top[0]["text"] if top and v["margin"] >= 0 else NONE] += 1
        for item in top[:3]:
            options.setdefault(item["text"], []).append((v, item))
    for text, support in options.items():
        null = text == NONE
        models = variants if null else [v for v, _ in support]
        # A large gap favors the leader, not a runner-up that is also in top-3.
        gaps = [
            v["gap"] if a["rank"] == 1 else -v["gap"]
            for v, a in support
            if v["gap"] is not None
        ]
        margins = (
            [-v["margin"] for v in models if v["margin"] is not None]
            if null
            else [a["margin"] for _, a in support]
        )
        mass = sum(v["p_nonnull"] for v in models) / len(models)
        yield {
            "text": text,
            "none": int(null),
            "votes": votes[text],
            "first": sum(a["rank"] == 1 for _, a in support),
            "support": len(support),
            "gap": sum(gaps) / len(gaps) if gaps else 0,
            "missing_gap": int(not gaps),
            "margin": sum(margins) / len(margins) if margins else 0,
            "missing_margin": int(not margins),
            "entropy": sum(v["entropy"] for v in models) / len(models),
            "mass": 1 - mass if null else mass,
            "raw": mean[indices[text]],
        }


def summarize(records, variant):
    x = {}
    models = tuple(records)
    views = {m: r["variants"][variant] for m, r in records.items()}
    for m, v in views.items():
        x[m + "_top"] = tuple(a["text"] for a in v["top"])
        x[m + "_best"] = v["top"][0]["text"] if v["top"] else ""
        x[m + "_margin"] = v["margin"] if v["top"] else -np.inf
        x[m + "_count"] = v["best_count"]
        x[m + "_gap"] = v["gap"] if v["gap"] is not None else np.nan
        x[m + "_p_best"] = v["p_best"]
        x[m + "_bonus"] = (
            v["top"][0]["score"] - v["top"][0]["max_score"] if v["top"] else 0
        )
    if variant not in PRIMARY:
        return x, []
    groups = {"all": models}
    if set(QA) < set(models):
        groups["qa"] = QA
    for label, group in groups.items():
        subset = [views[m] for m in group]
        for k in (1, 2, 3):
            x[f"rule_support_{label}_{k}"] = rank_vote(subset, k)
        x[f"rule_rrf_{label}"] = rank_vote(subset, 10, True)
    for temp in (1, 2):
        indices, probs = distributions(records, variant, temp)
        texts = list(indices)
        for label, group in groups.items():
            mean = np.mean([probs[m] for m in group], axis=0)
            x[f"rule_soft_{label}_T{temp}"] = texts[mean.argmax()]
            if label == "all" and temp == 1:
                design = list(candidates(list(views.values()), indices, mean))
    return x, design


def collect(streams):
    rows = {v: [] for v in MODES}
    design = {v: [] for v in PRIMARY}
    for i, batch in enumerate(zip(*streams.values(), strict=True)):
        if len({r["chat_id"] for r in batch}) != 1:
            raise ValueError("Unaligned streams")
        records = dict(zip(streams, batch, strict=True))
        for variant in MODES:
            x, d = summarize(records, variant)
            rows[variant].append(x)
            if d:
                design[variant].extend({"chat": i, **a} for a in d)
    return {
        v: (pd.DataFrame(x), pd.DataFrame(design.get(v, []))) for v, x in rows.items()
    }


def load_split(inputs, chats, split, expected=None):
    """Inputs maps model keys to independent output folders, ordered canonically."""
    if not inputs or not set(inputs) <= set(ENCODERS):
        raise ValueError("Unknown or missing encoders")
    streams, manifests = {}, {}
    for model in ENCODERS:
        if model not in inputs:
            continue
        meta, streams[model] = read_stream(inputs[model], chats, model, split)
        if expected is not None and meta["provenance"] != expected[model]["provenance"]:
            raise ValueError("Different runs across splits")
        manifests[model] = meta
    return collect(streams), manifests
