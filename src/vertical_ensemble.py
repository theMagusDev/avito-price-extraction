"""Stage 6D. CPU-only postprocessing of labelled Stage 6C research splits."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .answer_selection import thresholds
from .calibration import logistic
from .data import VERTICALS
from .ensemble import NONE, SEED, aligned, read_csv, voting
from .ensemble_diagnostics import counts, tables
from .final_ensemble import LONG, SHORT, Q, answers, features, load_final_ensemble
from .final_inputs import OUT as PREVIOUS
from .final_inputs import locations, metadata, read_file, splits
from .final_research import GRID, crossfit
from .final_selection import design, select, train_model

OUT = Path("artifacts/vertical_ensemble")
MODELS = (*LONG, Q)
BASE = "1024q_zero"
TAUS = (25, 100, 400)


def inputs(gold, split, meta):
    """Only raw free best / margins and checked generation. Ignore stored tuned votes."""
    if split not in ("holdout", "val"):
        raise ValueError(split)
    from .qa import encode
    from .span_inference import restore_tokenizer

    raw = {}
    for m in (*SHORT, *MODELS):
        suffix = "_predictions.csv" if m == Q else "_predictions_free.csv"
        raw[m] = read_csv(BytesIO(read_file(m, split + suffix)))
    x = features(gold.drop(columns="target"), raw)
    status = {}
    cache = {}
    for short, long in zip(SHORT, LONG, strict=True):
        key = meta[short]["tokenizer_sha256"]
        if key != meta[long]["tokenizer_sha256"]:
            raise ValueError("Tokenizer mismatch")
        if key not in cache:
            tok = restore_tokenizer(locations()[short][1] / "best_checkpoint")
            encoded = (
                encode(r.chat_id, r.vertical, r.messages, r.target, tok, 1024)
                for r in gold.itertuples()
            )
            cache[key] = [(len(e.ids) > 512, e.status) for e in encoded]
        x[short + "_long"], status[long] = zip(*cache[key], strict=True)
    return x, pd.DataFrame(status)


def reference(gold, split):
    file = {"holdout": "holdout_oof_predictions.csv", "val": "val_predictions.csv"}
    return aligned(gold, read_csv(PREVIOUS / file[split]))


def diagnostics(x, gold, status, split):
    cfg = load_final_ensemble("configs/selected_config.json")
    votes = answers(x, cfg["thresholds"])
    base = voting(votes, fallback=cfg["fallback"])
    old = reference(gold, split)
    if not np.array_equal(base, old[BASE]) or not votes.equals(old[list(MODELS)]):
        raise ValueError("Stage 6C mismatch")
    y = gold.target.to_numpy()
    q_only = (votes[Q] == y) & ~(votes[list(LONG)].to_numpy() == y[:, None]).any(1)
    best = x[[m + "_best" for m in MODELS]].to_numpy() == y[:, None]
    any_vote = (votes.to_numpy() == y[:, None]).any(1)
    weak = np.max(support(votes.to_numpy()), axis=1) < 3
    rows = []
    for name, p in {**dict(votes.items()), BASE: base}.items():
        p = np.asarray(p)
        hit = best.any(1) if name == BASE else best[:, MODELS.index(name)]
        available = hit & (y != NONE)
        offered = any_vote if name == BASE else p == y
        wrong = (y != NONE) & (p != NONE) & (p != y)
        nested = np.array([a in b or b in a for a, b in zip(p, y, strict=True)])
        for v in VERTICALS:
            mask = gold.vertical.eq(v).to_numpy()
            c = counts(y[mask], p[mask])
            rows.append(
                dict(
                    split=split,
                    model=name,
                    vertical=v,
                    **c,
                    negative=c["n"] - c["positive"],
                    rate=c["emitted"] / c["n"],
                    f1=2 * c["correct"] / max(1, c["emitted"] + c["positive"]),
                    best=sum(mask & available),
                    oracle=sum(mask & available) / max(1, c["positive"]),
                    rejected=sum(mask & available & (p == NONE)),
                    rejected_before_vote=sum(mask & available & ~offered),
                    absent_from_buyer=sum(mask & status[LONG[0]].eq("absent")),
                    lost_to_price=sum(mask & available & wrong),
                    boundary_proxy=sum(mask & wrong & nested),
                    truncated_vk=sum(mask & (p != y) & status[LONG[0]].eq("truncated")),
                    truncated_mts=sum(
                        mask & (p != y) & status[LONG[1]].eq("truncated")
                    ),
                    q_only=sum(mask & q_only),
                    q_only_price=sum(mask & q_only & (y != NONE)),
                    no_majority=sum(mask & weak),
                    unanimous_errors=sum(
                        mask & (p != y) & (votes.to_numpy() == p[:, None]).all(1)
                    ),
                )
            )
    return pd.DataFrame(rows)


def support(a, weights=None):
    same = a[:, :, None] == a[:, None, :]
    return same.sum(2) if weights is None else (same * np.asarray(weights)).sum(2)


def threshold_maps(x, gold):
    glob = thresholds(x, gold, LONG, GRID)
    result = {k: {} for k in ("limited", "local", *(f"tau{t}" for t in TAUS))}
    for v in VERTICALS:
        mask = x.vertical.eq(v)
        n = int(gold.target[mask].ne(NONE).sum())
        local = glob
        if min(n, mask.sum() - n) >= 10:
            local = thresholds(x[mask], gold[mask], LONG, GRID)
        result["limited"][v] = glob
        result["local"][v] = local
        for tau in TAUS:
            result[f"tau{tau}"][v] = {
                m: (n * local[m] + tau * glob[m]) / (n + tau)
                if local[m] != glob[m]
                else glob[m]
                for m in LONG
            }
    return result


def threshold_votes(x, mapping):
    return answers(
        x, {m: x.vertical.map({v: t[m] for v, t in mapping.items()}) for m in LONG}
    )


def majority(a, weights=(1, 1, 1, 1, 1), fallback=0):
    """Exact including NONE. On a tie or split without > 50%, take fallback."""
    scores = support(a, weights)
    winner = np.where(2 * scores.max(1) > sum(weights), scores.argmax(1), fallback)
    return a[np.arange(len(a)), winner]


WEIGHTS = {
    BASE: (1, 1, 1, 1, 1),
    "qa": (2, 2, 2, 1, 1),
    "ner": (1, 1, 1, 2, 1),
    "gen": (1, 1, 1, 1, 2),
}
FALLBACK = {BASE: 0, "gate_weak": 4, "mts": 1, "bio": 3}
GATES = ("encoders", "gate90", "gate50")


def alternative(x, cfg):
    """Replay the diagnostic gate from five unlabelled Stage 6C model outputs."""
    if "target" in x or not x.vertical.isin(cfg["gate"]).all():
        raise ValueError("Expected unlabelled chats with configured verticals")
    votes = answers(x, cfg["thresholds"])
    enc = votes[list(LONG)]
    base = voting(enc, fallback=LONG[0])
    weak = enc.eq(base, axis=0).sum(axis=1) <= 2
    trust = np.exp(x[Q + "_logp_generated"]) >= x.vertical.map(cfg["gate"]).fillna(2.0)
    return np.where(weak & trust & x[Q + "_contract_ok"].eq(1), votes[Q], base)


def fixed(x):
    """All options here are independent of fold labels."""
    votes = answers(x, dict.fromkeys((*SHORT, *LONG), 0.0))
    a = votes[list(MODELS)].to_numpy()
    out = {name: majority(a, w) for name, w in WEIGHTS.items()}
    out.update({name: majority(a, fallback=i) for name, i in FALLBACK.items()})
    enc = a[:, :4]
    weak = support(enc).max(1) <= 2
    out["encoders"] = majority(enc, (1,) * 4)
    checked = a[:, 4]
    if not np.array_equal(np.where(weak, checked, out["encoders"]), out["gate_weak"]):
        raise ValueError("Five-vote fallback differs from weak gate")
    conf = (
        np.exp(x[Q + "_logp_generated"].to_numpy()) * x[Q + "_contract_ok"].to_numpy()
    )
    for pct in (90, 50):
        out[f"gate{pct}"] = np.where(
            weak & (conf >= pct / 100), checked, out["encoders"]
        )
    out["binary_vote"] = voting(votes[list(MODELS)], "answerability", LONG[0])
    use_long = x[[m + "_long" for m in SHORT]].to_numpy()
    alt = a.copy()
    alt[:, :4] = np.where(use_long, enc, votes[list(SHORT)].to_numpy())
    out["adaptive"] = majority(alt)
    for i, short in enumerate(SHORT):
        swap = a.copy()
        swap[:, i] = votes[short]
        out[short] = majority(swap)
    return pd.DataFrame(out), support(a).max(1) < 3


def choose_rule(gold, options, names, disputes=None):
    """Pooled score of fixed rules. A switch pays a penalty in F1 units."""
    scores = tables(gold, options[list(names)])
    global_name = max(
        names, key=lambda k: scores.at[k, "macro"] - 0.001 * (k != names[0])
    )
    rule = {}
    for v in VERTICALS:
        mask = gold.vertical.eq(v)
        n = int(gold.target[mask].ne(NONE).sum())
        size = n if disputes is None else int(disputes[mask].sum())
        if min(size, n, mask.sum() - n) < 10:
            rule[v] = global_name
        else:
            rule[v] = max(
                names, key=lambda k: scores.at[k, v] - (k != global_name) * 1.0 / size
            )
    return global_name, rule


def interactions(frame, q=True):
    """Share slopes, allow small vertical deviations under the same L2 penalty."""
    signals = {
        "strength": frame.strength,
        "support": frame.support,
        "answer": frame.none.astype(float),
        "votes": frame.votes,
    }
    if q:
        signals["agreement"] = frame.checked_match.astype(float)
    return frame.assign(
        **{v + "_" + k: frame[v] * a for v in VERTICALS for k, a in signals.items()}
    )


def no_q_design(x, votes):
    # Remove Qwen before constructing pools, including candidate multiplicities.
    stripped = x.drop(columns=x.filter(regex=f"^{Q}_").columns)
    stripped[Q + "_best"] = ""
    stripped[Q + "_logp_generated"] = 0.0
    stripped_votes = votes.drop(columns=[Q]).assign(**{Q: NONE})
    frame = design(stripped, stripped_votes)
    return frame.drop(columns=["checked_match", *frame.filter(regex=f"^{Q}_").columns])


def answer_features(x):
    z = answers(x, dict.fromkeys(LONG, 0.0))
    f = pd.DataFrame({m: x[m + "_margin"].replace(-np.inf, -30.0) for m in LONG})
    f["price_votes"] = z.ne(NONE).sum(axis=1)
    f["q_price"] = z[Q].ne(NONE).astype(int)
    return f.assign(
        **{
            v + "_" + k: x.vertical.eq(v) * f[k]
            for v in VERTICALS
            for k in ("price_votes", "q_price")
        },
        **{v: x.vertical.eq(v) for v in VERTICALS},
    )


def fit(x, gold, inner):
    if not x.chat_id.equals(gold.chat_id) or not x.chat_id.is_unique or "target" in x:
        raise ValueError("Split unique, unlabelled chats before expanding candidates")
    options, disputed = fixed(x)
    # Fixed rules have identical predictions on every inner validation partition.
    weights, local_w = choose_rule(gold, options, list(WEIGHTS))
    _, fallback = choose_rule(gold, options, list(FALLBACK), disputed)
    _, gates = choose_rule(gold, options, GATES, disputed)
    _, context = choose_rule(gold, options, (BASE, *SHORT))
    cfg = {
        "thresholds": threshold_maps(x, gold),
        "weights": weights,
        "vertical_weights": local_w,
        "fallback": fallback,
        "confidence": gates,
        "context": context,
    }
    cf = crossfit(x, gold, inner)
    frame = design(x, cf)
    rich = interactions(frame)
    stripped = no_q_design(x, cf)
    none = rich[rich.none].drop(columns=["chat", "text"]).astype(float)
    positive = frame[~frame.none & frame.chat.isin(gold.index[gold.target.ne(NONE)])]
    estimators = {
        "lr": train_model("lr", frame, gold),
        "lr_v": train_model("lr", rich, gold),
        "lr_no_q": train_model("lr", stripped, gold),
        "lr_v_no_q": train_model("lr", interactions(stripped, False), gold),
        "ranker": train_model("lr", positive, gold),
        "binary": logistic(none, gold.target.ne(NONE)),
        "answer": logistic(answer_features(x), gold.target.ne(NONE)),
    }
    return cfg, estimators


def predict(x, cfg, models):
    if "target" in x or not x.vertical.isin(VERTICALS).all():
        raise ValueError("Expected unlabelled chats in known verticals")
    p, _ = fixed(x)
    p["weights"] = p[cfg["weights"]]
    for key in ("vertical_weights", "fallback", "confidence", "context"):
        p[key] = [p.at[i, cfg[key][v]] for i, v in enumerate(x.vertical)]
    for key, mapping in cfg["thresholds"].items():
        p[key] = voting(threshold_votes(x, mapping), fallback=LONG[0])
    final = threshold_votes(x, cfg["thresholds"]["limited"])
    frame = design(x, final)
    rich = interactions(frame)
    stripped = no_q_design(x, final)
    for key, df in [
        ("lr", frame),
        ("lr_v", rich),
        ("lr_no_q", stripped),
        ("lr_v_no_q", interactions(stripped, False)),
    ]:
        model, cols = models[key]
        p[key] = select(model, df, cols)
    positive = frame[~frame.none].reset_index(drop=True)
    ranked = np.full(len(x), NONE, dtype=object)
    if len(positive):
        model, cols = models["ranker"]
        ranked[positive.chat.unique()] = select(model, positive, cols)
    none = rich[rich.none].drop(columns=["chat", "text"]).astype(float)
    p["two_v"] = np.where(
        models["binary"].predict_proba(none)[:, 1] >= 0.5, ranked, NONE
    )
    # A4 swaps the decision to abstain, holding price order fixed by best support.
    best = x[[m + "_best" for m in MODELS]].to_numpy()
    n = np.where(best != "", support(best), 0)
    price = best[np.arange(len(x)), n.argmax(1)]
    accept = models["answer"].predict_proba(answer_features(x))[:, 1] >= 0.5
    p["answer"] = np.where(accept & (price != ""), price, NONE)
    return p


CANDIDATES = (
    "shrink",
    "weights",
    "vertical_weights",
    "gate_weak",
    "mts",
    "bio",
    "fallback",
    "confidence",
    "binary_vote",
    "answer",
    "lr_v",
    "two_v",
)


def evaluate(gold, p, fold):
    cv = tables(gold, p)
    by_fold = pd.concat(
        [
            tables(gold[fold == f], p[fold == f]).assign(fold=f)
            for f in sorted(set(fold))
        ]
    )
    grid = by_fold.reset_index().pivot(index="method", columns="fold", values="macro")
    cv["mean"] = grid.mean(axis=1)
    cv["sd"] = grid.std(axis=1)
    cv["wins"] = grid.gt(grid.loc[BASE]).sum(axis=1)
    return cv, by_fold


def choose(gold, p, fold):
    tau = max(TAUS, key=lambda t: tables(gold, p[[f"tau{t}"]]).macro.iloc[0])
    cv, _ = evaluate(gold, p.assign(shrink=p[f"tau{tau}"]), fold)
    eligible = [
        k
        for k in CANDIDATES
        if cv.at[k, "macro"] >= cv.at[BASE, "macro"] + 0.003
        and cv.at[k, "wins"] > len(set(fold)) / 2
    ]
    return tau, max(eligible, key=lambda k: cv.at[k, "macro"], default=BASE)


def part(frame, mask):
    return frame[mask].reset_index(drop=True)


def nested(x, gold, folds):
    """Repeat the competition inside outer-train. Two remaining blocks for stacking."""
    parts, settings = [], []
    for f in range(5):
        print("Outer", f, flush=True)
        train = folds.fold != f
        a, y = part(x, train), part(gold, train)
        inner = folds.loc[train, f"inner_{f}"].to_numpy()
        if set(inner) != {0, 1, 2} or not folds.loc[~train, f"inner_{f}"].eq(-1).all():
            raise ValueError("Overlapping folds")
        blocks = []
        for j in range(3):
            keep = inner != j
            state = fit(part(a, keep), part(y, keep), inner[keep])
            held = predict(part(a, ~keep), *state)
            blocks.append(held.set_axis(np.flatnonzero(~keep)))
        inner_oof = pd.concat(blocks, verify_integrity=True).sort_index()
        tau, choice = choose(y, inner_oof, inner)
        cfg, models = fit(a, y, inner)
        p = predict(part(x, ~train), cfg, models)
        p["shrink"] = p[f"tau{tau}"]
        p["nested_6d"] = p[choice]
        parts.append(p.set_axis(np.flatnonzero(~train)))
        settings.append(dict(cfg, fold=f, tau=tau, choice=choice))
    oof = pd.concat(parts, verify_integrity=True).sort_index()
    if not gold.index.equals(oof.index) or oof.isna().any().any():
        raise ValueError("Incomplete OOF")
    return oof, settings


def controls(gold, p, split):
    old = reference(gold, split)
    for name, key in [
        (BASE, BASE),
        ("gate_weak", "gate_weak"),
        ("lr", "lr"),
        ("limited", "1024q_limited"),
        ("encoders", "1024_zero"),
    ]:
        if not p[name].equals(old[key]):
            raise ValueError(f"{split}: {name} mismatch: {sum(p[name] != old[key])}")
    p["exact"] = old["1024q_exact"]
    p["mix"] = old["mixq_zero"]
    if split == "holdout":
        p["nested_6c"] = old.nested


def paired(gold, p, reps=10000, reference=BASE):
    """One common resampling per vertical across ALL methods, grouped by equal counts."""
    rng = np.random.default_rng(SEED)
    names = list(p)
    base = names.index(reference)
    y = gold.target.to_numpy()[:, None]
    a = p.to_numpy()
    hit = (a == y) & (y != NONE)
    denom = (a != NONE).astype(int) + (y != NONE)
    changed = a != a[:, [base]]
    ok = a == y
    fixed = ok & ~ok[:, [base]]
    broken = ~ok & ok[:, [base]]
    rows, samples, deltas = [], [], []
    for v in [*VERTICALS, "macro"]:
        mask = gold.vertical.eq(v).to_numpy() if v != "macro" else np.ones(len(y), bool)
        if v != "macro":
            unique, n = np.unique(
                np.column_stack([hit[mask], denom[mask]]), axis=0, return_counts=True
            )
            sampled = rng.multinomial(n.sum(), n / n.sum(), size=reps) @ unique
            correct, total = np.hsplit(sampled, 2)
            scores = 2 * correct / np.maximum(1, total)
            f1 = 2 * hit[mask].sum(0) / np.maximum(1, denom[mask].sum(0))
            delta = f1 - f1[base]
            sample = scores - scores[:, [base]]
            samples.append(sample)
            deltas.append(delta)
        else:
            delta, sample = np.mean(deltas, 0), np.mean(samples, 0)
        lo, hi = np.quantile(sample, [0.025, 0.975], axis=0)
        for i, k in enumerate(names):
            rows.append(
                {
                    "method": k,
                    "vertical": v,
                    "delta": delta[i],
                    "low": lo[i],
                    "high": hi[i],
                    "changed": changed[mask, i].sum(),
                    "fixed": fixed[mask, i].sum(),
                    "broken": broken[mask, i].sum(),
                }
            )
    return pd.DataFrame(rows)


def sensitivity(gold, p, macro):
    """Worst paired delta after deleting up to two changed Services chats."""
    from itertools import combinations

    mask = gold.vertical.eq("Services")
    y = gold.target[mask].to_numpy()[:, None]
    rows = []
    for k in p:
        a = p.loc[mask, [BASE, k]].to_numpy()
        hit = (a == y) & (y != NONE)
        denom = (a != NONE).astype(int) + (y != NONE)
        t, d = hit.sum(0), denom.sum(0)
        initial = np.diff(2 * t / np.maximum(1, d))[0]
        ids = np.flatnonzero(a[:, 0] != a[:, 1])
        low = high = macro[k]
        for n in (1, 2):
            for combo in combinations(ids, n):
                s = list(combo)
                f = 2 * (t - hit[s].sum(0)) / np.maximum(1, d - denom[s].sum(0))
                delta = macro[k] + (f[1] - f[0] - initial) / 4
                low, high = min(low, delta), max(high, delta)
            rows.append(
                {
                    "method": k,
                    "removed_up_to": n,
                    "changed_services": len(ids),
                    "low": low,
                    "high": high,
                    "without_services_contribution": macro[k] - initial / 4,
                }
            )
    return pd.DataFrame(rows)


def markers(gold, p, split):
    """Overlapping surface cues only. Never pass these columns into training."""
    import re

    from .candidates import EXTENDED, NUMBER

    rows = []
    for row, pred in zip(gold.itertuples(), p, strict=True):
        if row.target == pred:
            continue
        buyer = "\n".join(m["text"] for m in row.messages if not m["side"]).lower()
        span = pred if pred != NONE else row.target
        value = re.compile(r"(?<!\d)" + re.escape(span) + r"(?!\d)")
        seen = echo = False
        for m in row.messages:
            if value.search(m["text"]):
                echo |= seen and not m["side"]
                seen |= m["side"]
        numbers = {m["number"] for m in EXTENDED.finditer(buyer)}
        cues = {
            "costs": r"работ|ремонт|доставк|расходник|материал",
            "unit": r"за (?:час|метр|кв|штук|сутк|день)|в (?:час|сутки)|за 1\b",
            "total": r"итого|всего|за вс[её]|общая|под ключ",
            "range": r"\d\s*(?:[-–—]|до)\s*\d",
            "budget": r"бюджет|максимум|готов|больше не|могу предложить",
        }
        flags = {k: bool(re.search(pattern, buyer)) for k, pattern in cues.items()}
        rows.append(
            dict(
                split=split,
                vertical=row.vertical,
                error="miss"
                if pred == NONE
                else "extra"
                if row.target == NONE
                else "wrong",
                echo=echo,
                multiple=len(numbers) > 1,
                budget_multi=flags["budget"] and len(numbers) > 1,
                unit_total=flags["unit"] and flags["total"],
                non_numeric=not re.search(r"\d", span),
                marked=bool(re.search(r"[а-яА-Яa-zA-Z₽$€]", span)),
                same_digits=pred != NONE
                and row.target != NONE
                and re.findall(NUMBER, pred) == re.findall(NUMBER, row.target) != [],
                **flags,
            )
        )
    return (
        pd.DataFrame(rows).groupby(["split", "vertical", "error"]).sum().reset_index()
    )


def summarize(folder, gold, x, status, p, split):
    diagnostics(x, gold, status, split).to_csv(
        folder / f"{split}_diagnosis.csv", index=False
    )
    markers(gold, p[BASE], split).to_csv(folder / f"{split}_markers.csv", index=False)
    b = paired(gold, p)
    b.to_csv(folder / f"{split}_bootstrap.csv", index=False)
    comparisons = {
        "limited": ["local", "shrink"],
        "weights": ["vertical_weights"],
        "gate_weak": ["fallback", "confidence"],
        "lr": ["lr_v", "two_v"],
        "lr_no_q": ["lr_v_no_q"],
    }
    pd.concat(
        [
            paired(gold, p[[ref, *keys]], reference=ref).assign(reference=ref)
            for ref, keys in comparisons.items()
        ]
    ).to_csv(folder / f"{split}_comparisons.csv", index=False)
    sensitivity(gold, p, b[b.vertical == "macro"].set_index("method").delta).to_csv(
        folder / f"{split}_sensitivity.csv", index=False
    )
    p.to_csv(folder / f"{split}_decisions.csv", index=False)
    rows = []
    for v in VERTICALS:
        mask = gold.vertical.eq(v)
        for k in p:
            c = counts(gold.target[mask], p.loc[mask, k])
            rows.append(dict(method=k, vertical=v, **c))
    pd.DataFrame(rows).to_csv(folder / f"{split}_counts.csv", index=False)


def run(folder=OUT):
    import joblib

    from .ensemble_audit import save

    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "scores.csv").exists():
        raise FileExistsError("Choose a new Stage 6D output directory")
    h, v, folds, hashes = splits()
    meta = metadata(hashes)
    x, status = inputs(h, "holdout", meta)
    oof, settings = nested(x, h, folds)
    tau, choice = choose(h, oof, folds.fold)
    controls(h, oof, "holdout")
    cv, by_fold = evaluate(h, oof, folds.fold)
    by_fold.to_csv(folder / "folds.csv")
    save(folder / "settings.json", settings)
    summarize(folder, h, x, status, oof, "holdout")
    cfg, models = fit(x, h, folds.fold.to_numpy())
    save(folder / "refit.json", dict(cfg, tau=tau, choice=choice, seed=SEED))
    joblib.dump(models, folder / "refit.joblib")
    if choice == "confidence":
        save(
            folder / "alternative_config.json",
            {
                "stage": "6D",
                "status": "diagnostic only",
                "models": MODELS,
                "thresholds": dict.fromkeys(LONG, 0.0),
                "rule": "Four equal votes including NONE. Strict majority else Base. "
                "If no majority and contract_ok and exp(logp_generated) >= gate, use checked Qwen.",
                "gate": {
                    v: {"gate50": 0.5, "gate90": 0.9, "encoders": None}[k]
                    for v, k in cfg["confidence"].items()
                },
            },
        )
    print("Frozen", choice, tau, flush=True)
    z, status = inputs(v, "val", meta)
    val = predict(z, cfg, models)
    reload_cfg = json.loads((folder / "refit.json").read_text(encoding="utf8"))
    pd.testing.assert_frame_equal(
        val, predict(z, reload_cfg, joblib.load(folder / "refit.joblib"))
    )
    val["shrink"] = val[f"tau{tau}"]
    val["nested_6d"] = val[choice]
    if choice == "confidence":
        diagnostic = json.loads(
            (folder / "alternative_config.json").read_text(encoding="utf8")
        )
        np.testing.assert_array_equal(alternative(z, diagnostic), val[choice])
    controls(v, val, "val")
    summarize(folder, v, z, status, val, "val")
    validation = tables(v, val)
    validation.to_csv(folder / "validation.csv")
    cv.join(validation.macro.rename("validation")).to_csv(folder / "scores.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
