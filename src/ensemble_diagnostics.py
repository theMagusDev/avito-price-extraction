"""Gold-dependent diagnostics. Nothing here is imported by inference."""

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from .data import VERTICALS
from .ensemble import GROUPS, NONE, SEED, pool, voting
from .metrics import score


def counts(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pos = y != NONE
    emit = p != NONE
    correct = ((p == y) & pos).sum()
    return {
        "n": len(y),
        "positive": int(pos.sum()),
        "emitted": int(emit.sum()),
        "correct": int(correct),
        "exact": float(np.mean(p == y)),
        "precision": float(correct / max(1, emit.sum())),
        "recall": float(correct / max(1, pos.sum())),
        "miss": int((pos & ~emit).sum()),
        "extra": int((~pos & emit).sum()),
        "wrong": int((pos & emit & (p != y)).sum()),
    }


def metrics(gold, p):
    macro, table = score(
        gold,
        pd.DataFrame(
            {"chat_id": gold.chat_id.to_numpy(), "target_price": np.asarray(p)}
        ),
    )
    return dict(macro=macro, **table.F1.to_dict(), **counts(gold.target, p))


def tables(gold, pred):
    return pd.DataFrame(
        {name: metrics(gold, p) for name, p in pred.items()}
    ).T.rename_axis("method")


def model_groups(final):
    return {**GROUPS, "extended": tuple(final)} if "qwen" in final else GROUPS


def pool_stats(gold, final, x):
    y = gold.target.to_numpy()
    positive = y != NONE
    rows = []
    for group, models in model_groups(final).items():
        f = final[list(models)]
        top = x[[m + "_best" for m in models]].to_numpy()
        for k in "ABC":
            pools = [pool(row, b, k) for row, b in zip(f.to_numpy(), top, strict=True)]
            size = list(map(len, pools))
            hit = np.array([t in opts for t, opts in zip(y, pools, strict=True)])
            oracle = np.where(hit, y, f.base)
            record = {
                "group": group,
                "pool": k,
                "mean_size": float(np.mean(size)),
                "sizes": dict(Counter(size)),
                "missing": int((~hit).sum()),
                "oracle_base": metrics(gold, oracle)["macro"],
            }
            for v in ["all", *VERTICALS]:
                mask = (
                    positive
                    if v == "all"
                    else positive & gold.vertical.eq(v).to_numpy()
                )
                record[v] = float(hit[mask].mean())
            if k == "C":
                record["maximum"] = metrics(gold, np.where(hit, y, NONE))["macro"]
            rows.append(record)
    return rows


def complementarity(gold, final, x):
    y = gold.target.to_numpy()
    pairwise, groups, slices = [], [], []
    for m, n in combinations(final, 2):
        a, b = final[m].to_numpy(), final[n].to_numpy()
        pairwise.append(
            {
                "left": m,
                "right": n,
                "agreement": (a == b).mean(),
                "disagreement": (a != b).mean(),
                "both_correct": ((a == y) & (b == y)).sum(),
                "both_wrong": ((a != y) & (b != y)).sum(),
                "only_left": ((a == y) & (b != y)).sum(),
                "only_right": ((a != y) & (b == y)).sum(),
            }
        )
    for label, models in model_groups(final).items():
        f = final[list(models)]
        ok = f.to_numpy() == y[:, None]
        p = voting(f)
        split = f.nunique(axis=1).gt(1).to_numpy()
        mixed = f.eq(NONE).any(axis=1).to_numpy() & split
        row = dict(
            group=label,
            **metrics(gold, p),
            joint_errors=(~ok.any(1)).sum(),
            disagreement=split.mean(),
            unique=(ok.sum(1) == 1).sum(),
        )
        for j, m in enumerate(models):
            row["unique_" + m] = (ok[:, j] & (ok.sum(1) == 1)).sum()
            # Drop one model, keeping deterministic fallback to first surviving member.
            reduced = f.drop(columns=m)
            without = voting(reduced, fallback=reduced.columns[0])
            row["delta_" + m] = row["macro"] - metrics(gold, without)["macro"]
        groups.append(row)
        n = x.v2.map(len)
        parts = {v: gold.vertical == v for v in VERTICALS}
        parts.update(
            positive=y != NONE,
            negative=y == NONE,
            short=x.chars <= 500,
            long=x.chars > 500,
            no_v2=n == 0,
            one_v2=n == 1,
            many_v2=n > 1,
            one_token=x.ner_best_tokens == 1,
            two_tokens=x.ner_best_tokens == 2,
            long_answer=x.ner_best_tokens > 2,
            outside_v2=[
                t != NONE and t not in opts for t, opts in zip(y, x.v2, strict=True)
            ],
            unanimous=~split,
            mixed=mixed,
            prices=split & ~mixed,
        )
        for name, mask in parts.items():
            mask = np.asarray(mask)
            if not mask.any():
                continue
            for model, pred in {**dict(f.items()), "majority": p}.items():
                slices.append(
                    dict(
                        group=label,
                        subset=name,
                        method=model,
                        **counts(y[mask], np.asarray(pred)[mask]),
                        disagree=split[mask].sum(),
                        joint_errors=(~ok[mask].any(1)).sum(),
                        unique=(ok[mask].sum(1) == 1).sum(),
                    )
                )
    return {
        "pairwise_comparison": pairwise,
        "complementarity": groups,
        "subgroups": slices,
    }


def confidence_groups(gold, final, x):
    y = gold.target.to_numpy()
    rows = []
    for m, p in final.items():
        emit = p.ne(NONE).to_numpy()
        ok = p.eq(y).to_numpy()
        best = x[m + "_best"].eq(y).to_numpy()
        groups = {
            "correct_price": emit & ok,
            "wrong_positive": emit & ~ok,
            "correct_none": ~emit & ok,
            "wrong_none": ~emit & ~ok,
            "rejected_gold": ~emit & best,
            "no_exact_best": (y != NONE) & ~best,
        }
        signal = x[m + ("_mean_logp" if m == "qwen" else "_margin")]
        for name, mask in groups.items():
            finite = signal[mask & np.isfinite(signal)]
            rows.append(
                {
                    "model": m,
                    "group": name,
                    "n": mask.sum(),
                    "missing": mask.sum() - len(finite),
                    "p10": finite.quantile(0.1),
                    "median": finite.median(),
                    "p90": finite.quantile(0.9),
                }
            )
    return rows


def bootstrap(gold, pred, single, selected, best_policy, reps=10000):
    """Paired resampling via an exact multinomial over identical (T,P1,C1,P2,C2) rows."""
    comparisons = [
        (single, "majority_all"),
        ("majority_qa", "majority_trio"),
        ("majority_all", "calibrated"),
        ("majority_all", "joint"),
        ("joint", "two_stage"),
        ("final", "best"),
        ("majority_all", selected),
        (best_policy, "majority_all"),
        (best_policy, selected),
        ("majority_qa", "majority_all"),
        ("majority_all", "confidence"),
    ]
    return paired_bootstrap(gold, pred, comparisons, reps)


def paired_bootstrap(gold, pred, comparisons, reps=10000):
    """Stratified paired intervals for a specified list of prediction pairs."""
    rng = np.random.default_rng(SEED)
    rows = []
    for a, b in dict.fromkeys(comparisons):
        samples = []
        estimates = []
        for v in VERTICALS:
            mask = gold.vertical.eq(v).to_numpy()
            y = gold.target.to_numpy()[mask]
            first, second = pred[a][mask], pred[b][mask]
            indicators = np.column_stack(
                [
                    y != NONE,
                    first != NONE,
                    (first == y) & (y != NONE),
                    second != NONE,
                    (second == y) & (y != NONE),
                ]
            ).astype(int)
            unique, n = np.unique(indicators, axis=0, return_counts=True)
            t, p, c, r, d = (rng.multinomial(len(y), n / len(y), size=reps) @ unique).T
            samples.append(2 * d / np.maximum(1, r + t) - 2 * c / np.maximum(1, p + t))
            t, p, c, r, d = indicators.sum(0)
            estimates.append(2 * d / (r + t) - 2 * c / (p + t))
        for v, estimate, sample in zip(
            [*VERTICALS, "macro"],
            [*estimates, np.mean(estimates)],
            [*samples, np.mean(samples, axis=0)],
            strict=True,
        ):
            low, high = np.quantile(sample, [0.025, 0.975])
            rows.append(
                {
                    "reference": a,
                    "method": b,
                    "vertical": v,
                    "delta": estimate,
                    "low": low,
                    "high": high,
                    "includes_zero": low <= 0 <= high,
                    "reps": reps,
                    "seed": SEED,
                }
            )
    return rows


def error_labels(y, p):
    return np.select(
        [p == y, p == NONE, y == NONE], ["ok", "miss", "extra"], default="wrong"
    )


def transitions(gold, old, new):
    y = gold.target.to_numpy()
    changed = old != new
    labels = Counter(
        f"{a}_to_{b}"
        for a, b in zip(
            error_labels(y, old)[changed], error_labels(y, new)[changed], strict=True
        )
    )
    return dict(changed=changed.sum(), **labels)


def alignment(gold, tokenizer_dir):
    """Reconstruct window loss with the original tokenizer only. No neural forward."""
    from transformers import PreTrainedTokenizerFast

    from .qa import encode

    # Read the backend directly. The archived Transformers 5 special-token
    # config uses a list where local Transformers 4 expects a mapping.
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_dir / "tokenizer.json"),
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        unk_token="[UNK]",
        mask_token="[MASK]",
        additional_special_tokens=["<|padding|>", "<|endoftext|>"],
    )
    status = [
        encode(r.chat_id, r.vertical, r.messages, r.target, tokenizer, 512).status
        for r in gold.itertuples()
    ]
    return np.array(status)


def errors(gold, x, pred, final, selected, folder, status):
    y = gold.target.to_numpy()
    tops = x[[m + "_best" for m in final]].to_numpy()
    correct = tops == y[:, None]
    available = correct.any(1) | (y == NONE)
    vote = pred["majority_all"]
    joint = pred["joint"]
    flags = pd.DataFrame(
        {
            "chat_id": gold.chat_id,
            "vertical": gold.vertical,
            "target": y,
            "status": status,
            "fixed": (vote != y) & (joint == y),
            "spoiled": (vote == y) & (joint != y),
            "recovered": (joint == y)
            & (y != NONE)
            & ~(final.to_numpy() == y[:, None]).any(1),
            "rejected_gold": correct.any(1) & ~(final.to_numpy() == y[:, None]).any(1),
            "recovered_two_stage": (pred["two_stage"] == y)
            & (y != NONE)
            & ~(final.to_numpy() == y[:, None]).any(1),
            "ner_only": (final.ner == y)
            & ~(final[["base", "mts", "small"]].to_numpy() == y[:, None]).any(1),
            "calibration_harm": (pred["raw"] == y) & (pred["calibrated"] != y),
        }
    )
    report = []
    for name in dict.fromkeys(["majority_all", "joint", "two_stage", selected]):
        p = pred[name]
        # Availability is relative to the method's actual pool. For voting use
        # only the participating models and the policy used for their votes.
        supported = available
        if name.startswith(("majority_", "vote_", "weighted_")) or name in (
            "answer_vote",
            "plurality",
            "calibrated",
            "final",
        ):
            members = GROUPS.get(name.removeprefix("majority_"), tuple(final))
            policy = name[5:] if name.startswith("vote_") else "exact"
            choices = np.column_stack(
                [pred[m + "_" + ("exact" if m == "qwen" else policy)] for m in members]
            )
            supported = (choices == y[:, None]).any(1)
        wrong = (y != NONE) & (p != NONE) & (p != y)
        boundary = wrong & np.array(
            [a in b or b in a for a, b in zip(p, y, strict=True)]
        )
        flags[name] = p
        flags[name + "_error"] = np.select(
            [p == y, y == NONE, ~supported, p == NONE],
            ["ok", "extra", "unavailable", "miss"],
            default="wrong_available",
        )
        flags[name + "_boundary"] = boundary
        report.append(
            dict(
                method=name,
                **Counter(flags[name + "_error"]),
                possible_boundary=boundary.sum(),
                other_amount=(wrong & ~boundary).sum(),
                truncated=((status == "truncated") & (p != y)).sum(),
                absent=((status == "absent") & (p != y)).sum(),
                alignment=((status == "alignment") & (p != y)).sum(),
            )
        )
    flags.join(final).assign(messages=gold.messages).to_csv(
        folder / "review.csv", index=False
    )
    summary = (
        flags[
            [
                "fixed",
                "spoiled",
                "recovered",
                "ner_only",
                "calibration_harm",
                "rejected_gold",
                "recovered_two_stage",
            ]
        ]
        .sum()
        .to_dict()
    )
    support = []
    for v in ["all", *VERTICALS]:
        mask = np.ones(len(y), bool) if v == "all" else gold.vertical.eq(v).to_numpy()
        support.append(
            {
                "vertical": v,
                "n": mask.sum(),
                "positive": (y[mask] != NONE).sum(),
                "disagreement": final[mask].nunique(axis=1).gt(1).sum(),
                "multiple": sum(len(set(row) - {""}) > 1 for row in tops[mask]),
                "single_best": (correct[mask].sum(1) == 1).sum(),
                "missing": (~available[mask]).sum(),
                "unanimous_errors": (
                    (vote != y) & final.nunique(axis=1).eq(1).to_numpy() & mask
                ).sum(),
            }
        )
    return {"errors": report, "examples": [summary], "support": support}
