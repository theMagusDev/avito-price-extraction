"""Exact-match evaluation and paired diagnostics. Inputs and reviews are private."""

import pandas as pd

from .metrics import score
from .qa import apply_threshold


def error_type(target, answer):
    if target == answer:
        return "true_none" if target == "NONE" else "exact_price"
    if target == "NONE":
        return "extra"
    if answer == "NONE":
        return "miss"
    if target in answer or answer in target:
        return "possible_boundary"
    return "other_price"


def metrics(gold, pred):
    macro, table = score(gold, pred)
    return {"macro_f1": macro, "verticals": table.to_dict("index")}


def evaluate(run, name, gold, info, raw, threshold, qa_dir):
    pred = apply_threshold(raw, threshold)
    results = {
        "base": metrics(gold, apply_threshold(raw, 0)),
        "tuned": metrics(gold, pred),
    }
    pred.to_csv(run / f"{name}_predictions_free.csv", index=False)
    rows = gold.merge(info, on="chat_id", validate="1:1").merge(
        pred, on="chat_id", validate="1:1"
    )
    if len(rows) != len(gold):
        raise ValueError("Missing availability rows")
    rows["error"] = [
        error_type(t, p) for t, p in zip(rows.target, rows.target_price, strict=True)
    ]
    oracle = rows.assign(target_price=rows.target.where(rows.status.eq("ok"), "NONE"))
    results["alignment_oracle"] = metrics(rows, oracle)
    multi = rows[rows.multi]
    if len(multi):
        results["multiple_v2"] = dict(rows=len(multi), **metrics(multi, multi))
    results["recovered_outside_v2"] = int(
        (rows.v2_miss & rows.error.eq("exact_price")).sum()
    )
    rows.groupby(["vertical", "status", "multi", "error"]).size().to_csv(
        run / f"{name}_errors.csv", header=["count"]
    )
    rows.groupby("best_tokens").agg(
        count=("best", "size"),
        median_margin=("margin", "median"),
        emitted=("target_price", lambda s: s.ne("NONE").sum()),
        correct=("error", lambda s: s.eq("exact_price").sum()),
    ).to_csv(run / f"{name}_lengths.csv")
    results["qa"] = compare_qa(run, name, rows, qa_dir)
    return results


def compare_qa(run, name, rows, qa_dir):
    """Compare aligned NER rows against optional complete QA predictions."""
    results = {}
    review = rows.target.ne(rows.target_price)
    if qa_dir:
        for variant in ("vk-base", "vk-small", "mts-triple-merge"):
            path = qa_dir / variant / f"{name}_predictions_free.csv"
            if not path.exists():
                print("Нет QA CSV", path)
                continue
            qa = pd.read_csv(path, dtype=str, na_filter=False)
            comparison = metrics(rows, qa)
            answer = rows.chat_id.map(qa.set_index("chat_id").target_price)
            rows[variant] = answer
            review = review | rows.target.ne(answer)
            qa_error = [
                error_type(t, p) for t, p in zip(rows.target, answer, strict=True)
            ]
            transitions = (
                rows.assign(qa_error=qa_error)
                .groupby(["vertical", "error", "qa_error"])
                .size()
            )
            transitions.to_csv(
                run / f"{name}_{variant}_transitions.csv", header=["count"]
            )
            for label, subset in [
                ("all", rows.target.notna()),
                ("positive", rows.target.ne("NONE")),
            ]:
                a = rows.target.eq(rows.target_price)
                b = rows.target.eq(answer)
                comparison[label] = {
                    "ner_only": int((subset & a & ~b).sum()),
                    "qa_only": int((subset & ~a & b).sum()),
                    "both": int((subset & a & b).sum()),
                    "neither": int((subset & ~a & ~b).sum()),
                }
            results[variant] = comparison
    rows[review].to_json(
        run / f"{name}_review.json", orient="records", force_ascii=False, indent=2
    )
    return results


def compare_saved(gold, name, ner_dir, qa_dir, output):
    """Replay paired analysis locally without loading weights or tokenizers."""
    output.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(
        ner_dir / f"{name}_predictions_free.csv", dtype=str, na_filter=False
    )
    result = metrics(gold, pred)
    rows = gold.merge(pred, on="chat_id", validate="1:1")
    rows["error"] = [
        error_type(t, p) for t, p in zip(rows.target, rows.target_price, strict=True)
    ]
    result["qa"] = compare_qa(output, name, rows, qa_dir)
    return result
