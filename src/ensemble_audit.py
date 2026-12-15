"""Verify provenance, reconstruct splits and separately replay historical decisions."""

import hashlib
import json
from pathlib import Path

from .answer_selection import thresholds
from .data import prepare_splits, read_split
from .ensemble import (
    ENCODERS,
    EXTENDED,
    GROUPS,
    NONE,
    aligned,
    decisions,
    inputs,
    read_csv,
    voting,
)
from .ensemble_diagnostics import metrics, pool_stats


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=lambda n: n.item(),
            allow_nan=False,
        ),
        encoding="utf8",
    )


def sources(root, ner=None, qwen=None):
    a = root / "artifacts"
    if ner is None:
        ner = a / "ner/full"
        if not ner.exists():
            ner = a / "ensemble/inputs/ner"
    paths = {
        "base": a / "neural/vk-base",
        "mts": a / "neural/mts-triple-merge",
        "small": a / "neural/vk-small",
        "ner": Path(ner),
    }
    if qwen is not None:
        paths["qwen"] = Path(qwen)
    return paths


def files(paths, split):
    return {
        m: p
        / (split + ("_predictions.csv" if m == "qwen" else "_predictions_free.csv"))
        for m, p in paths.items()
    }


def audit(root, paths):
    models = EXTENDED if "qwen" in paths else ENCODERS
    data = root / "data"
    val = read_split(data / "val.csv")
    fit, hold, stats = prepare_splits(read_split(data / "train.csv"), val)
    hashes = {
        k: hashlib.sha256("\n".join(d.chat_id).encode()).hexdigest()
        for k, d in zip(("fit", "holdout", "val"), (fit, hold, val), strict=True)
    }
    classical = root / "artifacts/classical"
    for split, frame in (("fit", fit), ("hold", hold)):
        if list(read_csv(classical / (split + "_ids.csv")).chat_id) != list(
            frame.chat_id
        ):
            raise ValueError("Classical split mismatch")
    provenance = {
        "splits": hashes,
        "audit": stats,
        "models": {},
        "files": {},
        "order": {},
    }
    history = {}
    ts = {}
    for m, path in paths.items():
        config = load(path / "config.json")
        history[m] = load(path / "metrics.json")
        if m == "qwen":
            if config["mode"] != "sft" or not history[m]["reload_verified"]:
                raise ValueError("Expected completed SFT")
        else:
            expected = hashes if m == "ner" else [hashes["fit"], hashes["holdout"]]
            if (
                config["split_hashes"] != expected
                or config["seed"] != 42
                or config["max_length"] != 512
                or config["max_span"] != 10
            ):
                raise ValueError(f"Inconsistent config for {m}")
            if m == "ner":
                if config["mode"] != "full" or config["labels"]["1"] != "B-PRICE":
                    raise ValueError("Invalid NER source")
            elif (
                config["smoke"]
                or config["stress"]
                or config["requested_model"]
                != {
                    "base": "deepvk/RuModernBERT-base",
                    "small": "deepvk/RuModernBERT-small",
                    "mts": "MTSAIR/RuModernBertBaseTripleMerge",
                }[m]
            ):
                raise ValueError(f"Wrong QA source for {m}")
            ts[m] = load(path / "thresholds.json")["tuned" if m == "ner" else "free"]
        provenance["models"][m] = {
            "config": config,
            "threshold": ts.get(m),
            "directory": str(path),
            "metrics_sha": digest(path / "metrics.json"),
            "config_sha": digest(path / "config.json"),
            "thresholds_sha": digest(path / "thresholds.json") if m != "qwen" else None,
        }
    provenance["data_sha256"] = {
        s: digest(data / (s + ".csv")) for s in ("train", "val")
    }
    provenance["tokenizer_sha256"] = digest(
        paths["base"] / "best_checkpoint/tokenizer.json"
    )
    provenance["classical_config_sha256"] = digest(classical / "config.json")
    frames, results, oracle = {}, {}, {}
    for split, frame in (("holdout", hold), ("val", val)):
        gold = frame.reset_index(drop=True)
        mapping = files(paths, split)
        raw = {m: read_csv(p) for m, p in mapping.items()}
        for m, p in mapping.items():
            provenance["files"][str(p)] = digest(p)
            provenance["order"][m + "_" + split] = list(raw[m].chat_id) == list(
                gold.chat_id
            )
        x = inputs(gold.drop(columns="target"), raw, models)
        if split == "holdout" and thresholds(x, gold, models) != ts:
            raise ValueError("Unable to reproduce archived exact thresholds")
        frames[split] = gold, x
        final = decisions(x, ts, models)
        zero = decisions(x, dict.fromkeys(ts, 0.0), models)
        report = {}
        for m in models:
            stored = aligned(gold, raw[m])
            if not stored.target_price.eq(final[m]).all():
                raise ValueError(f"Saved decisions differ for {m}")
            for label, p in [("tuned", final[m]), ("zero", zero[m])]:
                if m == "qwen":
                    if label == "zero":
                        continue
                    expected = history[m][split]["checked"]["macro_f1"]
                elif m == "ner":
                    expected = history[m][split][
                        "base" if label == "zero" else "tuned"
                    ]["macro_f1"]
                else:
                    expected = history[m][split + "_free"][
                        "zero" if label == "zero" else "macro"
                    ]
                row = metrics(gold, p)
                if abs(row["macro"] - expected) > 1e-10:
                    raise ValueError(f"Metric mismatch for {m} {split} {label}")
                report[m + "_" + label] = dict(
                    **row, empty=int(x[m + "_best"].eq("").sum())
                )
        for name, group in GROUPS.items():
            report["majority_" + name] = metrics(gold, voting(final[list(group)]))
        for m in ["LR", "Cat", "Cat_no_num"]:
            path = classical / (
                f"holdout_{m}.csv" if split == "holdout" else f"{m}_hold.csv"
            )
            provenance["files"][str(path)] = digest(path)
            p = aligned(gold, read_csv(path))
            t = load(classical / "config.json")["models"][m]["threshold"]
            if not p.best.eq(NONE).eq(p.score.eq("")).all():
                raise ValueError("Inconsistent missing classical scores")
            if not p.target_price.eq(
                p.best.where(p.score.replace("", "-inf").astype(float).ge(t), NONE)
            ).all():
                raise ValueError(f"Invalid classical {m} threshold")
            report[m] = dict(**metrics(gold, p.target_price), threshold=t)
        results[split] = report
        oracle[split] = pool_stats(gold, final, x)
    return frames, provenance, results, oracle
