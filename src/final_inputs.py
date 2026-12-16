"""Read only metadata, tokenizers and predictions. Keep historical decisions separate."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .data import prepare_splits, read_split
from .ensemble import NONE, aligned, read_csv
from .ensemble_audit import digest, sources
from .ensemble_diagnostics import metrics
from .final_ensemble import LONG, SHORT, Q, answers, features
from .span_research import verify_folds

ROOT = Path("artifacts")
OUT = ROOT / "final_ensemble"
FOLDS = ROOT / "ensemble/folds.csv"
NAMES = {
    "vk_base": ("deepvk/RuModernBERT-base", "8aee6f818db9070b635a549580dc64dcfa03e39a"),
    "mts": (
        "MTSAIR/RuModernBertBaseTripleMerge",
        "b34670b0e4d3db74bbb2e4f7607238b05669821e",
    ),
    "vk_small": (
        "deepvk/RuModernBERT-small",
        "cdfe49388e1f5261c69e4b1c8c41fa9e60b9ebef",
    ),
    "qwen": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
}


def splits():
    val = read_split(Path("data/val.csv"))
    fit, h, _ = prepare_splits(read_split(Path("data/train.csv")), val)
    if (len(fit), len(h), len(val)) != (15888, 3972, 3621):
        raise ValueError("Split size changed")
    hashes = {
        k: hashlib.sha256("\n".join(d.chat_id).encode()).hexdigest()
        for k, d in zip(("fit", "holdout", "val"), (fit, h, val), strict=True)
    }
    h = h.reset_index(drop=True)
    verify_folds(h, FOLDS)
    return (
        h,
        val,
        read_csv(FOLDS)
        .replace("", -1)
        .drop(columns="chat_id")
        .astype(float)
        .astype(int),
        hashes,
    )


def locations():
    paths = sources(Path("."))
    result = {m: (None, p) for m, p in zip(SHORT, paths.values(), strict=True)}
    for m, p in zip(LONG, paths.values(), strict=True):
        name = m[:-5].replace("mts", "mts_triple_merge")
        folder = (
            Path("artifacts/ner-1024/full") if name == "ner" else Path(str(p) + "-1024")
        )
        result[m] = (ROOT / f"{name}_results_1024.zip", folder)
    result[Q] = (ROOT / "generative_results.zip", Path("artifacts/generative/sft"))
    return result


def read_file(m, name):
    archive, path = locations()[m]
    if m == "ner_512" and (
        name.startswith("best_checkpoint/")
        or name in ("training_history.csv", "environment.json")
    ):
        archive, path = ROOT / "ner_results.zip", Path("artifacts/ner/full")
    if archive:
        with ZipFile(archive) as z:
            return z.read((path / name).as_posix())
    return (path / name).read_bytes()


def metadata(hashes):
    out = {}
    for m, (archive, path) in locations().items():
        cfg = json.loads(read_file(m, "config.json"))
        family, size = m.rsplit("_", 1)
        length = 1024 if m == Q else int(size)
        if m == Q:
            s = cfg["settings"]
            actual = (s["model"], s["revision"])
            valid = (
                not cfg.get("partial", False)
                and cfg["mode"] == "sft"
                and s["context"] == length
                and s["splits"] == hashes
                and s["seed"] == 42
            )
        else:
            ner = family == "ner"
            if ner:
                family = "vk_base"
                actual = (cfg["source"], cfg["commit"])
                valid = (
                    cfg["mode"] == "full"
                    and cfg["labels"]["1"] == "B-PRICE"
                    and cfg["split_hashes"] == hashes
                )
            else:
                actual = (cfg["origin"]["source"], cfg["origin"]["commit"])
                valid = (
                    not cfg["smoke"]
                    and not cfg["stress"]
                    and cfg["requested_model"] == actual[0]
                    and cfg["split_hashes"] == list(hashes.values())[:2]
                )
            valid &= (
                cfg["max_length"] == length
                and cfg["seed"] == 42
                and cfg["max_span"] == 10
            )
            valid &= cfg.get("revision", cfg.get("requested_revision")) == (
                "main" if family == "mts" else "patched-tokenizer"
            )
        if not valid or actual != NAMES[family]:
            raise ValueError(f"Wrong configuration for {m}")
        checkpoint = path / ("adapter" if m == Q else "best_checkpoint")
        info = {
            "model": actual[0],
            "revision": actual[1],
            "max_length": length,
            "archive": archive.as_posix() if archive else None,
            "checkpoint": checkpoint.as_posix(),
            "config": cfg,
            "environment": json.loads(read_file(m, "environment.json"))["versions"],
            "config_sha256": hashlib.sha256(read_file(m, "config.json")).hexdigest(),
        }
        if m == "ner_512":
            info["checkpoint"] = None
            info["weights_present"] = False
        else:
            file = checkpoint / (
                "adapter_model.safetensors" if m == Q else "model.safetensors"
            )
            if archive:
                with ZipFile(archive) as z:
                    info["weights_crc32"] = z.getinfo(file.as_posix()).CRC
            else:
                info["weights_present"] = file.exists()
        if m != Q:
            info["tokenizer_sha256"] = hashlib.sha256(
                read_file(m, "best_checkpoint/tokenizer.json")
            ).hexdigest()
        out[m] = info
    return out


def load_split(gold, split, meta):
    raw = {}
    rows = []
    for m, info in meta.items():
        data = read_file(
            m, split + ("_predictions.csv" if m == Q else "_predictions_free.csv")
        )
        info[split + "_sha256"] = hashlib.sha256(data).hexdigest()
        raw[m] = aligned(gold, read_csv(BytesIO(data)))
    x = features(gold.drop(columns="target"), raw)
    ts = {
        m: json.loads(read_file(m, "thresholds.json"))[
            "tuned" if m.startswith("ner") else "free"
        ]
        for m in SHORT + LONG
    }
    historical = answers(x, ts)
    zero = answers(x, dict.fromkeys(ts, 0.0))
    for m, p in raw.items():
        history = json.loads(read_file(m, "metrics.json"))
        if not historical[m].equals(p.target_price):
            raise ValueError(f"Stored price mismatch: {m}")
        if m == Q:
            if not history["reload_verified"]:
                raise ValueError("Incomplete adapter")
            policies = {
                "raw": p.raw_response.replace(r"^\s*$", "<INVALID_EMPTY>", regex=True),
                "checked": p.target_price,
            }
        else:
            policies = {"zero": zero[m], "tuned": historical[m]}
        for policy, values in policies.items():
            stats = metrics(gold, values)
            if m == Q:
                expected = history[split][policy]["macro_f1"]
                speed = history[split]["speed"]
                stats.update(
                    seconds=speed["seconds"], inference_peak=speed["peak_allocated_MiB"]
                )
            elif m.startswith("ner"):
                expected = history[split]["base" if policy == "zero" else policy][
                    "macro_f1"
                ]
                stats["run_peak"] = pd.read_csv(
                    BytesIO(read_file(m, "training_history.csv"))
                ).peak_allocated_MiB.max()
            else:
                expected = history[split + "_free"][
                    "zero" if policy == "zero" else "macro"
                ]
                stats.update(
                    seconds=history["hold_s" if split == "holdout" else "val_s"],
                    run_peak=history["peak_MiB"],
                )
            if abs(stats["macro"] - expected) > 1e-10:
                raise ValueError(f"Score mismatch {split} {m} {policy}")
            rows.append(
                dict(
                    split=split,
                    model=m,
                    policy=policy,
                    empty_best=x[m + "_best"].eq("").sum(),
                    threshold=ts.get(m) if policy == "tuned" else None,
                    **stats,
                )
            )
    return x, raw, rows, historical


def availability(gold, meta):
    from .qa import encode
    from .span_inference import restore_tokenizer

    cache = {}
    for a, b in zip(SHORT, LONG, strict=True):
        key = meta[a]["tokenizer_sha256"]
        path = (
            locations()["vk_base_512" if a == "ner_512" else a][1] / "best_checkpoint"
        )
        if key != meta[b]["tokenizer_sha256"] or digest(path / "tokenizer.json") != key:
            raise ValueError("Tokenizer mismatch")
        if key not in cache:
            tokenizer = restore_tokenizer(path)
            rows = []
            for r in gold.itertuples():
                ex = encode(
                    r.chat_id, r.vertical, r.messages, r.target, tokenizer, 1024
                )
                ends = [j for i, j in ex.gold if j - i < 10 and r.target != NONE]
                rows.append((len(ex.ids) > 512, any(j < 511 for j in ends), bool(ends)))
            cache[key] = np.array(rows).T
        yield a, b, cache[key]
