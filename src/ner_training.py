"""Training, checkpoint verification and evaluation for the BIO experiment."""

import gc
import hashlib
import json
import sys
from functools import partial
from importlib.metadata import version
from math import ceil
from pathlib import Path

import pandas as pd
import torch
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from .data import prepare_splits, read_split
from .metrics import score
from .ner import LABELS, alternatives, bio_loss, decode
from .ner_eval import evaluate
from .qa import apply_threshold, encode, tune
from .qa_training import check_reload, loader, train_epoch

MODEL = "deepvk/RuModernBERT-base"
COMMIT = "8aee6f818db9070b635a549580dc64dcfa03e39a"
HASHES = {
    "fit": "3d74eb7911b2f4cc80c8dff3da7b5e117fc5d29129a7c7cf525b244281ffa78d",
    "holdout": "133b0a74ae350187fdc77a05a727d49bfaad6a840682f94a5d4b2c3d08e3759c",
    "val": "d1fcc71d17089d702488db968d5ef5a3f13502e94d1e1935b6a8fe14229a7d10",
}


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


def splits(data):
    val = read_split(data / "val.csv")
    fit, hold, audit = prepare_splits(read_split(data / "train.csv"), val)
    frames = {"fit": fit, "holdout": hold, "val": val}
    hashes = {
        k: hashlib.sha256("\n".join(f.chat_id).encode()).hexdigest()
        for k, f in frames.items()
    }
    if hashes != HASHES:
        raise ValueError(f"Unexpected ordered split IDs: {hashes}")
    return frames, audit


def tokenize(frame, tokenizer, length):
    if not tokenizer.is_fast:
        raise ValueError("Fast tokenizer required")
    return [
        encode(r.chat_id, r.vertical, r.messages, r.target, tokenizer, length)
        for r in frame.itertuples()
    ]


def availability(examples, limit):
    rows = []
    for e in examples:
        paths = alternatives(e, limit)
        pairs = [] if e.status == "none" else paths
        status = e.status
        if not paths and status in ("ok", "none"):
            status = "too_long" if status == "ok" else "empty_none"
        rows.append(
            {
                "chat_id": e.chat_id,
                "status": status,
                "paths": len(pairs),
                "max_gold": max(
                    (j - i + 1 for i, j in e.gold if e.status == "ok"), default=0
                ),
                "multi": e.unique > 1,
                "v2_miss": e.coverage == "missing",
            }
        )
    return pd.DataFrame(rows)


def summary(info):
    return {
        "rows": len(info),
        "counts": info.status.value_counts().to_dict(),
        "pairs": int(info.paths.sum()),
        "ambiguous": int((info.paths > 1).sum()),
        "max_gold": int(info.max_gold.max()),
    }


def load_model(source, revision, device, backend):
    config = AutoConfig.from_pretrained(source, revision=revision)
    if hasattr(config, "reference_compile"):
        config.reference_compile = False
    config.id2label = LABELS
    config.label2id = {v: k for k, v in LABELS.items()}
    model = AutoModelForTokenClassification.from_pretrained(
        source, revision=revision, config=config, attn_implementation=backend
    )
    if model.config._attn_implementation != backend:
        raise RuntimeError("Attention backend changed")
    return model.to(device)


@torch.inference_mode()
def predict(model, examples, pad, cfg):
    model.eval()
    rows = []
    for inputs, batch in loader(examples, cfg["batch_size"], pad):
        with torch.autocast(
            model.device.type, dtype=torch.float16, enabled=cfg["fp16"]
        ):
            logits = model(**{k: v.to(model.device) for k, v in inputs.items()}).logits
        for e, x in zip(batch, logits.float().cpu().numpy(), strict=True):
            rows.append(decode(e, x, cfg["max_span"]))
    return pd.DataFrame(rows)


def train(run, cfg, fit, hold, gold, tokenizer, device):
    model = load_model(cfg["source"], cfg["commit"], device, cfg["attention"])
    save(
        run / "environment.json",
        {
            "python": sys.version,
            "versions": {
                p: version(p)
                for p in (
                    "torch",
                    "transformers",
                    "tokenizers",
                    "numpy",
                    "pandas",
                    "scikit-learn",
                )
            },
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name() if cfg["fp16"] else "cpu",
            "model": type(model).__name__,
            "tokenizer": type(tokenizer).__name__,
            "attention": model.config._attn_implementation,
            "precision": "fp16" if cfg["fp16"] else "fp32",
        },
    )
    pad = tokenizer.pad_token_id
    batches = loader(fit, cfg["batch_size"], pad, train=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, cfg["warmup"], cfg["steps"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["fp16"])
    history = []
    best = -1
    updated = streak = 0
    checkpoint = run / "best_checkpoint"
    for epoch in range(1, cfg["epochs"] + 1):
        stats = train_epoch(
            model,
            batches,
            optimizer,
            scheduler,
            scaler,
            cfg["accumulation"],
            epoch=epoch,
            streak=streak,
            max_skips=cfg["max_consecutive_skips"],
            smoke_steps=cfg["smoke_steps"],
            loss_fn=partial(bio_loss, max_span=cfg["max_span"]),
        )
        updated += stats["updated"]
        streak = stats["streak"]
        if not stats["updated"] or scheduler.last_epoch != updated:
            raise RuntimeError("Optimizer/scheduler mismatch")
        if cfg["smoke_steps"]:
            save(run / "smoke.json", stats)
            if updated != cfg["smoke_steps"] or (
                cfg["mode"] == "stress"
                and stats["smoke_shapes"] != [(cfg["batch_size"], cfg["max_length"])]
            ):
                raise RuntimeError("Incomplete stress/smoke run")
        pred = predict(model, hold, pad, cfg)
        f1 = score(gold, apply_threshold(pred, 0))[0]
        history.append(dict(epoch=epoch, holdout_macro_f1_zero=f1, **stats))
        pd.DataFrame(history).to_csv(run / "training_history.csv", index=False)
        print(history[-1], flush=True)
        if f1 > best:
            best, saved, best_epoch = f1, pred, epoch
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
    return best, saved, best_epoch


def run_experiment(
    data: Path,
    output: Path,
    qa_dir: Path,
    mode="smoke",
    batch_size=16,
    accumulation=2,
    attention="sdpa",
    local_smoke=None,
    max_length=512,
):
    if mode not in ("smoke", "stress", "full") or (local_smoke and mode != "smoke"):
        raise ValueError("Invalid mode or local smoke weights outside smoke")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if mode != "smoke" and device.type != "cuda":
        raise RuntimeError("Use CUDA for stress and full")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    run = output / mode
    run.mkdir(parents=True, exist_ok=False)
    cfg = {
        "mode": mode,
        "source": MODEL,
        "revision": "patched-tokenizer",
        "commit": COMMIT,
        "seed": 42,
        "batch_size": batch_size,
        "accumulation": accumulation,
        "attention": attention,
        "fp16": device.type == "cuda",
        "max_length": max_length,
        "max_span": 10,
        "lr": 3e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "optimizer": "AdamW",
        "scheduler": "linear",
        "clip_norm": 1.0,
        "max_consecutive_skips": 10,
        "epochs": 3 if mode == "full" else 1,
        "smoke_steps": {"smoke": 1, "stress": 2, "full": 0}[mode],
        "split_hashes": HASHES,
        "criterion": "earliest best holdout macro-F1 at margin >= 0",
        "labels": LABELS,
        "loss": "marginal BIO CE per buyer token, mean over chats",
        "code_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
    }
    if local_smoke:
        cfg.update(
            source=str(local_smoke),
            commit=None,
            revision=None,
            local_sha256={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in Path(local_smoke).iterdir()
                if p.is_file()
            },
        )
    set_seed(cfg["seed"])
    frames, cfg["audit"] = splits(data)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["source"], revision=cfg["commit"], use_fast=True
    )
    if mode != "full":
        for name in frames:
            if name != "fit" or mode == "smoke":
                frames[name] = frames[name].sample(
                    n=128 if name == "fit" else 64, random_state=cfg["seed"]
                )
    length, limit = cfg["max_length"], cfg["max_span"]
    fit = tokenize(frames["fit"], tokenizer, length)
    hold = tokenize(frames["holdout"], tokenizer, length)
    audit = {
        "fit": summary(availability(fit, limit)),
        "holdout": summary(availability(hold, limit)),
    }
    print(audit, flush=True)
    fit = [e for e in fit if alternatives(e, limit)]
    effective = batch_size * accumulation
    if mode == "stress":
        fit.sort(key=lambda e: -len(e.ids))
    if mode != "full":
        fit = fit[: effective * cfg["smoke_steps"]]
    steps = ceil(len(fit) / effective) * cfg["epochs"]
    cfg.update(
        train_rows=len(fit),
        steps=steps,
        warmup=int(steps * cfg["warmup_ratio"]) if mode == "full" else 0,
    )
    save(run / "config.json", cfg)
    save(run / "availability.json", audit)
    best, saved, epoch = train(
        run, cfg, fit, hold, frames["holdout"], tokenizer, device
    )
    del fit
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    checkpoint = run / "best_checkpoint"
    restored = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    replay = tokenize(frames["holdout"], restored, length)
    if hold != replay or tokenizer.pad_token_id != restored.pad_token_id:
        raise RuntimeError("Tokenizer reload mismatch")
    model = load_model(checkpoint, None, device, attention)
    pred = predict(model, replay, restored.pad_token_id, cfg)
    check_reload(frames["holdout"], {"free": saved}, {"free": pred}, best, cfg["fp16"])
    print("Проверена лучшая эпоха", epoch, flush=True)
    threshold = tune(frames["holdout"], pred)
    save(
        run / "thresholds.json",
        {"base": 0, "tuned": threshold, "split": "holdout", "best_epoch": epoch},
    )
    val = tokenize(frames["val"], restored, length)
    audit["val"] = summary(availability(val, limit))
    save(run / "availability.json", audit)
    results = {}
    for name, examples, raw in [
        ("holdout", hold, pred),
        ("val", val, predict(model, val, restored.pad_token_id, cfg)),
    ]:
        results[name] = evaluate(
            run,
            name,
            frames[name],
            availability(examples, limit),
            raw,
            threshold,
            qa_dir if mode == "full" else None,
        )
    save(run / "metrics.json", results)
    print("Готово", run)
    return results
