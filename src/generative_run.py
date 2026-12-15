"""Notebook entry point. Each mode starts from a clean base, without evaluation labels in SFT."""

import gc
import json
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from transformers import AutoTokenizer, set_seed

from .generative import (
    HASHES,
    MODEL,
    REVISION,
    SEED,
    SYSTEM,
    ZERO_SIZE,
    Encoder,
    digest,
    profile,
    sample,
    splits,
)
from .generative_eval import evaluate, predict
from .generative_training import (
    Config,
    Trainer,
    attach,
    groups,
    load_base,
    save_reload,
    train_phase,
)


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def environment():
    packages = [
        "torch",
        "transformers",
        "tokenizers",
        "accelerate",
        "bitsandbytes",
        "peft",
        "huggingface-hub",
        "safetensors",
        "jinja2",
        "numpy",
        "pandas",
        "scikit-learn",
    ]
    return {
        "python": sys.version,
        "versions": {p: version(p) for p in packages},
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "memory_MiB": torch.cuda.get_device_properties(0).total_memory / 2**20,
    }


def report(model, enc, frame, name, output, cfg):
    examples = enc.frame(frame)
    pred, timing = predict(model, enc.tok, examples, cfg.eval_batch, cfg.max_new)
    pred.to_csv(output / f"{name}_predictions.csv", index=False)
    result = dict(**evaluate(frame, pred), speed=timing, inputs=profile(examples))
    print(name, result)
    return result


def estimate(plan, speed, inference, frames):
    def padded(group):
        return sum(
            len(batch) * max(len(e.prompt) + len(e.response) for e in batch)
            for batch in group
        )

    sft = sum(map(padded, plan)) / speed["padded_tokens_s"]
    hold = len(frames["holdout"]) / inference["chats_s"]
    val = len(frames["val"]) / inference["chats_s"]
    return {
        "full_steps": len(plan),
        "full_sft_hours": sft / 3600,
        "full_by_rows_hours": sum(len(b) for g in plan for b in g)
        / speed["chats_s"]
        / 3600,
        "holdout_hours": hold / 3600,
        "val_hours": val / 3600,
        "total_hours": (sft + hold + val) / 3600,
    }


def preflight(model, enc, fit, plan, frames, cfg, output):
    history = output / "training_history.csv"
    trainer = Trainer(model, enc.tok, cfg, steps=0, technical=True)
    results = {"smoke": train_phase(trainer, plan[:1], "smoke", history)}
    longest = sorted(fit, key=lambda e: len(e.prompt) + len(e.response), reverse=True)[
        : 2 * cfg.effective
    ]
    stress = groups(longest, cfg)
    if len(longest) != 2 * cfg.effective or len(plan) < 7:
        raise ValueError("Need two full stress groups and enough benchmark examples")
    results["stress"] = train_phase(trainer, stress, "stress", history)
    results["warmup"] = train_phase(trainer, plan[1:2], "warmup", history)
    results["benchmark"] = train_phase(trainer, plan[2:7], "benchmark", history)
    del trainer
    restored = save_reload(model, enc.tok, fit[:2], output / "adapter", cfg)
    results["reload_verified"] = True
    # Peak prefill at the configured inference batch, then time a mixed length sample.
    _, results["inference_stress"] = predict(
        restored,
        enc.tok,
        longest[: cfg.eval_batch],
        cfg.eval_batch,
        cfg.max_new,
        warmup=False,
    )
    probe = enc.frame(sample(frames["holdout"], 128))
    _, results["inference"] = predict(
        restored, enc.tok, probe, cfg.eval_batch, cfg.max_new
    )
    results["estimate"] = estimate(
        plan, results["benchmark"], results["inference"], frames
    )
    print(results)
    return results


def run(
    mode,
    data,
    output,
    *,
    cfg=None,
    checks=None,
    fit_size=None,
    max_steps=None,
    tokenizer_dir=None,
):
    cfg = cfg or Config()
    if mode not in {"profile", "zero", "preflight", "sft"}:
        raise ValueError("Unknown mode")
    if mode != "sft" and (fit_size is not None or max_steps is not None):
        raise ValueError("Training limits apply only to sft")
    if max_steps is not None and max_steps < 1:
        raise ValueError("Invalid max_steps")
    if tokenizer_dir is not None and mode != "profile":
        raise ValueError("Local tokenizer override is for offline profiling only")
    set_seed(SEED)
    frames, audit = splits(Path(data))
    tok = (
        AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
        if tokenizer_dir is None
        else AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    )
    enc = Encoder(tok, cfg.context, cfg.max_new)
    output = Path(output)
    settings = dict(
        **cfg.settings(),
        system=SYSTEM,
        splits=HASHES,
        zero_size=ZERO_SIZE,
        template_sha=digest([tok.chat_template]),
    )
    env = None if mode == "profile" else environment()
    if mode == "sft":
        if checks is None:
            raise ValueError("Specify a successful preflight directory")
        proof = json.loads((Path(checks) / "preflight.json").read_text(encoding="utf8"))
        if (
            proof["settings"] != settings
            or proof["environment"] != env
            or not proof["results"]["reload_verified"]
        ):
            raise ValueError("Repeat preflight for this configuration and environment")
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "mode": mode,
        "settings": settings,
        "audit": audit,
        "fit_size": fit_size,
        "max_steps": max_steps,
    }
    save(output / "config.json", config)
    if env:
        save(output / "environment.json", env)
    if mode == "zero":
        zero = sample(frames["holdout"], ZERO_SIZE)
        if (
            digest(zero.chat_id)
            != "8852d1fdeb7d1ebba2745017d018cfd7077b7fe6763ce17931dc14bdae167668"
        ):
            raise ValueError("Unexpected zero-shot sample")
        metrics = report(load_base(cfg), enc, zero, "zero_holdout", output, cfg)
        save(output / "metrics.json", metrics)
        return metrics

    train = sample(frames["fit"], fit_size)
    encoded = enc.frame(train, training=True)
    info = {"fit": profile(encoded)}
    if mode == "profile":
        for name in ("holdout", "val"):
            info[name] = profile(enc.frame(frames[name]))
    save(output / "lengths.json", info)
    print(info)
    if mode == "profile":
        return info

    fit = [e for e in encoded if e.response]
    plan = groups(fit, cfg)
    full_steps = len(plan)
    if not full_steps:
        raise ValueError("Empty SFT selection")
    if mode == "sft":
        plan = plan[:max_steps]
        used = [e.chat_id for group in plan for batch in group for e in batch]
        config.update(
            steps=len(plan),
            available_steps=full_steps,
            trained_rows=len(used),
            trained_ids_sha=digest(used),
            partial=len(train) != len(frames["fit"]) or len(plan) < full_steps,
            preflight_estimate=proof["results"]["estimate"],
        )
    print("Planned updates", len(plan), "of", full_steps)
    model = attach(load_base(cfg), cfg)
    config.update(
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        model_footprint_MiB=model.get_memory_footprint() / 2**20,
    )
    save(output / "config.json", config)
    if mode == "preflight":
        results = preflight(model, enc, fit, plan, frames, cfg, output)
        save(
            output / "preflight.json",
            {"results": results, "settings": settings, "environment": env},
        )
        return results
    trainer = Trainer(model, tok, cfg, len(plan))
    results = {
        "training": train_phase(trainer, plan, "sft", output / "training_history.csv")
    }
    del trainer
    restored = save_reload(model, tok, fit[:2], output / "adapter", cfg)
    results["reload_verified"] = True
    del model
    gc.collect()
    torch.cuda.empty_cache()
    for name in ("holdout", "val"):
        results[name] = report(restored, enc, frames[name], name, output, cfg)
        save(output / "metrics.json", results)
    return results
