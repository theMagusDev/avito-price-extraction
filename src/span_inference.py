"""One offline checkpoint at a time. The prediction API never needs targets."""

import json
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from . import ner, ner_training, qa, qa_training
from .span_artifacts import sha256, write_stream
from .span_decoder import compatible, decode

BATCH = {"base": 16, "mts": 16, "small": 32, "ner": 16}
FILES = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")


def restore_tokenizer(path):
    try:
        tok = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    except ValueError as exc:
        # Transformers 4 cannot resolve the class named by Transformers 5.
        cfg = json.loads((path / "tokenizer_config.json").read_text(encoding="utf8"))
        if cfg.get(
            "tokenizer_class"
        ) != "TokenizersBackend" or "TokenizersBackend" not in str(exc):
            raise
        tok = PreTrainedTokenizerFast(
            tokenizer_file=str(path / "tokenizer.json"),
            additional_special_tokens=cfg.get("extra_special_tokens", []),
            **{
                k: v
                for k, v in cfg.items()
                if k.endswith("_token") or k == "padding_side"
            },
        )
    if not tok.is_fast or tok.pad_token_id is None:
        raise ValueError("Fast tokenizer with padding required")
    return tok


def restore(name, checkpoint, device):
    path = Path(checkpoint)
    if name not in BATCH or not all((path / f).is_file() for f in FILES):
        raise ValueError(
            f"Expected a local best_checkpoint with {FILES} and a known model"
        )
    cfg = json.loads((path / "config.json").read_text(encoding="utf8"))
    is_ner = name == "ner"
    arch = "ModernBertFor" + ("TokenClassification" if is_ner else "QuestionAnswering")
    if (
        cfg["architectures"] != [arch]
        or cfg["hidden_size"] != (384 if name == "small" else 768)
        or (cfg["pad_token_id"] == 0) != (name == "mts")
        or (is_ner and cfg["id2label"] != {str(k): v for k, v in ner.LABELS.items()})
    ):
        raise ValueError("Wrong checkpoint architecture, vocabulary or labels")
    run = path.parent / "config.json"
    if run.exists():
        settings = json.loads(run.read_text(encoding="utf8"))
        if (
            settings.get("smoke")
            or settings.get("stress")
            or settings.get("mode", "full") != "full"
        ):
            raise ValueError("Expected trained weights, not a technical run")
    tok = restore_tokenizer(path)
    if tok.pad_token_id != cfg["pad_token_id"]:
        raise ValueError("Wrong tokenizer")
    loader = ner_training.load_model if is_ner else qa_training.load_model
    model = loader(str(path), None, device, "sdpa").eval()
    # from_pretrained may warn and initialize missing parameters. Never use them.
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as weights:
        if set(weights.keys()) != set(model.state_dict()):
            raise ValueError("Incomplete or unexpected checkpoint tensors")
    return model, tok


def predict_records(chats, name, model, tokenizer, batch_size=None, verify=False):
    """Stream records in input order, including for future unlabeled splits."""
    if set(chats) != {"chat_id", "messages", "vertical"} or not chats.chat_id.is_unique:
        raise ValueError("Pass unique unlabeled chats only")
    batch_size = BATCH[name] if batch_size is None else batch_size
    if batch_size < 1:
        raise ValueError("Invalid batch size")
    model.eval()
    for pos in range(0, len(chats), batch_size):
        examples = [
            qa.encode(r.chat_id, r.vertical, r.messages, "NONE", tokenizer, 512)
            for r in chats.iloc[pos : pos + batch_size].itertuples()
        ]
        inputs, _ = qa_training.collate(examples, tokenizer.pad_token_id)
        with (
            torch.inference_mode(),
            torch.autocast(
                model.device.type,
                dtype=torch.float16,
                enabled=model.device.type == "cuda",
            ),
        ):
            out = model(**{k: v.to(model.device) for k, v in inputs.items()})
        tensors = [out.logits] if name == "ner" else [out.start_logits, out.end_logits]
        arrays = [a.float().cpu().numpy() for a in tensors]
        for ex, *values in zip(examples, *arrays, strict=True):
            if name == "ner":
                row = decode(ex, bio=values[0])
            else:
                row = decode(ex, start=values[0], end=values[1])
            if verify:
                old = (
                    ner.decode(ex, *values, 10)
                    if name == "ner"
                    else qa.decode(ex, *values, 10)["free"]
                )
                if (
                    name == "ner"
                    and old.pop("best_tokens") != row["variants"]["max"]["best_tokens"]
                ):
                    raise RuntimeError("BIO length changed")
                if compatible(row) != old:
                    raise RuntimeError("Legacy decoder mismatch")
            yield row


def run(data, output, name, checkpoint, mode="smoke", batch_size=None, device=None):
    if mode not in ("smoke", "full"):
        raise ValueError("Use smoke or full")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if mode == "full" and device.type != "cuda":
        raise ValueError("Full experiments require CUDA")
    model, tok = restore(name, checkpoint, device)
    frames, _ = ner_training.splits(Path(data))
    folder = Path(output) / mode / name
    folder.mkdir(parents=True, exist_ok=False)
    provenance = {
        "checkpoint": {f: sha256(Path(checkpoint) / f) for f in FILES},
        "code": {
            f.name: sha256(f)
            for f in Path(__file__).parent.glob("*.py")
            if f.stem.startswith(("span_", "qa", "ner"))
            or f.stem in ("data", "candidates")
        },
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
        "device": str(device),
        "fp16": device.type == "cuda",
        "attention": "sdpa",
        "batch_size": BATCH[name] if batch_size is None else batch_size,
        "tokenizer": type(tok).__name__,
    }
    for split in ("holdout", "val"):
        chats = frames[split].drop(columns="target")
        if mode == "smoke":
            chats = chats.head(32)
        records = predict_records(chats, name, model, tok, batch_size, verify=True)
        meta = write_stream(folder, chats, records, name, split, mode, provenance)
        print(
            name, split, meta["n"], meta["bytes"], "bytes, legacy check OK", flush=True
        )
    return folder
