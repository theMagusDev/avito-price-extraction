"""Stage 7 GPU path. No CUDA imports are needed by CPU assembly."""

import json
import time
import zlib

import pandas as pd
import torch
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoModelForQuestionAnswering,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from . import ner, qa
from .ensemble import aligned
from .generative import MODEL, REVISION, SYSTEM, Encoder, digest
from .generative_eval import greedy
from .generative_training import Config, load_base
from .qa_training import collate


def check_weights(path, expected):
    crc = 0
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            crc = zlib.crc32(block, crc)
    if crc != expected:
        raise ValueError(f"Checkpoint CRC mismatch: {path}")


def encoder(path, is_ner):
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if hasattr(config, "reference_compile"):
        config.reference_compile = False
    cls = AutoModelForTokenClassification if is_ner else AutoModelForQuestionAnswering
    if config.num_labels != (3 if is_ner else 2) or (
        is_ner and config.id2label != ner.LABELS
    ):
        raise ValueError("Unexpected classification labels")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    if not tok.is_fast or tok.pad_token_id != config.pad_token_id:
        raise ValueError("Expected the checkpoint's fast tokenizer")
    # All four archives contain complete, unsharded F32 state dicts, including
    # head.dense, head.norm and classifier. Strict loading forbids missing layers.
    model = cls.from_config(config, attn_implementation="sdpa")
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    if model.config._attn_implementation != "sdpa":
        raise RuntimeError("Expected SDPA")
    return model.eval().to("cuda:0"), tok


@torch.inference_mode()
def spans(model, tok, batch, is_ner, max_span):
    inputs, _ = collate(batch, tok.pad_token_id)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(**{k: v.to(model.device) for k, v in inputs.items()})
    if is_ner:
        return [
            ner.decode(e, a, max_span)
            for e, a in zip(batch, out.logits.float().cpu().numpy(), strict=True)
        ]
    start, end = (t.float().cpu().numpy() for t in (out.start_logits, out.end_logits))
    return [
        qa.decode(e, a, b, max_span)["free"]
        for e, a, b in zip(batch, start, end, strict=True)
    ]


def qwen(path, snapshot, settings):
    from peft import PeftModel, get_peft_model_state_dict

    saved = json.loads((path / "config.json").read_text(encoding="utf8"))["settings"]
    tok = AutoTokenizer.from_pretrained(
        MODEL if snapshot is None else str(snapshot),
        revision=REVISION if snapshot is None else None,
        local_files_only=snapshot is not None,
        trust_remote_code=False,
    )
    expected = {
        "system": SYSTEM,
        "template_sha": digest([tok.chat_template]),
        "model": MODEL,
        "revision": REVISION,
        "context": settings["context"],
        "max_new": settings["max_new"],
        "eval_batch": settings["batch"],
    }
    if any(saved[k] != v for k, v in expected.items()):
        raise ValueError("Stage 5 prompt, template or model mismatch")
    base = load_base(Config(checkpointing=False), snapshot=snapshot)
    adapter = path / "adapter"
    model = PeftModel.from_pretrained(
        base, str(adapter), is_trainable=False, local_files_only=True
    ).eval()
    actual = get_peft_model_state_dict(model, save_embedding_layers=False)
    weights = load_file(str(adapter / "adapter_model.safetensors"))
    if actual.keys() != weights.keys() or not all(
        torch.equal(actual[k].detach().cpu(), v) for k, v in weights.items()
    ):
        raise RuntimeError("Incomplete LoRA restore")
    return model, tok


def infer(name, path, chats, settings, snapshot):
    start = time.perf_counter()
    print(f"{name}: loading", flush=True)
    is_qwen = name == "qwen_sft"
    file = "adapter/adapter_model.safetensors" if is_qwen else "model.safetensors"
    check_weights(path / file, settings["weights_crc32"])
    context = settings["context"]
    if is_qwen:
        model, tok = qwen(path, snapshot, settings)
        examples = Encoder(tok, context, settings["max_new"]).frame(chats)
        examples.sort(key=lambda e: len(e.prompt))
    else:
        is_ner = name == "ner_1024"
        model, tok = encoder(path, is_ner)
        # NONE only fills the unused supervision slot in qa.Example.
        examples = [
            qa.encode(r.chat_id, r.vertical, r.messages, "NONE", tok, context)
            for r in chats.itertuples()
        ]
    rows = []
    size = settings["batch"]
    for i in range(0, len(examples), size):
        batch = examples[i : i + size]
        rows.extend(
            greedy(model, tok, batch, settings["max_new"])
            if is_qwen
            else spans(model, tok, batch, is_ner, settings["max_span"])
        )
        if len(rows) % 256 == 0 or len(rows) == len(chats):
            elapsed = time.perf_counter() - start
            print(
                f"{name}: {len(rows)}/{len(chats)} {elapsed:.1f}s "
                f"{len(rows) / elapsed:.2f} chats/s peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB",
                flush=True,
            )
    frame = aligned(chats, pd.DataFrame(rows))
    return frame if is_qwen else qa.apply_threshold(frame, settings["threshold"])
