"""Greedy decoding with raw model probabilities, no text repair."""

import json
import math
import re
import time

import pandas as pd
import torch

from .generative import collate, contains, decode
from .metrics import score


def synchronize(device, *, reset=False):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        if reset:
            torch.cuda.reset_peak_memory_stats(device)


def memory(device):
    if device.type != "cuda":
        return {}
    return {
        "peak_allocated_MiB": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved(device) / 2**20,
        "free_MiB": torch.cuda.mem_get_info(device)[0] / 2**20,
    }


def prediction(ex, tok, tokens, logps, none_logp):
    eos = tokens[-1] == tok.eos_token_id
    body = tokens[:-1] if eos else tokens
    raw = decode(tok, body)
    special = set(tok.get_added_vocab().values()) | set(tok.all_special_ids)
    invalid_token = bool(special.intersection(body)) or any(t >= len(tok) for t in body)
    absent = raw != "NONE" and not contains(raw, ex.buyers)
    bad_format = (
        not eos
        or invalid_token
        or not raw.strip()
        or raw != raw.strip()
        or raw.endswith("?")
        or "\n" in raw
        or "\r" in raw
        or (raw.casefold() == "none" and raw != "NONE")
        or raw.startswith(('"', "'", "«", "“", "`", "{", "["))
        or bool(
            re.match(
                r"^(?:за|до|максимум)\s|^(?:ответ|цена|answer|price)\s*:",
                raw,
                re.IGNORECASE,
            )
        )
    )
    ok = not absent and not bad_format
    logp = math.fsum(logps)
    return {
        "chat_id": ex.chat_id,
        "raw_response": raw,
        "generated_ids": json.dumps(tokens),
        "target_price": raw if ok else "NONE",
        "contract_ok": ok,
        "format_error": bad_format,
        "absent_from_buyer": absent,
        "absent_from_visible": raw != "NONE" and not contains(raw, ex.visible),
        "prompt_truncated": ex.truncated,
        "generation_truncated": not eos,
        "prompt_tokens": len(ex.prompt),
        "generated_tokens": len(body),
        "generated_chars": len(raw),
        "logp_none": none_logp,
        "p_none": math.exp(none_logp),
        "logp_generated": logp,
        "mean_logp": logp / len(tokens),
        "min_logp": min(logps),
        "p_generated_price": math.exp(logp) if ok and raw != "NONE" else None,
    }


@torch.inference_mode()
def greedy(model, tok, batch, max_new):
    model.eval()
    device = model.device
    inputs, _ = collate(batch, tok.pad_token_id, device, training=False)
    mask = inputs["attention_mask"]
    (none,) = tok.encode("NONE", add_special_tokens=False)
    eos = tok.eos_token_id
    cache = None

    def forward(**kwargs):
        nonlocal cache
        with torch.autocast(
            device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            out = model(
                **kwargs, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
        cache = out.past_key_values
        logits = out.logits[:, -1].float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite generation logits")
        return logits.log_softmax(-1)

    def step(ids, attention):
        return forward(
            input_ids=ids[:, None],
            attention_mask=attention,
            position_ids=attention.sum(-1, keepdim=True) - 1,
        )

    scores = forward(**inputs)
    ones = torch.ones_like(mask[:, :1])
    # Exact token path NONE + im_end, even if the greedy path starts with a price.
    branch = step(torch.full_like(ones[:, 0], none), torch.cat([mask, ones], 1))
    none_logp = scores[:, none] + branch[:, eos]
    cache.crop(-1)
    done = torch.zeros(len(batch), device=device, dtype=torch.bool)
    tokens, logps = [], []
    for i in range(max_new):
        values, ids = scores.max(-1)
        tokens.append(ids)
        logps.append(values)
        done |= ids.eq(eos)
        if done.all() or i + 1 == max_new:
            break
        mask = torch.cat([mask, ones], 1)
        scores = step(ids, mask)

    results = []
    for ex, row, probs, null in zip(
        batch,
        torch.stack(tokens, 1).tolist(),
        torch.stack(logps, 1).tolist(),
        none_logp.tolist(),
    ):
        n = row.index(eos) + 1 if eos in row else len(row)
        results.append(prediction(ex, tok, row[:n], probs[:n], null))
    return results


def evaluate(gold, predictions):
    if len(predictions) != len(gold) or set(predictions.chat_id) != set(gold.chat_id):
        raise ValueError("Prediction ID mismatch")
    result = {}
    truth = gold.set_index("chat_id").target
    for name, column in [("raw", "raw_response"), ("checked", "target_price")]:
        pred = predictions.set_index("chat_id")[column].reindex(truth.index)
        # The shared scorer rejects empty fields. Charge each as an incorrect P,
        # including against NONE. Never substitute a refusal in the raw policy.
        invalid = "<INVALID_EMPTY>"
        if truth.eq(invalid).any():
            raise ValueError("Invalid sentinel collision")
        scored = pred.where(pred.str.strip().ne(""), invalid).rename("target_price")
        macro, table = score(gold, scored.reset_index())
        result[name] = {
            "macro_f1": macro,
            "verticals": table.to_dict("index"),
            "false_none": int((pred.eq("NONE") & truth.ne("NONE")).sum()),
            "extra": int((pred.ne("NONE") & truth.eq("NONE")).sum()),
            "wrong_price": int(
                (pred.ne("NONE") & truth.ne("NONE") & pred.ne(truth)).sum()
            ),
        }
    flags = [
        "format_error",
        "absent_from_buyer",
        "absent_from_visible",
        "prompt_truncated",
        "generation_truncated",
        "contract_ok",
    ]
    result["diagnostics"] = {
        col: {
            "count": int(predictions[col].sum()),
            "rate": float(predictions[col].mean()),
        }
        for col in flags
    }
    n = int(predictions.raw_response.ne("NONE").sum())
    result["non_none"] = n
    result["absent_rate_given_non_none"] = (
        int(predictions.absent_from_buyer.sum()) / n if n else None
    )
    return result


def predict(model, tok, examples, batch_size, max_new, *, warmup=True):
    ordered = sorted(examples, key=lambda e: len(e.prompt))
    if warmup:
        greedy(model, tok, ordered[:batch_size], max_new)
    synchronize(model.device, reset=True)
    start = time.perf_counter()
    rows = []
    for i in range(0, len(ordered), batch_size):
        rows.extend(greedy(model, tok, ordered[i : i + batch_size], max_new))
    synchronize(model.device)
    elapsed = time.perf_counter() - start
    df = (
        pd.DataFrame(rows)
        .set_index("chat_id")
        .loc[[e.chat_id for e in examples]]
        .reset_index()
    )
    return df, dict(
        seconds=elapsed,
        rows=len(df),
        chats_s=len(df) / elapsed,
        tokens_s=float(
            (df.generated_tokens + ~df.generation_truncated).sum() / elapsed
        ),
        **memory(model.device),
    )
