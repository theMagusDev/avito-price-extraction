"""Private, ordered, compressed prediction streams with verifiable provenance."""

import gzip
import hashlib
import json
from pathlib import Path

from .span_decoder import MODES


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def fingerprint(chats):
    h = hashlib.sha256()
    for row in chats.itertuples():
        content = [
            row.chat_id,
            row.vertical,
            [(m["side"], m["text"]) for m in row.messages],
        ]
        h.update((dumps(content) + "\n").encode())
    return h.hexdigest()


def contract(chats, model, split, mode):
    if not chats.chat_id.is_unique or chats.empty:
        raise ValueError("Expected nonempty unique chat IDs")
    return {
        "version": 1,
        "model": model,
        "split": split,
        "mode": mode,
        "n": len(chats),
        "inputs": fingerprint(chats),
        "columns": ["text", *MODES],
        "max_span": 10,
        "max_length": 512,
        "top_k": 10,
    }


def write_stream(folder, chats, records, model, split, mode, provenance):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = contract(chats, model, split, mode)
    path = folder / f"{split}.jsonl.gz"
    with gzip.open(path, "xt", encoding="utf8", compresslevel=3, newline="\n") as f:
        for idx, (chat_id, record) in enumerate(
            zip(chats.chat_id, records, strict=True), 1
        ):
            if record["chat_id"] != chat_id:
                raise ValueError("Prediction order mismatch")
            f.write(dumps(record) + "\n")
            if idx % 500 == 0:
                print(model, split, idx, len(chats), flush=True)
    meta.update(provenance=provenance, sha256=sha256(path), bytes=path.stat().st_size)
    (folder / f"{split}.json").write_text(dumps(meta), encoding="utf8")
    return meta


def read_stream(folder, chats, model, split, mode="full"):
    folder = Path(folder)
    path = folder / f"{split}.jsonl.gz"
    meta = json.loads((folder / f"{split}.json").read_text(encoding="utf8"))
    expected = contract(chats, model, split, mode)
    if any(meta.get(k) != v for k, v in expected.items()) or meta["sha256"] != sha256(
        path
    ):
        raise ValueError(f"{model}: incompatible or corrupt {split} stream")

    def records():
        with gzip.open(path, "rt", encoding="utf8") as f:
            for chat_id, line in zip(chats.chat_id, f, strict=True):
                r = json.loads(line)
                if (
                    r["chat_id"] != chat_id
                    or r["n_unique"] != len(r["full"])
                    or len({a[0] for a in r["full"]}) != r["n_unique"]
                    or any(
                        len(r["variants"][v]["top"]) != min(10, r["n_unique"])
                        for v in MODES
                    )
                ):
                    raise ValueError("Incomplete distribution or wrong chat")
                yield r

    return meta, records()
