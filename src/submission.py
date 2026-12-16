"""Stage 7. Explicit prediction reuse, frozen Stage 6C voting and CSV checks."""

import gc
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .data import read_split
from .ensemble import read_csv
from .final_ensemble import LONG, Q, features, load_final_ensemble, predict_final
from .metrics import score

MODELS = (*LONG, Q)
BATCH = dict.fromkeys(MODELS, 8) | {"vk_small_1024": 16}
COUNTS = {"test": 3349, "val": 3621}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def frozen(path):
    cfg = load_final_ensemble(path)
    if (
        cfg["method"] != "1024q_zero"
        or cfg["models"] != list(MODELS)
        or cfg["weights"] != [1] * 5
        or cfg["fallback"] != LONG[0]
        or cfg["rule"] != "majority"
        or cfg["thresholds"] != dict.fromkeys(LONG, 0)
        or any(cfg["checkpoints"][m]["max_length"] != 1024 for m in MODELS)
    ):
        raise ValueError("Expected frozen 1024q_zero")
    return cfg


def load_chats(path, split="test"):
    frame = read_split(path, test=split == "test", with_messages=True)
    if frame.empty or not frame.chat_id.is_unique:
        raise ValueError("Empty input or duplicate IDs")
    return frame[["chat_id", "vertical", "messages"]]


def write_answer(path, chats, answers):
    if (
        list(answers) != ["chat_id", "target_price"]
        or not chats.chat_id.is_unique
        or chats.empty
        or answers.chat_id.tolist() != chats.chat_id.tolist()
        or not all(isinstance(v, str) and v.strip() for v in answers.chat_id)
        or not all(
            isinstance(v, str)
            and v.strip()
            and v.casefold() != "nan"
            and (v.casefold() != "none" or v == "NONE")
            for v in answers.target_price
        )
    ):
        raise ValueError("Invalid submission columns, IDs or prices")
    tmp = path.with_suffix(".tmp")
    answers.to_csv(tmp, index=False, encoding="utf8", lineterminator="\r\n")
    if not read_csv(tmp).equals(answers.reset_index(drop=True)):
        raise ValueError("CSV round trip changed the submission")
    tmp.replace(path)


def environment(gpu):
    packages = ["numpy", "pandas", "scikit-learn", "joblib"]
    info = {"python": platform.python_version(), "gpu": None}
    if gpu:
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (
            7,
            5,
        ):
            raise RuntimeError("Select a Tesla T4 or newer")
        torch.cuda.set_device(0)
        info.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
        packages.extend(
            [
                "torch",
                "transformers",
                "tokenizers",
                "peft",
                "accelerate",
                "bitsandbytes",
                "huggingface-hub",
                "safetensors",
                "jinja2",
            ]
        )
    info["versions"] = {p: version(p) for p in packages}
    return info


class Submission:
    def __init__(
        self,
        *,
        mode,
        source,
        config,
        work,
        checkpoints=None,
        reuse=None,
        snapshot=None,
        split="test",
    ):
        if mode not in ("smoke", "full", "assemble") or split not in COUNTS:
            raise ValueError("Invalid mode or split")
        self.mode, self.split, self.source = mode, split, source
        self.snapshot = snapshot
        self.checkpoints = checkpoints or {}
        self.reuse = reuse or {}
        if (
            not set(self.reuse) <= set(MODELS)
            or (mode == "assemble" and set(self.reuse) != set(MODELS))
            or (mode == "smoke" and self.reuse)
        ):
            raise ValueError("Invalid reuse map or missing model")
        self.cfg = frozen(config)
        self.chats = load_chats(source, split)
        if len(self.chats) != COUNTS[split]:
            raise ValueError(f"Expected {COUNTS[split]} rows")
        self.out = (
            work
            / "artifacts"
            / "submission"
            / (mode if split == "test" else f"val_{mode}")
        )
        if mode == "smoke":
            lengths = self.chats.messages.map(
                lambda ms: sum(len(m["text"]) for m in ms)
            )
            longest = lengths.nlargest(16).index
            sample = self.chats.drop(longest).sample(32, random_state=42).index
            self.chats = self.chats.loc[longest.union(sample)].reset_index(drop=True)
            self.answer = self.out / "smoke_answer.csv"
        elif split == "val":
            self.answer = self.out / "validation_answer.csv"
        else:
            self.answer = work / "answer.csv"
        self.out.mkdir(parents=True, exist_ok=True)
        self.identity = {
            "input_sha256": sha(source),
            "ensemble_sha256": sha(config),
            "rows": len(self.chats),
            "split": split,
            "smoke": mode == "smoke",
        }
        self.settings = {}
        self.files = {}
        self.timings = []
        fingerprints = json.loads(config.with_name("checkpoint_files.json").read_text())
        for name in MODELS:
            settings = {
                "context": 1024,
                "batch": BATCH[name],
                "attention": "sdpa",
                "precision": "fp16 AMP",
                "weights_crc32": self.cfg["checkpoints"][name]["weights_crc32"],
                "files": fingerprints[name],
            }
            if name == Q:
                settings.update(
                    decoder="Stage5 greedy checked",
                    max_new=24,
                    thinking=False,
                    quantization="NF4 double",
                    revision=self.cfg["checkpoints"][name]["revision"],
                )
            else:
                settings.update(decoder="free", max_span=10, threshold=0)
            self.settings[name] = settings
            if name in self.reuse:
                self.verify(name, Path(self.reuse[name]))
            else:
                self.check_checkpoint(name)
        env = environment(len(self.reuse) < len(MODELS))
        save_json(self.out / "environment.json", env)
        save_json(
            self.out / "config.json",
            dict(mode=mode, **self.identity, models=self.settings),
        )
        print(env, mode, split, len(self.chats), "chats")

    def check_checkpoint(self, name):
        if name not in self.checkpoints:
            raise ValueError(f"Missing checkpoint: {name}")
        root = self.checkpoints[name]
        for file, expected in self.settings[name]["files"].items():
            if sha(root / file) != expected:
                raise ValueError(f"{name}: wrong {file}")
        weights = (
            "adapter/adapter_model.safetensors" if name == Q else "model.safetensors"
        )
        if not (root / weights).is_file():
            raise FileNotFoundError(root / weights)

    def metadata(self, name, path):
        return dict(
            **self.identity,
            model=name,
            inference=self.settings[name],
            csv_sha256=sha(path),
        )

    def verify(self, name, path):
        saved = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if saved != self.metadata(name, path):
            raise ValueError(f"{name}: stale or incomplete predictions")
        frame = read_csv(path)
        if frame.chat_id.tolist() != self.chats.chat_id.tolist():
            raise ValueError(f"{name}: ID order or coverage mismatch")
        features(self.chats, {name: frame})

    def store(self, name, frame):
        path = self.out / f"{name}_predictions.csv"
        tmp = path.with_suffix(".tmp")
        frame.to_csv(tmp, index=False, encoding="utf8", lineterminator="\r\n")
        tmp.replace(path)
        save_json(path.with_suffix(".json"), self.metadata(name, path))
        self.verify(name, path)
        return path

    def run(self, name):
        start = time.perf_counter()
        peak = 0
        if name in self.reuse:
            path = Path(self.reuse[name])
            self.verify(name, path)
            print(name, "verified", len(self.chats))
        else:
            import torch

            from .submission_models import infer

            torch.cuda.reset_peak_memory_stats()
            try:
                frame = infer(
                    name,
                    self.checkpoints[name],
                    self.chats,
                    self.settings[name],
                    self.snapshot,
                )
                path = self.store(name, frame)
                peak = torch.cuda.max_memory_allocated() / 2**20
            finally:
                gc.collect()
                torch.cuda.empty_cache()
        self.files[name] = path
        elapsed = time.perf_counter() - start
        self.timings.append(
            {
                "model": name,
                "reused": name in self.reuse,
                "seconds": elapsed,
                "chats_s": len(self.chats) / elapsed,
                "peak_MiB": peak,
            }
        )
        pd.DataFrame(self.timings).to_csv(self.out / "timings.csv", index=False)

    def assemble(self):
        if set(self.files) != set(MODELS):
            raise ValueError("All five verified models are required")
        for name, path in self.files.items():
            self.verify(name, path)
        return predict_final(self.cfg, self.chats, self.files)

    def finish(self, answers):
        if sha(self.source) != self.identity["input_sha256"]:
            raise ValueError("Input changed during inference")
        write_answer(self.answer, self.chats, answers)
        checks = {
            "rows": len(answers),
            "exact_roundtrip": True,
            "ordered_unique_ids": True,
        }
        if self.split == "val" and self.mode != "smoke":
            checks["macro_f1"] = score(read_split(self.source), answers)[0]
        save_json(self.out / "validation_checks.json", checks)
        save_json(
            self.out / "manifest.json",
            dict(
                **self.identity,
                answer_sha256=sha(self.answer),
                predictions={m: sha(p) for m, p in self.files.items()},
            ),
        )
        print(self.answer, checks)
        return checks
