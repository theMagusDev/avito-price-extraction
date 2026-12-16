"""Build the private Kaggle code input from an explicit allowlist."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

MODULES = (
    "submission",
    "submission_models",
    "final_ensemble",
    "ensemble",
    "metrics",
    "data",
    "candidates",
    "qa",
    "qa_training",
    "ner",
    "generative",
    "generative_eval",
    "generative_training",
)


def trained_configs(root):
    """Bind a private copy of the same voting rule to freshly trained files."""
    cfg = json.loads(Path("configs/selected_config.json").read_text(encoding="utf8"))
    files = json.loads(Path("configs/checkpoint_files.json").read_text(encoding="utf8"))
    for name in cfg["models"]:
        original = cfg["checkpoints"][name]
        run = (root / original["checkpoint"]).parent
        saved = run / "config.json"
        meta = json.loads(saved.read_text(encoding="utf8"))
        if name == "qwen_sft":
            folder = run
            weights = folder / "adapter/adapter_model.safetensors"
            s = meta["settings"]
            identity = s["model"], s["revision"], s["context"]
            full = (
                meta["mode"] == "sft"
                and not meta.get("partial")
                and meta.get("max_steps") is None
                and meta.get("fit_size") is None
                and s["max_new"] == 24
                and s["eval_batch"] == 8
            )
        else:
            folder = run / "best_checkpoint"
            weights = folder / "model.safetensors"
            origin = meta.get("origin", meta)
            identity = origin["source"], origin["commit"], meta["max_length"]
            full = meta["max_span"] == 10 and (
                meta["mode"] == "full"
                if name == "ner_1024"
                else not meta["smoke"] and not meta["stress"]
            )
        if not full or identity != (original["model"], original["revision"], 1024):
            raise ValueError(
                f"{name}: expected the full 1024 run at the pinned revision"
            )
        crc = 0
        with weights.open("rb") as stream:
            while block := stream.read(8 << 20):
                crc = zlib.crc32(block, crc)
        if not weights.stat().st_size:
            raise ValueError(f"{name}: empty checkpoint")
        files[name] = {
            k: hashlib.sha256((folder / k).read_bytes()).hexdigest()
            for k in files[name]
        }
        original.update(
            weights_crc32=crc,
            config_sha256=hashlib.sha256(saved.read_bytes()).hexdigest(),
        )
        original.pop("archive")
        original.pop("environment")
    cfg["retrained"] = True
    return {"selected_config.json": cfg, "checkpoint_files.json": files}


def build(trained_root=None):
    configs = trained_configs(trained_root) if trained_root else None
    archive = Path("artifacts") / (
        "kaggle_submission_retrained.zip" if configs else "kaggle_submission_code.zip"
    )
    archive.parent.mkdir(exist_ok=True)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("src/__init__.py", "")
        for name in MODULES:
            z.write(f"src/{name}.py")
        for name in ("selected_config.json", "checkpoint_files.json"):
            if configs:
                z.writestr(name, json.dumps(configs[name], indent=2))
            else:
                z.write(Path("configs") / name, name)
        z.write("requirements-generative.txt")
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trained-root", type=Path, help="Parent of the new artifacts/ directory"
    )
    print(build(parser.parse_args().trained_root))
