"""Build the private Kaggle code input from an explicit allowlist."""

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


def build():
    archive = Path("artifacts/kaggle_submission_code.zip")
    archive.parent.mkdir(exist_ok=True)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("src/__init__.py", "")
        for name in MODULES:
            z.write(f"src/{name}.py")
        for name in ("selected_config.json", "checkpoint_files.json"):
            z.write(Path("configs") / name, name)
        z.write("requirements-generative.txt")
    return archive


if __name__ == "__main__":
    print(build())
