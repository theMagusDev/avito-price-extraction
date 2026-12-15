"""Build the private Kaggle code bundle from an explicit source allowlist."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

MODULES = (
    "candidates",
    "data",
    "metrics",
    "qa",
    "qa_training",
    "ner",
    "ner_eval",
    "ner_training",
    "span_decoder",
    "span_artifacts",
    "span_inference",
)


def build(root=Path(".")):
    notebook = root / "06b_span_inference.ipynb"
    if any(
        c.get("outputs")
        for c in json.loads(notebook.read_text(encoding="utf8"))["cells"]
    ):
        raise ValueError("Clear notebook outputs before packaging")
    output = root / "artifacts/kaggle_span_code.zip"
    output.parent.mkdir(exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as z:
        for module in MODULES:
            path = f"src/{module}.py"
            z.write(root / path, path)
        z.write(notebook, notebook.name)
    return output


if __name__ == "__main__":
    print(build())
