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
    clean = json.loads(notebook.read_text(encoding="utf8"))
    for cell in clean["cells"]:
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
    clean["metadata"].pop("widgets", None)
    output = root / "artifacts/kaggle_span_code.zip"
    output.parent.mkdir(exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as z:
        for module in MODULES:
            path = f"src/{module}.py"
            z.write(root / path, path)
        z.writestr(notebook.name, json.dumps(clean, ensure_ascii=False))
    return output


if __name__ == "__main__":
    print(build())
