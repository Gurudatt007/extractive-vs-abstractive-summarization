"""Build the submission archive Team112.FinalProject.zip from the project folder.

Usage (from the project root, after the checks in README.md):
    python make_submission.py

Includes the code, tests, report, outputs, results, annotation material, the trained
BiLSTM (checkpoints/bilstm/best.pt) and the demo example. Leaves out the virtual
environment, caches, LED checkpoints (hosted on the Hugging Face Hub) and the
regenerable data caches (SciBERT embeddings, oracle labels).
"""
import os
import sys
import zipfile

NAME = "Team112.FinalProject"
REQUIRED = [
    "demo.py", "README.md", "requirements.txt",
    "checkpoints/bilstm/best.pt",
    "examples/article_5434.txt", "examples/reference_5434.txt",
    "data/test_ids.json", "outputs/led.jsonl", "outputs/bilstm.jsonl", "results/metrics.csv",
]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
             "emb", "oracle", "demo"}             # data/emb, data/oracle, outputs/demo
SKIP_EXT = {".pyc", ".zip", ".aux", ".log", ".out", ".tmp"}


def include(path):
    parts = path.replace("\\", "/").split("/")
    if parts[0] == "checkpoints":                # only the small BiLSTM checkpoint
        return path.replace("\\", "/") == "checkpoints/bilstm/best.pt"
    if any(p in SKIP_DIRS for p in parts[:-1]):
        return False
    return os.path.splitext(path)[1] not in SKIP_EXT


def main():
    missing = [f for f in REQUIRED if not os.path.exists(f)]
    # The final report: any PDF in report/ (e.g. report/Team112_Final_Report.pdf).
    if not (os.path.isdir("report") and any(f.lower().endswith(".pdf") for f in os.listdir("report"))):
        missing.append("report/<final report>.pdf")
    if missing:
        sys.exit("Missing required files (see README.md, 'Before submitting'):\n  " + "\n  ".join(missing))

    files = []
    for root, dirs, names in os.walk("."):
        dirs[:] = [d for d in dirs if d not in {".git", ".venv", "venv", "__pycache__", ".pytest_cache"}]
        for n in names:
            rel = os.path.relpath(os.path.join(root, n), ".")
            if include(rel):
                files.append(rel)

    out = f"{NAME}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            z.write(f, os.path.join(NAME, f))
    print(f"Wrote {out}: {len(files)} files, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
