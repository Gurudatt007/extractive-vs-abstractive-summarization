"""Blinded manual faithfulness annotation.

Step 1, create the blinded items:
    python src/annotation.py make --systems led bilstm --n 20
  -> annotation/items/item_01.md ... (summary, reference abstract, full article)
  -> annotation/labels_A.csv        (annotator A fills this in)
  -> annotation/labels_B.csv        (annotator B fills this in)
  -> annotation/key.json            (which system wrote which item; don't open until done)

Step 2, each annotator fills the "label" column of their own file with one of:
    faithful | minor | major
  (separate files, so two people pushing labels never causes a git conflict)

Step 3, score:
    python src/annotation.py score
  -> label counts per system for each annotator, plus Cohen's kappa
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "abstractive"))
from common import get_test_ids, load_pubmed  # noqa: E402

LABELS = ["faithful", "minor", "major"]
GUIDELINES = """# Annotation guidelines (about 3 minutes per item)

Judge the SUMMARY against the ARTICLE (the reference abstract is a quick guide,
but check doubtful claims in the article itself). You don't know which model
wrote the summary; please don't try to guess.

- faithful: every statement is supported by the article.
- minor: a small unsupported or imprecise detail that does not change the main
  findings (e.g. slightly wrong number, overstated wording, an extracted sentence
  that is a bit misleading out of context, dangling reference like "these patients").
- major: contradicts the article, invents a finding, number, drug, or population,
  or changes the main conclusion.

Judge faithfulness only, not fluency or coverage. Use the notes column for the
specific error so we can quote examples in the report.
"""


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def make(args):
    ds = load_pubmed("test")
    test_ids = get_test_ids(test_size=len(ds))
    preds = {}
    for system in args.systems:
        with open(f"outputs/{system}.jsonl") as f:
            preds[system] = {r["id"]: r["summary"] for r in map(json.loads, f) if r}
    common_ids = [i for i in test_ids if all(i in preds[s] for s in args.systems)]
    rng = random.Random(args.seed)
    chosen = rng.sample(common_ids, args.n)

    # Each system is judged on the same articles, then everything is shuffled.
    items = [(s, i) for i in chosen for s in args.systems]
    rng.shuffle(items)

    os.makedirs("annotation/items", exist_ok=True)
    key = {}
    for k, (system, i) in enumerate(items, 1):
        item = f"item_{k:02d}"
        key[item] = {"system": system, "id": i}
        # Same layout for every system, so the line breaks don't reveal the system.
        summary = " ".join(preds[system][i].split())
        with open(f"annotation/items/{item}.md", "w", encoding="utf-8") as f:
            f.write(f"# {item}\n\n## Summary to judge\n\n{summary}\n\n"
                    f"## Reference abstract\n\n{ds[i]['abstract']}\n\n"
                    f"## Article\n\n{ds[i]['article']}\n")
    with open("annotation/key.json", "w") as f:
        json.dump(key, f, indent=2)
    for annotator in ["A", "B"]:
        with open(f"annotation/labels_{annotator}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item", "label", "notes"])
            for item in sorted(key):
                w.writerow([item, "", ""])
    with open("annotation/GUIDELINES.md", "w") as f:
        f.write(GUIDELINES)
    print(f"Created {len(items)} items ({args.n} articles x {len(args.systems)} systems) in annotation/")


def read_labels(annotator):
    path = f"annotation/labels_{annotator}.csv"
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["item"]: r["label"].strip().lower() for r in csv.DictReader(f)
                if r["label"].strip().lower() in LABELS}


def score(_args):
    with open("annotation/key.json") as f:
        key = json.load(f)
    labels = {a: read_labels(a) for a in ["A", "B"]}

    for annotator, lab in labels.items():
        counts = {}
        for item, label in lab.items():
            counts.setdefault(key[item]["system"], Counter())[label] += 1
        print(f"\nAnnotator {annotator} ({len(lab)} items labeled):")
        for system, c in sorted(counts.items()):
            total = sum(c.values())
            parts = ", ".join(f"{x} {c[x]} ({100 * c[x] / total:.0f}%)" for x in LABELS)
            print(f"  {system:<10} n={total:<3} {parts}")

    shared = sorted(set(labels["A"]) & set(labels["B"]))
    if shared:
        a = [labels["A"][i] for i in shared]
        b = [labels["B"][i] for i in shared]
        agree = 100 * sum(x == y for x, y in zip(a, b)) / len(shared)
        print(f"\nAgreement on {len(shared)} items: {agree:.0f}% | Cohen's kappa = {cohen_kappa(a, b):.2f}")
        disagreements = [i for i, x, y in zip(shared, a, b) if x != y]
        if disagreements:
            print("Disagreements (discuss these together):", ", ".join(disagreements))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--systems", nargs="+", default=["led", "bilstm"])
    m.add_argument("--n", type=int, default=20, help="articles per system")
    m.add_argument("--seed", type=int, default=7)
    sub.add_parser("score")
    args = p.parse_args()
    make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    main()
