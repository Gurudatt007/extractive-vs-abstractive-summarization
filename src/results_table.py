"""Combined results: manual annotation per system + one table with every metric.

Usage (from the project root; re-run whenever labels or results change):
    python src/results_table.py

Reads:
    annotation/labels_A.csv, annotation/labels_B.csv    the two annotators' labels
    annotation/labels_final.csv                         optional: adjudicated labels (same columns)
    annotation/key.json                                 item -> system (local only, git-ignored)
    results/metrics.csv, results/summac.csv

Writes:
    results/annotation_agreement.csv   items, % agreement, Cohen's kappa, disagreements (no key needed)
    results/annotation.csv             label counts and % per system for A, B and final (needs the key)
    results/results_table.md           ROUGE, BERTScore, length, SummaC and manual labels in one table
"""
import csv
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from annotation import LABELS, cohen_kappa  # noqa: E402

ORDER = ["lead_k", "tfidf", "bilstm", "led", "oracle"]
NAME = {"lead_k": "Lead-7", "tfidf": "TF-IDF", "bilstm": "BiLSTM (extractive)",
        "led": "LED (abstractive)", "oracle": "Oracle (upper bound)"}


def read_labels(path):
    """Read one annotator's labels CSV into {item: label}, keeping only valid labels."""
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["item"]: r["label"].strip().lower() for r in csv.DictReader(f)
                if r["label"].strip().lower() in LABELS}


def read_rows(path):
    """Read a per-system results CSV into {system: row}; empty dict if missing."""
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {r["system"]: r for r in csv.DictReader(f)}


def agreement(a, b):
    """Agreement % and Cohen's kappa between two annotators on their shared items.

    Also writes results/annotation_agreement.csv and lists the items they disagree on."""
    shared = sorted(set(a) & set(b))
    la, lb = [a[i] for i in shared], [b[i] for i in shared]
    n = len(shared)
    row = {"items": n,
           "agreement_pct": round(100 * sum(x == y for x, y in zip(la, lb)) / n, 1) if n else "",
           "cohen_kappa": round(cohen_kappa(la, lb), 3) if n else "",
           "disagreements": " ".join(i for i in shared if a[i] != b[i])}
    with open("results/annotation_agreement.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print(f"Wrote results/annotation_agreement.csv  ({n} items, {row['agreement_pct']}% agree, "
          f"kappa {row['cohen_kappa']})")
    return row


def per_system(labels, key_path):
    """labels: {annotator: {item: label}} -> {(annotator, system): Counter}"""
    with open(key_path) as f:
        key = json.load(f)
    counts = {}
    for annotator, lab in labels.items():
        for item, label in lab.items():
            counts.setdefault((annotator, key[item]["system"]), Counter())[label] += 1
    with open("results/annotation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["annotator", "system", "n"] + LABELS + [f"pct_{x}" for x in LABELS])
        for (annotator, system), c in sorted(counts.items()):
            n = sum(c.values())
            w.writerow([annotator, system, n] + [c[x] for x in LABELS]
                       + [round(100 * c[x] / n, 1) for x in LABELS])
    print("Wrote results/annotation.csv")
    return counts


def table(metrics, summac, counts, ann_row, final_name):
    """Write results/results_table.md: every metric, SummaC and the manual labels per system."""
    systems = [s for s in ORDER if s in metrics or s in summac]
    annotated = sorted({s for (_, s) in counts})
    head = ["System", "ROUGE-1", "ROUGE-2", "ROUGE-Lsum", "BERTScore", "Words", "Novel bigrams %",
            "SummaC", "SummaC flagged %"]
    ann_cols = []
    if counts:
        for who in ["A", "B"] + ([final_name] if final_name else []):
            if any(k[0] == who for k in counts):
                ann_cols.append(who)
                head += [f"Faithful / minor / major % ({'annotator ' + who if who in 'AB' else who})"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s in systems:
        m, z = metrics.get(s, {}), summac.get(s, {})
        cells = [NAME[s]] + [m.get(c, "") for c in
                             ["rouge1", "rouge2", "rougeLsum", "bertscore_f1", "avg_words", "novel_bigrams"]]
        cells += [z.get("summac_mean", ""), z.get("pct_flagged", "")]
        for who in ann_cols:
            c = counts.get((who, s))
            cells.append(" / ".join(f"{100 * c[x] / sum(c.values()):.0f}" for x in LABELS) if c else "–")
        lines.append("| " + " | ".join(str(x) for x in cells) + " |")

    n_m = next(iter(metrics.values()))["n"] if metrics else "?"
    n_z = next(iter(summac.values()))["n"] if summac else "?"
    notes = [f"ROUGE, BERTScore (rescaled F1 × 100) and length on {n_m} test articles; "
             f"SummaC-ZS on {n_z}. Flagged = at least one summary sentence scores below 0."]
    if ann_row and ann_row["items"]:
        per = (f"{ann_row['items'] // len(annotated)} articles × {len(annotated)} systems"
               if annotated else f"{ann_row['items']} items")
        notes.append(f"Manual faithfulness labels: {per}, blind to system. Inter-annotator agreement "
                     f"{ann_row['agreement_pct']}%, Cohen's κ = {ann_row['cohen_kappa']} "
                     "(before adjudication).")
    if not counts:
        notes.append("Per-system manual labels need annotation/key.json (local only); "
                     "re-run this script once it is in place.")
    with open("results/results_table.md", "w") as f:
        f.write("# Results\n\n" + "\n".join(lines) + "\n\n" + "\n\n".join(notes) + "\n")
    print("Wrote results/results_table.md")


def main():
    os.makedirs("results", exist_ok=True)
    labels = {w: read_labels(f"annotation/labels_{w}.csv") for w in ["A", "B"]}
    final = read_labels("annotation/labels_final.csv")
    if final:
        labels["final"] = final
    ann_row = agreement(labels["A"], labels["B"]) if labels["A"] and labels["B"] else None

    key_path = os.environ.get("ANNOTATION_KEY", "annotation/key.json")
    counts = {}
    if os.path.exists(key_path):
        counts = per_system(labels, key_path)
    else:
        print(f"No {key_path}: skipping per-system annotation counts (results/annotation.csv)")

    table(read_rows("results/metrics.csv"), read_rows("results/summac.csv"), counts, ann_row,
          "final" if final else None)


if __name__ == "__main__":
    main()
