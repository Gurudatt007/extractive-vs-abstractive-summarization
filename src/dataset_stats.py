"""Dataset statistics for the report: split sizes and document lengths.

Usage (from the project root):
    python src/dataset_stats.py
Writes results/dataset_stats.csv and prints a table.

Word counts use whitespace splitting. Sentence counts use NLTK and are computed
on the subsets we actually used (sentence splitting all 120k articles is slow).
"""
import csv
import json
import os
import statistics
import sys

import nltk

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "abstractive"))
from common import TEST_IDS_PATH, load_pubmed  # noqa: E402


def describe(name, ds, count_sentences=False):
    """Return one row of statistics for a dataset split or subset."""
    art_words = [len(a.split()) for a in ds["article"]]
    abs_words = [len(a.split()) for a in ds["abstract"]]
    row = {
        "split": name,
        "articles": len(ds),
        "article_words_mean": round(statistics.mean(art_words)),
        "article_words_median": round(statistics.median(art_words)),
        "abstract_words_mean": round(statistics.mean(abs_words)),
        "abstract_words_median": round(statistics.median(abs_words)),
        "compression_mean": round(statistics.mean(a / max(b, 1) for a, b in zip(art_words, abs_words)), 1),
        "short_articles_lt_200_words": sum(w < 200 for w in art_words),
        "article_sentences_mean": "",
        "abstract_sentences_mean": "",
    }
    if count_sentences:
        row["article_sentences_mean"] = round(statistics.mean(
            len(nltk.sent_tokenize(a.replace("\n", " "))) for a in ds["article"]), 1)
        row["abstract_sentences_mean"] = round(statistics.mean(
            len(nltk.sent_tokenize(a.replace("\n", " "))) for a in ds["abstract"]), 1)
    print(row)
    return row


def main():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    train = load_pubmed("train")
    val = load_pubmed("validation")
    test = load_pubmed("test")
    with open(TEST_IDS_PATH) as f:
        test_ids = json.load(f)

    rows = [
        describe("train (full)", train),
        describe("validation (full)", val),
        describe("test (full)", test),
        # The subsets we actually used (same shuffling as the training scripts).
        describe("train subset, extractive (10,000)", train.shuffle(seed=42).select(range(10000)), True),
        describe("train subset, LED (8,000)", train.shuffle(seed=42).select(range(8000)), True),
        describe("test subset (500)", test.select(test_ids), True),
    ]

    os.makedirs("results", exist_ok=True)
    with open("results/dataset_stats.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\nWrote results/dataset_stats.csv")


if __name__ == "__main__":
    main()
