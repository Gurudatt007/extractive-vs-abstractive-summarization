"""Summary quality and style metrics for every system, on the shared 500 test articles.

Usage (from the project root):
    python src/metrics.py --systems lead_k tfidf oracle bilstm led
    python src/metrics.py --systems lead_k --no_bertscore      # fast check

Reads outputs/<system>.jsonl and writes results/metrics.csv (one row per system;
rows for systems not scored in this run are kept).

ROUGE: rouge-score, rouge1/rouge2/rougeLsum F1 x 100, stemming on. Every summary and
reference is prepared the same way: newlines -> spaces, nltk.sent_tokenize, joined
with "\n" (ROUGE-Lsum needs one sentence per line).
BERTScore: bert_score.score(..., lang="en", rescale_with_baseline=True), mean F1 x 100.
avg_words: words per summary. compression: mean of article words / summary words.
repetition: % of a summary's trigrams that occur more than once in that summary.
novel_bigrams: % of a summary's bigrams that never occur in the article.
"""
import argparse
import csv
import os
import sys
from collections import Counter

import nltk

sys.path.insert(0, os.path.dirname(__file__))
from data import get_test_ids, load_pubmed, read_jsonl, tokens  # noqa: E402

ROUGE_KEYS = ["rouge1", "rouge2", "rougeLsum"]
COLUMNS = ["system", "n", "rouge1", "rouge2", "rougeLsum", "bertscore_f1",
           "avg_words", "compression", "repetition", "novel_bigrams"]
CSV_PATH = "results/metrics.csv"


def prep_for_rouge(text):
    """One sentence per line (newlines -> spaces, nltk.sent_tokenize), as ROUGE-Lsum expects."""
    return "\n".join(nltk.sent_tokenize(text.replace("\n", " ")))


def rouge(preds, refs):
    """Mean ROUGE F1 x 100 for lists of predictions and references."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(ROUGE_KEYS, use_stemmer=True)
    totals = dict.fromkeys(ROUGE_KEYS, 0.0)
    for pred, ref in zip(preds, refs):
        s = scorer.score(prep_for_rouge(ref), prep_for_rouge(pred))
        for k in ROUGE_KEYS:
            totals[k] += s[k].fmeasure
    return {k: 100 * v / max(len(preds), 1) for k, v in totals.items()}


def bertscore(preds, refs, batch_size):
    """Mean BERTScore F1 x 100 (roberta-large, rescaled with baseline) on the best available device."""
    import torch
    from bert_score import score

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    preds = [p.replace("\n", " ") for p in preds]
    refs = [r.replace("\n", " ") for r in refs]
    _, _, f1 = score(preds, refs, lang="en", rescale_with_baseline=True,
                     device=device, batch_size=batch_size, verbose=False)
    return 100 * f1.mean().item()


def ngrams(toks, n):
    """List of the n-grams (as tuples) in a token list."""
    return list(zip(*(toks[i:] for i in range(n))))


def style_stats(summary, article):
    """Length, compression, trigram repetition (%) and novel bigrams (%) for one summary.

    Values that are undefined for an empty summary are None, so mean() can skip them."""
    s_toks, a_toks = tokens(summary), tokens(article)
    words = len(summary.split())
    out = {"words": words,
           "compression": len(article.split()) / words if words else None}

    tri = ngrams(s_toks, 3)
    if tri:
        counts = Counter(tri)
        out["repetition"] = 100 * sum(c for c in counts.values() if c > 1) / len(tri)
    else:
        out["repetition"] = None

    bi = ngrams(s_toks, 2)
    if bi:
        article_bi = set(ngrams(a_toks, 2))
        out["novel_bigrams"] = 100 * sum(b not in article_bi for b in bi) / len(bi)
    else:
        out["novel_bigrams"] = None
    return out


def mean(values):
    """Mean of the values that are not None (NaN if there are none)."""
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else float("nan")


def evaluate(system, ds, test_ids, use_bertscore, batch_size):
    """Score outputs/<system>.jsonl on the shared test IDs; returns one CSV row as a dict.

    Returns None (and prints a warning) if any test ID is missing from the file."""
    preds = {r["id"]: r["summary"] for r in read_jsonl(f"outputs/{system}.jsonl")}
    missing = [i for i in test_ids if i not in preds]
    if missing:
        print(f"[skip] {system}: {len(missing)} test IDs missing from outputs/{system}.jsonl")
        return None

    p = [preds[i] for i in test_ids]
    refs = [ds[i]["abstract"] for i in test_ids]
    arts = [ds[i]["article"] for i in test_ids]

    row = {"system": system, "n": len(test_ids)}
    row.update(rouge(p, refs))
    row["bertscore_f1"] = bertscore(p, refs, batch_size) if use_bertscore else ""

    stats = [style_stats(s, a) for s, a in zip(p, arts)]
    row["avg_words"] = mean(s["words"] for s in stats)
    for k in ["compression", "repetition", "novel_bigrams"]:
        row[k] = mean(s[k] for s in stats)

    empty = sum(not s.strip() for s in p)
    if empty:
        print(f"[note] {system}: {empty} empty summaries (excluded from compression/repetition/novelty)")
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", required=True, help="names of outputs/<name>.jsonl")
    ap.add_argument("--no_bertscore", action="store_true", help="skip BERTScore (fast check)")
    ap.add_argument("--batch_size", type=int, default=16, help="BERTScore batch size")
    args = ap.parse_args()

    ds = load_pubmed("test")
    test_ids = get_test_ids()

    rows = []
    for system in args.systems:
        row = evaluate(system, ds, test_ids, not args.no_bertscore, args.batch_size)
        if row:
            rows.append(row)
            print(row)

    os.makedirs("results", exist_ok=True)
    scored = {r["system"] for r in rows}
    kept = []
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, newline="") as f:
            kept = [r for r in csv.DictReader(f) if r["system"] not in scored]
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(kept + rows)
    print(f"Updated {CSV_PATH}")


if __name__ == "__main__":
    main()
