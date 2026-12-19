"""Lead-k and TF-IDF extractive baselines on the shared test set.

Usage (from the project root):
    python src/baselines.py --k 7
    python src/baselines.py --k <k tuned for the BiLSTM>      # re-run later

Writes outputs/lead_k.jsonl and outputs/tfidf.jsonl. The oracle baseline is written
by src/extractive/oracle.py (outputs/oracle.jsonl).

Lead-k: the first k sentences.
TF-IDF: TfidfVectorizer(stop_words="english") fitted on the 10,000 extractive training
articles; each sentence is scored by cosine similarity to the TF-IDF vector of the
whole article, and the top k are kept in article order.
"""
import argparse
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from data import get_split_ids, get_test_ids, load_pubmed, split_sentences, write_jsonl  # noqa: E402


def lead_k(sents, k):
    """Lead-k baseline: the first k sentences of the article."""
    return sents[:k]


def fit_tfidf():
    """Fit a TF-IDF vectorizer (English stop words removed) on the 10,000 extractive training articles."""
    train = load_pubmed("train")
    ids = get_split_ids("train", train)
    articles = train.select(ids)["article"]
    vec = TfidfVectorizer(stop_words="english")
    vec.fit(tqdm(articles, desc="Fitting TF-IDF on train"))
    return vec


def tfidf_select(sents, article, vec, k):
    """Return the k sentences most similar (cosine) to the whole article's TF-IDF vector, in article order."""
    if len(sents) <= k:
        return sents
    s_mat = vec.transform(sents)            # rows are L2-normalised, so dot = cosine
    a_vec = vec.transform([article])
    scores = (s_mat @ a_vec.T).toarray().ravel()
    top = sorted(np.argsort(-scores, kind="stable")[:k])
    return [sents[i] for i in top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--systems", nargs="+", default=["lead_k", "tfidf"], choices=["lead_k", "tfidf"])
    args = ap.parse_args()

    test = load_pubmed("test")
    ids = get_test_ids()
    articles = {i: test[i]["article"] for i in ids}
    sents = {i: split_sentences(articles[i]) for i in ids}

    if "lead_k" in args.systems:
        rows = [{"id": i, "summary": "\n".join(lead_k(sents[i], args.k))} for i in ids]
        write_jsonl("outputs/lead_k.jsonl", rows)
        print(f"Wrote outputs/lead_k.jsonl (k={args.k})")

    if "tfidf" in args.systems:
        vec = fit_tfidf()
        rows = [{"id": i, "summary": "\n".join(tfidf_select(sents[i], articles[i], vec, args.k))}
                for i in tqdm(ids, desc="TF-IDF")]
        write_jsonl("outputs/tfidf.jsonl", rows)
        print(f"Wrote outputs/tfidf.jsonl (k={args.k})")


if __name__ == "__main__":
    main()
