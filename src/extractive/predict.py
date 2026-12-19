"""Pick k on validation, then write outputs/bilstm.jsonl for the test set.

Usage (from the project root, after train.py):
    python src/extractive/predict.py              # tune k in 4..10 on validation, then predict test
    python src/extractive/predict.py --k 6        # skip tuning

k is chosen by the best mean of ROUGE-1, ROUGE-2 and ROUGE-Lsum (scored exactly as in
metrics.py) on the 500 validation articles. The tuning table goes to
results/bilstm_k_sweep.csv. Re-run the baselines with the same k afterwards:
    python src/baselines.py --k <chosen k>
"""
import argparse
import csv
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import get_split_ids, load_pubmed, split_sentences, write_jsonl  # noqa: E402
from embed import load_embeddings  # noqa: E402
from metrics import rouge  # noqa: E402
from model import BiLSTMRanker, collate  # noqa: E402
from train import CKPT  # noqa: E402


@torch.inference_mode()
def score_articles(model, emb, ids):
    """{article_id: sentence scores (list of floats)}."""
    items = [(aid, emb[aid], torch.zeros(emb[aid].shape[0])) for aid in ids if emb[aid].shape[0]]
    scores = {aid: [] for aid in ids}
    for batch_ids, x, _, lengths, _ in DataLoader(items, batch_size=64, collate_fn=collate):
        logits = model(x, lengths)
        for j, aid in enumerate(batch_ids):
            scores[aid] = logits[j, :lengths[j]].tolist()
    return scores


def summarize(sents, scores, k):
    """The k highest-scoring sentences, put back in article order and joined with newlines."""
    top = sorted(sorted(range(len(scores)), key=lambda i: -scores[i])[:k])
    return "\n".join(sents[i] for i in top)


def build(split, model, k_values):
    """Load a split and return its ids, sentences, BiLSTM sentence scores and reference abstracts."""
    ds = load_pubmed(split)
    ids = get_split_ids(split, ds)
    scores = score_articles(model, load_embeddings(split), ids)
    sents = {aid: split_sentences(ds[aid]["article"]) for aid in ids}
    refs = [ds[aid]["abstract"] for aid in ids]
    return ids, sents, scores, refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None, help="skip tuning and use this k")
    ap.add_argument("--k_min", type=int, default=4)
    ap.add_argument("--k_max", type=int, default=10)
    args = ap.parse_args()

    model = BiLSTMRanker()
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()

    k = args.k
    if k is None:
        ids, sents, scores, refs = build("validation", model, None)
        rows = []
        for kk in range(args.k_min, args.k_max + 1):
            preds = [summarize(sents[a], scores[a], kk) for a in ids]
            r = rouge(preds, refs)
            r["mean"] = sum(r.values()) / 3
            r["avg_words"] = sum(len(p.split()) for p in preds) / len(preds)
            rows.append({"k": kk, **{key: round(v, 2) for key, v in r.items()}})
            print(rows[-1])
        k = max(rows, key=lambda r: r["mean"])["k"]
        os.makedirs("results", exist_ok=True)
        with open("results/bilstm_k_sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"Chosen k = {k} (validation); table in results/bilstm_k_sweep.csv")

    ids, sents, scores, _ = build("test", model, None)
    write_jsonl("outputs/bilstm.jsonl", [{"id": a, "summary": summarize(sents[a], scores[a], k)} for a in ids])
    print(f"Wrote outputs/bilstm.jsonl (k={k}). Now re-run: python src/baselines.py --k {k}")


if __name__ == "__main__":
    main()
