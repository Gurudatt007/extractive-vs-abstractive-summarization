"""Greedy ROUGE oracle: sentence labels for the BiLSTM and the oracle upper bound.

Usage (from the project root):
    python src/extractive/oracle.py                         # train (10k), validation (500), test (500)
    python src/extractive/oracle.py --splits test

For each article, greedily add the sentence that most increases
mean(ROUGE-1 F1, ROUGE-2 F1) against the reference abstract; stop when no sentence
improves the score or after 7 sentences. ROUGE is computed from n-gram Counters
(lowercased \\w+ tokens, no stemming), which is far faster than rouge-score.

Writes data/oracle/{split}.json ({id: [0/1 per sentence]}) and, for test,
outputs/oracle.jsonl (the selected sentences in article order).
"""
import argparse
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import get_split_ids, load_pubmed, split_sentences, tokens, write_jsonl  # noqa: E402

MAX_SELECTED = 7


def ngram_counter(toks, n):
    """Counter of the n-grams in a token list."""
    return Counter(zip(*(toks[i:] for i in range(n))))


def f1(overlap, pred_total, ref_total):
    """ROUGE-style F1 from the clipped n-gram overlap and the two n-gram totals."""
    if overlap == 0 or pred_total == 0 or ref_total == 0:
        return 0.0
    p, r = overlap / pred_total, overlap / ref_total
    return 2 * p * r / (p + r)


def greedy_oracle(sents, abstract, max_selected=MAX_SELECTED):
    """Return 0/1 labels, one per sentence."""
    ref = tokens(abstract)
    ref_c = [ngram_counter(ref, 1), ngram_counter(ref, 2)]
    ref_tot = [sum(c.values()) for c in ref_c]
    sent_c = [[ngram_counter(tokens(s), 1), ngram_counter(tokens(s), 2)] for s in sents]
    sent_tot = [[sum(c.values()) for c in sc] for sc in sent_c]

    # Running state of the selected set: n-gram counts, total n-grams, clipped overlap.
    selected, sel_c, sel_tot, sel_ov = set(), [Counter(), Counter()], [0, 0], [0, 0]
    best = 0.0
    while len(selected) < max_selected:
        best_i, best_score, best_ov = None, best, None
        for i in range(len(sents)):
            if i in selected:
                continue
            score, ov = 0.0, [0, 0]
            for n in range(2):
                gain = 0
                for g, v in sent_c[i][n].items():
                    r = ref_c[n].get(g)
                    if r:
                        s = sel_c[n][g]
                        gain += min(s + v, r) - min(s, r)
                ov[n] = sel_ov[n] + gain
                score += f1(ov[n], sel_tot[n] + sent_tot[i][n], ref_tot[n])
            score /= 2
            if score > best_score:
                best_i, best_score, best_ov = i, score, ov
        if best_i is None:
            break
        selected.add(best_i)
        for n in range(2):
            sel_c[n].update(sent_c[best_i][n])
            sel_tot[n] += sent_tot[best_i][n]
        sel_ov = best_ov
        best = best_score

    labels = [0] * len(sents)
    for i in selected:
        labels[i] = 1
    return labels


def _work(item):
    """Worker for multiprocessing: split one article and compute its oracle labels."""
    aid, article, abstract = item
    sents = split_sentences(article)
    return aid, sents, greedy_oracle(sents, abstract)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    os.makedirs("data/oracle", exist_ok=True)
    for split in args.splits:
        ds = load_pubmed(split)
        ids = get_split_ids(split, ds)
        items = ((i, ds[i]["article"], ds[i]["abstract"]) for i in ids)

        labels, summaries = {}, {}
        with Pool(args.workers) as pool:
            for aid, sents, lab in tqdm(pool.imap(_work, items, chunksize=8), total=len(ids),
                                        desc=f"Oracle {split}"):
                labels[aid] = lab
                summaries[aid] = "\n".join(s for s, l in zip(sents, lab) if l)

        with open(f"data/oracle/{split}.json", "w") as f:
            json.dump({str(k): v for k, v in labels.items()}, f)
        n_pos = sum(sum(v) for v in labels.values())
        n_all = sum(len(v) for v in labels.values())
        print(f"{split}: {len(labels)} articles, {n_pos / len(labels):.2f} selected per article, "
              f"{100 * n_pos / max(n_all, 1):.1f}% positive -> data/oracle/{split}.json")

        if split == "test":
            write_jsonl("outputs/oracle.jsonl", [{"id": i, "summary": summaries[i]} for i in ids])
            print("Wrote outputs/oracle.jsonl")


if __name__ == "__main__":
    main()
