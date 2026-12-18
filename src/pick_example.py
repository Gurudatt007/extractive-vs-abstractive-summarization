"""Pick a test article whose extractive and abstractive summaries are short enough
for one slide, and print everything the example slide needs.

Usage:
    python src/pick_example.py               # 5 shortest candidates + details of the first
    python src/pick_example.py --id 2910     # details of one specific article
Output is also saved to results/example_<id>.txt
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "abstractive"))
from common import load_pubmed  # noqa: E402


def load(system):
    with open(f"outputs/{system}.jsonl") as f:
        return {r["id"]: r["summary"] for r in map(json.loads, f) if r}


def words(text):
    return len(text.split())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", type=int, default=None)
    p.add_argument("--article_words", type=int, default=150, help="words of the article to print")
    p.add_argument("--min_article_words", type=int, default=1500,
                   help="skip near-empty articles (some are only journal boilerplate)")
    args = p.parse_args()

    bilstm, led = load("bilstm"), load("led")
    ids = sorted(set(bilstm) & set(led))

    ds = load_pubmed("test")
    if args.id is None:
        ids = [i for i in ids if words(ds[i]["article"]) >= args.min_article_words]
        ranked = sorted(ids, key=lambda i: max(words(bilstm[i]), words(led[i])))
        print(f"Shortest candidates among articles with {args.min_article_words}+ words (id: BiLSTM words / LED words):")
        for i in ranked[:5]:
            print(f"  {i}: {words(bilstm[i])} / {words(led[i])}")
        chosen = ranked[0]
    else:
        chosen = args.id

    article = " ".join(ds[chosen]["article"].split()[:args.article_words])
    out = (f"ID: {chosen}\n\n"
           f"ARTICLE (first {args.article_words} words):\n{article} ...\n\n"
           f"REFERENCE ABSTRACT ({words(ds[chosen]['abstract'])} words):\n{ds[chosen]['abstract']}\n\n"
           f"BILSTM ({words(bilstm[chosen])} words):\n{bilstm[chosen]}\n\n"
           f"LED ({words(led[chosen])} words):\n{led[chosen]}\n")
    print("\n" + out)
    os.makedirs("results", exist_ok=True)
    with open(f"results/example_{chosen}.txt", "w", encoding="utf-8") as f:
        f.write(out)
    print(f"Saved to results/example_{chosen}.txt")


if __name__ == "__main__":
    main()
