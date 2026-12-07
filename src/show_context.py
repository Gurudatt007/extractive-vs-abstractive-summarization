"""Show where keywords appear in a test article, to verify a summary's claims.

Usage:
    python src/show_context.py --id 1295 --keywords carolina
    python src/show_context.py --id 2910 --keywords po2 angiography --system led
"""
import argparse
import json
import re
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "abstractive"))
from common import load_pubmed  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", type=int, required=True)
    p.add_argument("--keywords", nargs="+", required=True)
    p.add_argument("--system", default=None, help="also print this system's summary")
    p.add_argument("--window", type=int, default=200, help="characters shown on each side")
    p.add_argument("--max_hits", type=int, default=5)
    args = p.parse_args()

    ds = load_pubmed("test")
    article, abstract = ds[args.id]["article"], ds[args.id]["abstract"]

    if args.system:
        with open(f"outputs/{args.system}.jsonl") as f:
            summary = next(r["summary"] for r in map(json.loads, f) if r["id"] == args.id)
        print(f"===== {args.system} summary (id {args.id}) =====\n{summary}\n")

    for kw in args.keywords:
        for name, text in [("ARTICLE", article), ("REFERENCE ABSTRACT", abstract)]:
            hits = list(re.finditer(re.escape(kw), text, flags=re.IGNORECASE))
            print(f"===== '{kw}' in {name}: {len(hits)} match(es) =====")
            for m in hits[:args.max_hits]:
                start, end = max(0, m.start() - args.window), m.end() + args.window
                print(f"...{text[start:end]}...\n")
            if len(hits) > args.max_hits:
                print(f"({len(hits) - args.max_hits} more not shown)\n")


if __name__ == "__main__":
    main()
