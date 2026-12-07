"""Print summaries that SummaC flagged, with their least-supported sentence.

Usage:
    python src/inspect_flagged.py --system led
    python src/inspect_flagged.py --system led --show_summary   # also print the full summary
"""
import argparse
import json

import nltk


def split_sentences(text):
    # Must match the splitting in factuality.py so scores line up with sentences.
    return [s for s in nltk.sent_tokenize(text.replace("\n", " ")) if s.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--system", default="led")
    p.add_argument("--show_summary", action="store_true")
    args = p.parse_args()

    with open(f"outputs/{args.system}.jsonl") as f:
        summaries = {r["id"]: r["summary"] for r in map(json.loads, f) if r}
    with open(f"results/summac_{args.system}.jsonl") as f:
        flagged = [r for r in map(json.loads, f) if r["flagged"]]
    flagged.sort(key=lambda r: r["min_sentence"])

    print(f"{len(flagged)} flagged summaries for {args.system}, worst first\n")
    for r in flagged:
        sents = split_sentences(summaries[r["id"]])
        worst = min(range(len(sents)), key=lambda k: r["sentence_scores"][k])
        print(f"=== id {r['id']} | summary score {r['summac']:.2f} | "
              f"worst sentence {r['sentence_scores'][worst]:.2f}")
        print(f"  -> {sents[worst]}")
        if args.show_summary:
            print(f"\n  Full summary:\n  {summaries[r['id']]}")
        print()


if __name__ == "__main__":
    main()
