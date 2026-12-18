"""Factual consistency in the style of SummaC-ZS (Laban et al., 2022), reimplemented.

For each summary sentence we take the best (entailment - contradiction) score over
all source chunks, then average over the summary's sentences. Scores range from -1
to 1, and higher means more consistent with the article. A summary is "flagged" if
any of its sentences scores below 0 (no chunk of the article supports it more than
it contradicts it).

We reimplement it rather than use the summac package because that package pins
older library versions that clash with the transformers version used for LED.

Usage (run from the project root, after all systems have written outputs/*.jsonl):
    python src/factuality.py --systems led bilstm lead_k tfidf oracle --n 200

Systems can be scored in separate runs; results/summac.csv keeps one row per system.
"""
import argparse
import contextlib
import csv
import json
import os
import random
import sys

import nltk
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "abstractive"))
from common import get_test_ids, inference_dtype, load_pubmed, pick_device  # noqa: E402

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
SUBSET_SEED = 1  # same factuality subset for every system


def split_sentences(text):
    """NLTK sentences, with newlines treated as spaces (same splitting as metrics.py)."""
    return [s for s in nltk.sent_tokenize(text.replace("\n", " ")) if s.strip()]


def label_index(config, name):
    """Index of the NLI label whose name contains `name` (e.g. "entail", "contra")."""
    for idx, label in config.id2label.items():
        if name in label.lower():
            return int(idx)
    raise ValueError(f"No '{name}' label in {config.id2label}")


class SummaCZS:
    """Zero-shot SummaC: an NLI model scores each summary sentence against the article.

    block_size: number of consecutive article sentences per premise chunk.
    device: "cuda", "mps" or "cpu" (default: best available).
    """

    def __init__(self, model_name=NLI_MODEL, block_size=3, batch_size=32, device=None):
        self.device = device or pick_device()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        self.ent = label_index(self.model.config, "entail")
        self.con = label_index(self.model.config, "contra")
        self.block_size = block_size
        self.batch_size = batch_size
        self.dtype = inference_dtype(self.device)

    @torch.inference_mode()
    def _nli(self, premises, hypotheses):
        """Class probabilities [n_pairs, n_labels] for (premise, hypothesis) pairs, in batches."""
        out = []
        for i in range(0, len(premises), self.batch_size):
            enc = self.tok(premises[i:i + self.batch_size], hypotheses[i:i + self.batch_size],
                           truncation="longest_first", max_length=512, padding=True,
                           return_tensors="pt").to(self.device)
            # Mixed precision only on CUDA; MPS and CPU run in fp32.
            amp = (torch.autocast("cuda", dtype=self.dtype) if self.device == "cuda"
                   else contextlib.nullcontext())
            with amp:
                logits = self.model(**enc).logits
            out.append(logits.float().softmax(-1).cpu())
        return torch.cat(out)

    def score(self, source, summary):
        """Score one summary against its source article.

        For every summary sentence: max over article chunks of P(entail) - P(contradict).
        Returns the mean over sentences ("summac", -1..1), the weakest sentence, whether
        any sentence scored below 0 ("flagged"), and the per-sentence scores.
        """
        src = split_sentences(source)
        summ = split_sentences(summary)
        if not src or not summ:
            return {"summac": 0.0, "min_sentence": 0.0, "flagged": True, "sentence_scores": []}
        chunks = [" ".join(src[i:i + self.block_size]) for i in range(0, len(src), self.block_size)]
        premises = [c for _ in summ for c in chunks]
        hypotheses = [s for s in summ for _ in chunks]
        probs = self._nli(premises, hypotheses)
        scores = (probs[:, self.ent] - probs[:, self.con]).view(len(summ), len(chunks))
        per_sentence = scores.max(dim=1).values
        return {
            "summac": per_sentence.mean().item(),
            "min_sentence": per_sentence.min().item(),
            "flagged": bool((per_sentence < 0).any()),
            "sentence_scores": [round(x, 4) for x in per_sentence.tolist()],
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--systems", nargs="+", required=True, help="names of outputs/<name>.jsonl")
    p.add_argument("--n", type=int, default=200, help="articles scored per system")
    p.add_argument("--block_size", type=int, default=3, help="source sentences per chunk")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--force", action="store_true", help="recompute even if per-article scores exist")
    args = p.parse_args()

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    ds = load_pubmed("test")
    test_ids = get_test_ids(test_size=len(ds))
    subset = sorted(random.Random(SUBSET_SEED).sample(test_ids, min(args.n, len(test_ids))))
    scorer = SummaCZS(block_size=args.block_size, batch_size=args.batch_size)
    os.makedirs("results", exist_ok=True)

    for system in args.systems:
        with open(f"outputs/{system}.jsonl") as f:
            preds = {r["id"]: r["summary"] for r in map(json.loads, f) if r}
        missing = [i for i in subset if i not in preds]
        if missing:
            print(f"[skip] {system}: {len(missing)} subset articles missing from outputs/{system}.jsonl")
            continue

        cache = f"results/summac_{system}.jsonl"
        per_article = load_cache(cache, subset) if not args.force else None
        if per_article is not None:
            print(f"[reuse] {system}: per-article scores already in {cache} (use --force to recompute)")
        else:
            per_article = []
            for i in tqdm(subset, desc=f"SummaC {system}"):
                r = scorer.score(ds[i]["article"], preds[i])
                per_article.append({"id": i, **r})
            with open(cache, "w") as f:
                for r in per_article:
                    f.write(json.dumps(r) + "\n")

        n = len(per_article)
        row = {
            "system": system,
            "n": n,
            "summac_mean": round(sum(r["summac"] for r in per_article) / n, 4),
            "pct_flagged": round(100 * sum(r["flagged"] for r in per_article) / n, 1),
        }
        update_csv(row)  # after every system, so a crash never loses finished results
        print(row)


def load_cache(path, subset):
    """Per-article scores from an earlier run, if they cover exactly this subset."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows if sorted(r["id"] for r in rows) == subset else None


def update_csv(row, csv_path="results/summac.csv"):
    """Replace this system's row in summac.csv, keeping rows for other systems."""
    kept = []
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            kept = [r for r in csv.DictReader(f) if r["system"] != row["system"]]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["system", "n", "summac_mean", "pct_flagged"])
        writer.writeheader()
        writer.writerows(kept + [row])


if __name__ == "__main__":
    main()
