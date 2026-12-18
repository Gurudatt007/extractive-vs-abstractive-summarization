"""Standalone demo: summarize one PubMed article with our systems and evaluate the summaries.

Run from the project root (see README.md for setup):

    python demo.py                                  # test article 5434 (the example in our report)
    python demo.py --id 2910                        # any test-split index, 0..6657
    python demo.py --text_file examples/article_5434.txt --reference_file examples/reference_5434.txt
                                                    # your own text; no dataset download needed
    python demo.py --skip_led                       # skip LED (slow on CPU: a few minutes per article)
    python demo.py --skip_factuality                # skip the SummaC check

What it does, step by step:
  1. Loads the article (and its reference abstract) from the PubMed test split or from text files.
  2. Lead-7 baseline: the first 7 sentences.
  3. Extractive model: frozen SciBERT sentence embeddings -> our trained BiLSTM ranker
     (checkpoints/bilstm/best.pt) -> the 7 highest-scoring sentences, in article order.
  4. Abstractive model: our fine-tuned LED (local checkpoint, or downloaded from the
     Hugging Face Hub) -> a newly written summary (beam 4, length penalty 2.0).
  5. Evaluation of each summary: ROUGE-1/2/Lsum against the reference (when available),
     length, novel bigrams (how abstractive it is) and SummaC factual consistency.

Results are printed and saved to outputs/demo/demo_<name>.json.
"""
import argparse
import json
import os
import sys
import time

import torch

# Make the project's modules importable (src/, src/extractive/, src/abstractive/).
ROOT = os.path.dirname(os.path.abspath(__file__))
for sub in ("src", os.path.join("src", "extractive"), os.path.join("src", "abstractive")):
    sys.path.insert(0, os.path.join(ROOT, sub))

from common import inference_dtype, led_summarize, pick_device  # noqa: E402
from data import load_pubmed, split_sentences  # noqa: E402
from embed import MODEL_NAME as SCIBERT_NAME, embed_sentences  # noqa: E402
from metrics import rouge, style_stats  # noqa: E402
from model import BiLSTMRanker  # noqa: E402
from predict import summarize as top_k_summary  # noqa: E402

K = 7                                                   # sentences per extractive summary (tuned on validation)
BILSTM_CKPT = os.path.join(ROOT, "checkpoints", "bilstm", "best.pt")
LED_LOCAL = os.path.join(ROOT, "checkpoints", "led-4096-8000", "final")
LED_HUB_ID = "Gurudatt007/led-base-pubmed-summarization"   # our fine-tuned LED on the Hugging Face Hub


def load_input(args):
    """Return (name, article, reference or None)."""
    if args.text_file:
        with open(args.text_file, encoding="utf-8") as f:
            article = f.read()
        reference = None
        if args.reference_file:
            with open(args.reference_file, encoding="utf-8") as f:
                reference = f.read()
        return os.path.splitext(os.path.basename(args.text_file))[0], article, reference
    print(f"Loading test article {args.id} from the PubMed dataset (first run downloads it)...")
    row = load_pubmed("test")[args.id]
    return f"test_{args.id}", row["article"], row["abstract"]


def bilstm_summary(sents, device):
    """Extractive summary: SciBERT embeddings + BiLSTM scores -> top K sentences in article order."""
    if not os.path.exists(BILSTM_CKPT):
        raise FileNotFoundError(f"BiLSTM checkpoint not found at {BILSTM_CKPT}")
    from transformers import AutoModel, AutoTokenizer

    # Same settings as src/extractive/embed.py (half precision on GPU, fp32 on CPU).
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    tok = AutoTokenizer.from_pretrained(SCIBERT_NAME)
    encoder = AutoModel.from_pretrained(SCIBERT_NAME, torch_dtype=dtype).to(device).eval()
    emb = embed_sentences(sents, tok, encoder, device, batch_size=64)     # [n_sentences, 768]

    ranker = BiLSTMRanker()
    ranker.load_state_dict(torch.load(BILSTM_CKPT, map_location="cpu"))
    ranker.eval()
    with torch.inference_mode():
        logits = ranker(emb.float().unsqueeze(0), torch.tensor([len(sents)]))[0]
    return top_k_summary(sents, logits.tolist(), K)


def led_summary(article, device, model_id):
    """Abstractive summary with our fine-tuned LED (same decoding as for the test set)."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=inference_dtype(device))
    model = model.to(device).eval()
    return led_summarize(model, tok, [article], device, max_input_len=4096)[0]


def evaluate(summaries, article, reference, use_factuality, device):
    """ROUGE (if a reference exists), length/style statistics and SummaC for each summary."""
    scorer = None
    if use_factuality:
        from factuality import SummaCZS
        print("Loading the NLI model for SummaC...")
        scorer = SummaCZS(device=device)

    results = {}
    for name, summary in summaries.items():
        row = {}
        if reference:
            row.update({k: round(v, 2) for k, v in rouge([summary], [reference]).items()})
        stats = style_stats(summary, article)
        row["words"] = stats["words"]
        row["novel_bigrams_%"] = round(stats["novel_bigrams"], 1) if stats["novel_bigrams"] is not None else None
        if scorer:
            fact = scorer.score(article, summary)
            row["summac"] = round(fact["summac"], 3)
            row["flagged"] = fact["flagged"]
        results[name] = row
    return results


def print_table(results):
    cols = list(next(iter(results.values())).keys())
    print("\n" + "System".ljust(10) + "".join(c.rjust(16) for c in cols))
    for name, row in results.items():
        print(name.ljust(10) + "".join(str(row[c]).rjust(16) for c in cols))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", type=int, default=5434, help="index into the PubMed test split (default: 5434)")
    ap.add_argument("--text_file", help="summarize this text file instead of a dataset article")
    ap.add_argument("--reference_file", help="reference summary for --text_file (enables ROUGE)")
    ap.add_argument("--led_model", default=None,
                    help=f"LED checkpoint folder or Hub id (default: {LED_LOCAL} if present, else {LED_HUB_ID})")
    ap.add_argument("--skip_led", action="store_true", help="skip the abstractive model")
    ap.add_argument("--skip_factuality", action="store_true", help="skip the SummaC factuality check")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    args = ap.parse_args()

    device = args.device or pick_device()
    name, article, reference = load_input(args)
    sents = split_sentences(article)
    print(f"Device: {device} | article: {len(article.split())} words, {len(sents)} sentences")
    if not sents:
        sys.exit("The article has no usable sentences (each needs at least 4 words).")

    summaries, timings = {"Lead-7": "\n".join(sents[:K])}, {}

    t = time.time()
    try:
        summaries["BiLSTM"] = bilstm_summary(sents, device)
        timings["BiLSTM"] = round(time.time() - t, 1)
    except Exception as e:  # keep the demo running even if one model is unavailable
        print(f"[skip] BiLSTM: {e}")

    if not args.skip_led:
        model_id = args.led_model or (LED_LOCAL if os.path.isdir(LED_LOCAL) else LED_HUB_ID)
        print(f"Generating the LED summary with {model_id} (can take a few minutes on CPU)...")
        t = time.time()
        try:
            summaries["LED"] = led_summary(article, device, model_id)
            timings["LED"] = round(time.time() - t, 1)
        except Exception as e:
            print(f"[skip] LED: {e}")

    for sys_name, summary in summaries.items():
        print(f"\n===== {sys_name} ({len(summary.split())} words) =====\n{' '.join(summary.split())}")
    if reference:
        print(f"\n===== Reference abstract ({len(reference.split())} words) =====\n{' '.join(reference.split())}")

    results = evaluate(summaries, article, reference, not args.skip_factuality, device)
    print_table(results)
    if not reference:
        print("(No reference given, so ROUGE is not computed.)")
    print(f"Model run times (s): {timings}")

    os.makedirs(os.path.join(ROOT, "outputs", "demo"), exist_ok=True)
    out_path = os.path.join(ROOT, "outputs", "demo", f"demo_{name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"input": name, "device": device, "summaries": summaries,
                   "reference": reference, "results": results, "seconds": timings}, f, indent=2)
    if not args.text_file:
        # Also save the article as plain text, so it can be rerun offline with --text_file.
        with open(os.path.join(ROOT, "outputs", "demo", f"article_{args.id}.txt"), "w", encoding="utf-8") as f:
            f.write(article)
        with open(os.path.join(ROOT, "outputs", "demo", f"reference_{args.id}.txt"), "w", encoding="utf-8") as f:
            f.write(reference)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
