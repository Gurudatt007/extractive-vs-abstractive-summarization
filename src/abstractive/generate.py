"""Generate summaries with a fine-tuned LED model in the shared JSONL format.

Decoding sweep on a small validation sample (fast, scored with quick ROUGE):
    python src/abstractive/generate.py --model_dir checkpoints/led-4096-8000/final \
        --split validation --n 100 --num_beams 4 --length_penalty 2.0 --score \
        --out outputs/sweep/val_b4_lp2.jsonl

Final run on the shared test subset:
    python src/abstractive/generate.py --model_dir checkpoints/led-4096-8000/final \
        --split test --num_beams 4 --length_penalty 2.0 --out outputs/led.jsonl

Interrupted runs resume automatically: articles already in --out are skipped.
"""
import argparse
import json
import os
import random

from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import get_test_ids, inference_dtype, led_summarize, load_pubmed, pick_device, quick_rouge


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--n", type=int, default=200, help="validation sample size (ignored for test)")
    p.add_argument("--max_input_len", type=int, default=4096)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--length_penalty", type=float, default=2.0)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--min_new_tokens", type=int, default=100)
    p.add_argument("--no_repeat_ngram_size", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--out", required=True)
    p.add_argument("--score", action="store_true", help="print quick ROUGE against the references")
    args = p.parse_args()

    ds = load_pubmed(args.split)
    if args.split == "test":
        ids = get_test_ids(test_size=len(ds))
    else:
        # Different seed from the training-time validation sample.
        ids = sorted(random.Random(123).sample(range(len(ds)), args.n))

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    pending = [i for i in ids if i not in done]
    print(f"{len(ids)} articles, {len(done)} already done, {len(pending)} to generate")

    # Sort by length so each batch has similar lengths (less padding, faster).
    pending.sort(key=lambda i: len(ds[i]["article"]))

    # Runs on an NVIDIA GPU (bf16/fp16), Apple MPS or CPU (fp32); CPU is slow for 500 articles.
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir, torch_dtype=inference_dtype(device))
    model = model.to(device).eval()
    model.config.use_cache = True
    print(f"Generating on {device}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    with open(args.out, "a") as fout:
        for start in tqdm(range(0, len(pending), args.batch_size), desc="Generating"):
            chunk = pending[start:start + args.batch_size]
            texts = [ds[i]["article"] for i in chunk]
            summaries = led_summarize(
                model, tok, texts, device,
                max_input_len=args.max_input_len,
                num_beams=args.num_beams,
                length_penalty=args.length_penalty,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
            )
            for i, s in zip(chunk, summaries):
                fout.write(json.dumps({"id": i, "summary": s}) + "\n")
            fout.flush()

    if args.score:
        with open(args.out) as f:
            preds = {r["id"]: r["summary"] for r in map(json.loads, f) if r["id"] in set(ids)}
        order = sorted(preds)
        scores = quick_rouge([preds[i] for i in order], [ds[i]["abstract"] for i in order])
        avg_words = sum(len(preds[i].split()) for i in order) / len(order)
        print(f"Quick ROUGE: {scores} | avg summary length: {avg_words:.0f} words")


if __name__ == "__main__":
    main()
