"""Upload our fine-tuned LED to the Hugging Face Hub, so demo.py can download it anywhere.

One-time setup:
    1. Create a free account at https://huggingface.co
    2. Create an access token with "Write" permission: https://huggingface.co/settings/tokens
    3. Log in from the terminal and paste the token:  hf auth login
       (older versions of huggingface_hub use:  huggingface-cli login)

Usage (from the project root):
    python src/abstractive/upload_to_hub.py --repo_id <your-username>/led-base-pubmed-summarization

Then set LED_HUB_ID in demo.py to the same repo_id.
"""
import argparse

from huggingface_hub import HfApi
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_CARD = """---
language: en
license: apache-2.0
base_model: allenai/led-base-16384
datasets:
- ccdv/pubmed-summarization
tags:
- summarization
- biomedical
---
# LED-base fine-tuned on PubMed (course project, Team 112)

`allenai/led-base-16384` fine-tuned for abstractive summarization of PubMed research articles
(article -> abstract), as part of an NLP course project comparing extractive and abstractive
summarization.

Training: 8,000 training articles, 1 epoch, inputs truncated to 4,096 tokens, targets to 512,
AdamW (lr 3e-5, effective batch 16, 5% warmup, linear decay), bf16, gradient checkpointing.

Recommended decoding: beam size 4, length penalty 2.0, 100-512 new tokens,
no_repeat_ngram_size 3, with global attention on the first input token.

On 500 PubMed test articles: ROUGE-1/2/Lsum 42.66 / 16.70 / 37.55. In a blinded manual check
of 20 summaries, 14 contained a major factual error, so outputs must not be relied on without
checking them against the source article.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_id", required=True, help="<username>/<model-name> on the Hub")
    ap.add_argument("--model_dir", default="checkpoints/led-4096-8000/final")
    ap.add_argument("--private", action="store_true", help="create a private repo (demo users then need access)")
    args = ap.parse_args()

    api = HfApi()
    api.create_repo(args.repo_id, exist_ok=True, private=args.private)
    print(f"Uploading {args.model_dir} to https://huggingface.co/{args.repo_id} ...")
    AutoModelForSeq2SeqLM.from_pretrained(args.model_dir).push_to_hub(args.repo_id)
    AutoTokenizer.from_pretrained(args.model_dir).push_to_hub(args.repo_id)
    api.upload_file(path_or_fileobj=MODEL_CARD.encode(), path_in_repo="README.md", repo_id=args.repo_id)
    print(f"Done. Set LED_HUB_ID = \"{args.repo_id}\" in demo.py")


if __name__ == "__main__":
    main()
