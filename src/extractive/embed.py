"""Frozen SciBERT sentence embeddings, cached to disk.

Usage (from the project root):
    python src/extractive/embed.py                        # test, validation, train
    python src/extractive/embed.py --splits test --batch_size 128

Each sentence (from data.split_sentences) is truncated to 64 tokens and mean-pooled
over its non-padding tokens -> one 768-d vector. Saved in shards of 1,000 articles:
data/emb/{split}_{shard}.pt = {article_id: float16 tensor [n_sentences, 768]}.
Shards that already exist are skipped, so an interrupted run can be restarted.
Runs on CUDA, Apple MPS or CPU (in that order of preference).
"""
import argparse
import glob
import os
import sys

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import get_split_ids, load_pubmed, split_sentences  # noqa: E402

MODEL_NAME = "allenai/scibert_scivocab_uncased"
EMB_DIR = "data/emb"
SHARD_SIZE = 1000
MAX_TOKENS = 64


def pick_device():
    """Best available device: CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.inference_mode()
def embed_sentences(sents, tok, model, device, batch_size):
    """Embed a list of sentences; returns float16 CPU tensor [len(sents), 768]."""
    out = torch.empty(len(sents), model.config.hidden_size, dtype=torch.float16)
    order = sorted(range(len(sents)), key=lambda i: len(sents[i]))  # similar lengths per batch
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([sents[i] for i in idx], max_length=MAX_TOKENS, truncation=True,
                  padding=True, return_tensors="pt").to(device)
        hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        out[idx] = pooled.float().cpu().half()
    return out


def load_embeddings(split):
    """All cached shards of a split -> {article_id: float16 tensor}."""
    paths = sorted(glob.glob(os.path.join(EMB_DIR, f"{split}_*.pt")))
    if not paths:
        raise FileNotFoundError(f"No embeddings for '{split}' in {EMB_DIR}; run embed.py first")
    emb = {}
    for p in paths:
        emb.update(torch.load(p))
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test", "validation", "train"])
    ap.add_argument("--batch_size", type=int, default=256)
    args = ap.parse_args()

    device = pick_device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(device).eval()
    print(f"SciBERT on {device} ({dtype})")
    os.makedirs(EMB_DIR, exist_ok=True)

    for split in args.splits:
        ds = load_pubmed(split)
        ids = get_split_ids(split, ds)
        shards = [ids[i:i + SHARD_SIZE] for i in range(0, len(ids), SHARD_SIZE)]
        for k, shard in enumerate(shards):
            path = os.path.join(EMB_DIR, f"{split}_{k:03d}.pt")
            if os.path.exists(path):
                continue
            sents = {aid: split_sentences(ds[aid]["article"]) for aid in shard}
            flat = [s for aid in shard for s in sents[aid]]
            vecs = embed_sentences(flat, tok, model, device, args.batch_size) if flat else None
            result, pos = {}, 0
            for aid in tqdm(shard, desc=f"{split} shard {k + 1}/{len(shards)}", leave=False):
                n = len(sents[aid])
                result[aid] = vecs[pos:pos + n].clone() if n else torch.empty(0, 768, dtype=torch.float16)
                pos += n
            torch.save(result, path + ".tmp")
            os.replace(path + ".tmp", path)
            print(f"{path}: {len(shard)} articles, {len(flat)} sentences")


if __name__ == "__main__":
    main()
