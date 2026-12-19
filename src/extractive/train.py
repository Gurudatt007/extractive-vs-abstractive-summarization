"""Train the BiLSTM sentence ranker on the greedy-oracle labels.

Usage (from the project root, after oracle.py and embed.py):
    python src/extractive/train.py

BCEWithLogitsLoss with pos_weight = negatives / positives (computed on train), Adam
lr 1e-3, batches of 32 articles, 5 epochs; keeps the epoch with the best validation
loss in checkpoints/bilstm/best.pt.
"""
import argparse
import os
import random
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from embed import load_embeddings  # noqa: E402
from model import BiLSTMRanker, collate, load_split  # noqa: E402

CKPT = "checkpoints/bilstm/best.pt"


def masked_loss(loss_fn, logits, y, mask):
    """Mean per-sentence loss over real sentences only (padding is masked out)."""
    return (loss_fn(logits, y) * mask).sum() / mask.sum()


def run_epoch(model, loader, loss_fn, device, opt=None):
    """One pass over the data; trains if an optimizer is given, otherwise evaluates.

    Returns the mean loss per sentence."""
    model.train(opt is not None)
    total, n = 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for _, x, y, lengths, mask in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            loss = masked_loss(loss_fn, model(x, lengths), y, mask)
            if opt:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            total += loss.item() * mask.sum().item()
            n += mask.sum().item()
    return total / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="the LSTM is small; CPU is fast enough and avoids MPS packing quirks")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train = load_split("train", load_embeddings("train"))
    val = load_split("validation", load_embeddings("validation"))
    pos = sum(y.sum().item() for _, _, y in train)
    neg = sum(len(y) for _, _, y in train) - pos
    pos_weight = torch.tensor(neg / pos)
    print(f"train {len(train)} articles, val {len(val)} | pos_weight = {pos_weight:.2f}")

    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=g)
    val_dl = DataLoader(val, batch_size=args.batch_size, collate_fn=collate)

    model = BiLSTMRanker().to(args.device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(args.device), reduction="none")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_dl, loss_fn, args.device, opt)
        va = run_epoch(model, val_dl, loss_fn, args.device)
        tag = ""
        if va < best:
            best = va
            torch.save(model.state_dict(), CKPT)
            tag = "  <- best, saved"
        print(f"epoch {epoch}: train loss {tr:.4f} | val loss {va:.4f}{tag}")
    print(f"Best val loss {best:.4f}; model in {CKPT}")


if __name__ == "__main__":
    main()
