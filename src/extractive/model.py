"""BiLSTM sentence ranker over frozen SciBERT sentence embeddings.

Linear 768 -> 256, 1-layer BiLSTM (256 per direction), dropout 0.3, Linear 512 -> 1:
one importance logit per sentence, conditioned on the whole article.
"""
import json
import os
import sys

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import get_split_ids  # noqa: E402


class BiLSTMRanker(nn.Module):
    """Scores every sentence of an article; reads the sentence sequence in both directions."""
    def __init__(self, emb_dim=768, proj_dim=256, hidden=256, dropout=0.3):
        super().__init__()
        self.proj = nn.Linear(emb_dim, proj_dim)
        self.lstm = nn.LSTM(proj_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, x, lengths):
        """x: [batch, max_sents, 768]; lengths: [batch] (CPU int64). Returns logits [batch, max_sents]."""
        h = self.proj(x)
        packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        return self.out(self.dropout(h)).squeeze(-1)


def load_split(split, emb):
    """(id, embeddings, labels) for every article of a split that has at least one sentence."""
    with open(f"data/oracle/{split}.json") as f:
        labels = json.load(f)
    items = []
    for aid in get_split_ids(split):
        e = emb[aid]
        if e.shape[0] == 0:
            continue
        y = torch.tensor(labels[str(aid)], dtype=torch.float32)
        assert len(y) == e.shape[0], f"label/embedding mismatch for {split} article {aid}"
        items.append((aid, e, y))
    return items


def collate(batch):
    """Pad a batch of articles to the longest one; returns ids, x, y, lengths and a padding mask."""
    ids = [b[0] for b in batch]
    x = pad_sequence([b[1].float() for b in batch], batch_first=True)
    y = pad_sequence([b[2] for b in batch], batch_first=True)
    lengths = torch.tensor([b[1].shape[0] for b in batch])
    mask = torch.arange(x.size(1))[None, :] < lengths[:, None]
    return ids, x, y, lengths, mask
