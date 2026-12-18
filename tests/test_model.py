"""Tests for the BiLSTM ranker (src/extractive/model.py) and k-sentence selection (predict.py)."""
import torch

from model import BiLSTMRanker, collate
from predict import summarize


def test_ranker_outputs_one_logit_per_sentence():
    model = BiLSTMRanker().eval()
    x = torch.randn(2, 5, 768)
    logits = model(x, torch.tensor([5, 3]))
    assert logits.shape == (2, 5)


def test_padding_does_not_change_scores():
    torch.manual_seed(0)
    model = BiLSTMRanker().eval()
    x = torch.randn(1, 3, 768)
    alone = model(x, torch.tensor([3]))[0]
    padded = model(torch.cat([x, torch.zeros(1, 4, 768)], dim=1), torch.tensor([3]))[0, :3]
    assert torch.allclose(alone, padded, atol=1e-6)


def test_collate_pads_and_masks():
    items = [(1, torch.ones(4, 768), torch.tensor([1., 0., 0., 1.])),
             (2, torch.ones(2, 768), torch.tensor([0., 1.]))]
    ids, x, y, lengths, mask = collate(items)
    assert ids == [1, 2]
    assert x.shape == (2, 4, 768) and y.shape == (2, 4)
    assert lengths.tolist() == [4, 2]
    assert mask.sum().item() == 6


def test_summarize_takes_top_k_in_article_order():
    sents = ["first", "second", "third", "fourth"]
    assert summarize(sents, [0.1, 0.9, 0.2, 0.8], k=2) == "second\nfourth"
