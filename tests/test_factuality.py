"""Tests for src/factuality.py: label lookup, score aggregation and the results cache."""
import json
from types import SimpleNamespace

import pytest
import torch

from factuality import SummaCZS, label_index, load_cache, update_csv


def test_label_index_finds_labels_by_name():
    config = SimpleNamespace(id2label={0: "ENTAILMENT", 1: "neutral", 2: "CONTRADICTION"})
    assert label_index(config, "entail") == 0
    assert label_index(config, "contra") == 2
    with pytest.raises(ValueError):
        label_index(config, "missing")


def fake_scorer(block_size=1):
    """SummaCZS without loading a model: 'entailed' if the hypothesis appears in the premise."""
    scorer = SummaCZS.__new__(SummaCZS)
    scorer.block_size, scorer.ent, scorer.con = block_size, 0, 2

    def nli(premises, hypotheses):
        rows = [[1.0, 0.0, 0.0] if h in p else [0.0, 0.0, 1.0] for p, h in zip(premises, hypotheses)]
        return torch.tensor(rows)
    scorer._nli = nli
    return scorer


def test_supported_summary_scores_1_and_is_not_flagged():
    article = "The trial enrolled 100 adults. Blood pressure fell by 10 mmHg. No deaths occurred."
    r = fake_scorer().score(article, "Blood pressure fell by 10 mmHg.")
    assert r["summac"] == pytest.approx(1.0) and not r["flagged"]


def test_one_unsupported_sentence_flags_the_summary():
    article = "The trial enrolled 100 adults. Blood pressure fell by 10 mmHg."
    r = fake_scorer().score(article, "The trial enrolled 100 adults. Blood pressure rose sharply.")
    assert r["sentence_scores"] == [1.0, -1.0]
    assert r["summac"] == pytest.approx(0.0)
    assert r["flagged"]


def test_cache_and_csv(tmp_path):
    cache = tmp_path / "summac_x.jsonl"
    cache.write_text("\n".join(json.dumps({"id": i, "summac": 0.5, "flagged": False}) for i in [3, 1]))
    assert load_cache(str(cache), [1, 3]) is not None        # same subset -> reused
    assert load_cache(str(cache), [1, 2, 3]) is None         # different subset -> recompute

    csv_path = str(tmp_path / "summac.csv")
    update_csv({"system": "a", "n": 1, "summac_mean": 0.5, "pct_flagged": 0.0}, csv_path)
    update_csv({"system": "b", "n": 1, "summac_mean": 0.7, "pct_flagged": 0.0}, csv_path)
    update_csv({"system": "a", "n": 2, "summac_mean": 0.9, "pct_flagged": 0.0}, csv_path)
    lines = open(csv_path).read().strip().splitlines()
    assert len(lines) == 3 and "a,2,0.9" in lines[2]         # row for "a" replaced, "b" kept
