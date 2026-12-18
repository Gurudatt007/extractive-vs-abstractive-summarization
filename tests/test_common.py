"""Tests for src/abstractive/common.py: LED helpers and the shared test IDs."""
import json

import pytest
import torch

from common import (DEFAULT_DECODING, add_global_attention, get_test_ids, inference_dtype,
                    quick_rouge)


def test_global_attention_only_on_first_token():
    gam = add_global_attention(torch.ones(2, 6, dtype=torch.long))
    assert gam[:, 0].tolist() == [1, 1]
    assert gam[:, 1:].sum().item() == 0


def test_test_ids_formula_matches_committed_file(tmp_path):
    ids = get_test_ids(test_size=6658, path=str(tmp_path / "ids.json"))
    with open("data/test_ids.json") as f:
        assert ids == json.load(f)


def test_final_decoding_settings():
    assert DEFAULT_DECODING["num_beams"] == 4
    assert DEFAULT_DECODING["length_penalty"] == 2.0
    assert DEFAULT_DECODING["no_repeat_ngram_size"] == 3


def test_cpu_inference_uses_fp32():
    assert inference_dtype("cpu") == torch.float32
    assert inference_dtype("mps") == torch.float32


def test_quick_rouge_identical_texts():
    scores = quick_rouge(["The drug worked. Patients improved."], ["The drug worked. Patients improved."])
    assert all(v == pytest.approx(100.0) for v in scores.values())
