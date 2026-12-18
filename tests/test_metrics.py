"""Tests for src/metrics.py: ROUGE preparation and the length/style statistics."""
import pytest

from metrics import prep_for_rouge, rouge, style_stats


def test_prep_for_rouge_puts_one_sentence_per_line():
    assert prep_for_rouge("The first sentence is here.\nThe second one follows.") == \
        "The first sentence is here.\nThe second one follows."


def test_rouge_of_identical_texts_is_100():
    text = "The treatment reduced mortality in elderly patients. Side effects were rare."
    scores = rouge([text], [text])
    assert all(v == pytest.approx(100.0) for v in scores.values())


def test_rouge_of_unrelated_texts_is_0():
    scores = rouge(["alpha beta gamma."], ["delta epsilon zeta."])
    assert all(v == pytest.approx(0.0) for v in scores.values())


def test_style_stats_repetition_and_novelty():
    stats = style_stats("a b c a b c", "a b c d")
    assert stats["words"] == 6
    assert stats["compression"] == pytest.approx(4 / 6)
    assert stats["repetition"] == pytest.approx(50.0)      # "a b c" appears twice in 4 trigrams
    assert stats["novel_bigrams"] == pytest.approx(20.0)   # "c a" is not in the article (1 of 5)
