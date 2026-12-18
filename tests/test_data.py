"""Tests for src/data.py: sentence splitting, tokens and the shared data splits."""
import numpy as np

from data import MAX_SENTS, get_split_ids, get_test_ids, split_sentences, tokens


def test_split_sentences_drops_short_sentences_and_newlines():
    text = "This first sentence has enough words.\nToo short.\nThe last sentence also has enough words."
    sents = split_sentences(text)
    assert sents == ["This first sentence has enough words.", "The last sentence also has enough words."]


def test_split_sentences_keeps_at_most_150():
    text = " ".join(f"Sentence number {i} has five words." for i in range(200))
    assert len(split_sentences(text)) == MAX_SENTS == 150


def test_tokens_are_lowercased_words():
    assert tokens("Hello, World 42! p<0.05") == ["hello", "world", "42", "p", "0", "05"]


def test_get_split_ids_is_deterministic_and_matches_hf_shuffle():
    ds = list(range(1000))                      # only len(ds) is used
    ids = get_split_ids("validation", ds)       # first 500 of the seed-42 permutation
    assert ids == get_split_ids("validation", ds)
    assert len(ids) == len(set(ids)) == 500
    assert ids == [int(i) for i in np.random.default_rng(42).permutation(1000)[:500]]


def test_shared_test_ids_file():
    ids = get_test_ids()
    assert len(ids) == 500 and ids == sorted(ids)
    assert sum(ids) == 1613254                  # checksum agreed between both team members
