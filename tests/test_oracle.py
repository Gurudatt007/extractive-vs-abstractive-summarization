"""Tests for src/extractive/oracle.py: the greedy ROUGE oracle used for training labels."""
from oracle import f1, greedy_oracle, ngram_counter


def test_ngram_counter():
    c = ngram_counter(["a", "b", "a", "b"], 2)
    assert c[("a", "b")] == 2 and c[("b", "a")] == 1


def test_f1_edge_cases():
    assert f1(0, 10, 10) == 0.0
    assert f1(5, 10, 10) == 0.5
    assert f1(3, 0, 10) == 0.0


def test_oracle_picks_the_sentence_matching_the_abstract():
    sents = ["dogs run fast in the park", "the drug lowered blood pressure in adults", "weather was mild today"]
    labels = greedy_oracle(sents, "the drug lowered blood pressure in adults")
    assert labels == [0, 1, 0]


def test_oracle_returns_one_label_per_sentence_and_respects_the_limit():
    sents = [f"word{i} shared term" for i in range(20)]
    abstract = " ".join(f"word{i}" for i in range(20))
    labels = greedy_oracle(sents, abstract, max_selected=3)
    assert len(labels) == 20
    assert sum(labels) <= 3


def test_oracle_selects_nothing_without_overlap():
    assert greedy_oracle(["alpha beta gamma delta"], "completely different words") == [0]
