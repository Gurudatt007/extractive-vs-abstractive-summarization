"""Tests for src/baselines.py: Lead-k and TF-IDF sentence selection."""
from sklearn.feature_extraction.text import TfidfVectorizer

from baselines import lead_k, tfidf_select


def test_lead_k():
    assert lead_k(["s1", "s2", "s3", "s4"], 2) == ["s1", "s2"]


def test_tfidf_keeps_k_sentences_in_article_order():
    sents = ["insulin therapy improved glucose control in diabetic patients",
             "the weather during the study period was unremarkable",
             "glucose control and insulin dosing were measured weekly",
             "parking at the clinic was limited"]
    article = " ".join(sents) + " insulin glucose diabetic insulin"
    vec = TfidfVectorizer(stop_words="english").fit(sents + [article])
    picked = tfidf_select(sents, article, vec, k=2)
    assert picked == [sents[0], sents[2]]               # most similar to the article, in order


def test_tfidf_returns_everything_when_article_is_short():
    vec = TfidfVectorizer().fit(["some fitted text"])
    assert tfidf_select(["only one sentence here"], "only one sentence here", vec, k=7) == ["only one sentence here"]
