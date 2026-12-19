"""Shared data loading and sentence splitting for the extractive pipeline.

The oracle, the SciBERT embeddings, the BiLSTM and the baselines all call
split_sentences, so that sentence index i means the same sentence everywhere.

Article IDs are integer row indices into the original Hugging Face split.
"""
import json
import os
import re

import nltk
import numpy as np
from datasets import load_dataset

DATASET_NAME = "ccdv/pubmed-summarization"
DATASET_CONFIG = "document"
SEED = 42

TEST_IDS_PATH = "data/test_ids.json"
SUBSET_SIZES = {"train": 10_000, "validation": 500}

MIN_SENT_WORDS = 4
MAX_SENTS = 150


def load_pubmed(split):
    """Load one split ('train', 'validation', 'test') with fields 'article' and 'abstract'."""
    try:
        return load_dataset(DATASET_NAME, DATASET_CONFIG, split=split)
    except Exception:
        return load_dataset(DATASET_NAME, DATASET_CONFIG, split=split, trust_remote_code=True)


def get_test_ids(path=TEST_IDS_PATH):
    """The 500 shared test IDs. The file is committed; never regenerate it."""
    with open(path) as f:
        return json.load(f)


def get_split_ids(split, ds=None):
    """Article IDs used by the extractive pipeline for one split.

    train / validation: the first N rows of ds.shuffle(seed=42), i.e. the same rows
    as train.shuffle(seed=42).select(range(N)) in the README (Hugging Face shuffles
    with np.random.default_rng(seed).permutation). We return the original row
    indices so they can be used as stable IDs.
    test: the shared test IDs.
    """
    if split == "test":
        return get_test_ids()
    if ds is None:
        ds = load_pubmed(split)
    perm = np.random.default_rng(SEED).permutation(len(ds))
    return [int(i) for i in perm[:SUBSET_SIZES[split]]]


def _ensure_punkt():
    """Download NLTK's punkt sentence tokenizer data if it is not installed yet."""
    for pkg in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


_ensure_punkt()


def split_sentences(article):
    """Sentences of an article: newlines -> spaces, nltk.sent_tokenize, drop
    sentences with fewer than 4 words, keep at most the first 150."""
    sents = nltk.sent_tokenize(article.replace("\n", " "))
    sents = [s.strip() for s in sents if len(s.split()) >= MIN_SENT_WORDS]
    return sents[:MAX_SENTS]


def tokens(text):
    """Lowercased word tokens, used by the oracle and the n-gram statistics."""
    return re.findall(r"\w+", text.lower())


def write_jsonl(path, rows):
    """Write a list of dicts to `path`, one JSON object per line (creates the folder)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path):
    """Read a JSONL file into a list of dicts, skipping blank lines."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
