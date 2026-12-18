"""Tests for demo.py helpers that don't need model weights."""
from types import SimpleNamespace

import demo


def test_demo_uses_the_tuned_k():
    assert demo.K == 7


def test_load_input_from_text_files(tmp_path):
    article, reference = tmp_path / "my_article.txt", tmp_path / "ref.txt"
    article.write_text("An article with several words in it.")
    reference.write_text("A short reference.")
    args = SimpleNamespace(text_file=str(article), reference_file=str(reference), id=None)
    name, text, ref = demo.load_input(args)
    assert name == "my_article"
    assert text.startswith("An article") and ref == "A short reference."
