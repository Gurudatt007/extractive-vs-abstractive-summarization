"""Tests for src/annotation.py: Cohen's kappa and reading the label files."""
import math

import pytest

import annotation
from annotation import cohen_kappa


def test_kappa_known_value():
    # observed 0.8, expected by chance 0.4 -> (0.8 - 0.4) / (1 - 0.4)
    assert cohen_kappa(list("aabbc"), list("aabbb")) == pytest.approx(2 / 3)


def test_kappa_perfect_agreement():
    assert cohen_kappa(["faithful", "major"], ["faithful", "major"]) == pytest.approx(1.0)


def test_kappa_empty_is_nan():
    assert math.isnan(cohen_kappa([], []))


def test_read_labels_ignores_invalid_labels(tmp_path, monkeypatch):
    (tmp_path / "annotation").mkdir()
    (tmp_path / "annotation" / "labels_A.csv").write_text(
        "item,label,notes\nitem_01,Faithful,\nitem_02,major,x\nitem_03,,\nitem_04,typo,\n")
    monkeypatch.chdir(tmp_path)
    assert annotation.read_labels("A") == {"item_01": "faithful", "item_02": "major"}


def test_committed_annotation_results_reproduce():
    """The committed labels give the agreement reported in the paper (kappa 0.74)."""
    a, b = annotation.read_labels("A"), annotation.read_labels("B")
    shared = sorted(set(a) & set(b))
    assert len(shared) == 40
    assert cohen_kappa([a[i] for i in shared], [b[i] for i in shared]) == pytest.approx(0.738, abs=1e-3)
