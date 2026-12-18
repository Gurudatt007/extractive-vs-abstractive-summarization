"""Pytest setup: make the project's modules importable and run tests from the project root.

Run all tests (from the project root):  pytest -q
The tests are offline and fast: no model weights or dataset downloads are needed.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # for demo.py
for sub in ("src", os.path.join("src", "extractive"), os.path.join("src", "abstractive")):
    sys.path.insert(0, os.path.join(ROOT, sub))


@pytest.fixture(autouse=True)
def project_root(monkeypatch):
    """Scripts use paths relative to the project root (data/, outputs/, results/)."""
    monkeypatch.chdir(ROOT)
