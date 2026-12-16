"""Linking submission files to experiments by their labels."""

from __future__ import annotations

import numpy as np
import pytest

from hub.matching import Match, best_match, parse_labels

NAMES = [f"{i}.npy" for i in range(1000)]


def _csv(labels, names=NAMES, header="filename,label") -> str:
    return header + "\n" + "".join(f"{n},{y}\n" for n, y in zip(names, labels))


def test_parse_labels_orders_by_test_filenames():
    labels = [i % 5 for i in range(1000)]
    shuffled = list(zip(NAMES, labels))[::-1]
    text = "﻿filename,label\r\n" + "".join(f"{n},{y}\r\n" for n, y in shuffled)
    assert parse_labels(text, NAMES) == "".join(map(str, labels))


@pytest.mark.parametrize(("text", "fragment"), [
    ("id,class\n0.npy,1\n", "header"),
    (_csv([0] * 999, NAMES[:999]), "exactly"),
    (_csv([0] * 1000) + "extra.npy,1\n", "exactly"),
    (_csv([0] * 1000) + "0.npy,1\n", "twice"),
    (_csv([7] + [0] * 999), "not a class"),
    (_csv(["1.0"] + [0] * 999), "not a class"),
])
def test_parse_labels_rejects_files_that_are_not_full_submissions(text, fragment):
    with pytest.raises(ValueError, match=fragment):
        parse_labels(text, NAMES)


def _labels(array) -> str:
    return "".join(map(str, array))


def test_best_match_needs_near_identity_and_a_clear_winner():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 5, 1000)
    b = a.copy()
    b[:50] = (b[:50] + 1) % 5  # a similar model: 95% agreement
    near_a = a.copy()
    near_a[:4] = (near_a[:4] + 1) % 5

    assert best_match(_labels(near_a), {"a": a, "b": b}) == Match("a", 0.996)
    assert best_match(_labels(b[:1000]), {"a": a}) is None  # 95%: too far from a
    assert best_match(_labels(a), {"a": a, "copy": a.copy()}) is None  # two identical bundles
    assert best_match(_labels(a), {}) is None


def test_exact_copy_wins_over_a_nearly_identical_bundle():
    a = np.random.default_rng(0).integers(0, 5, 1000)
    sibling = a.copy()
    sibling[:8] = (sibling[:8] + 1) % 5  # soups sharing most runs: 99.2%
    almost = a.copy()
    almost[:1] = (almost[:1] + 1) % 5

    assert best_match(_labels(a), {"a": a, "sibling": sibling}) == Match("a", 1.0)
    assert best_match(_labels(almost), {"a": a, "sibling": sibling}) is None  # not exact: still ambiguous
