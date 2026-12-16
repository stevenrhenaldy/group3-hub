"""Find which experiment a submission file came from by comparing its labels.

Members sometimes upload a CSV on the Kaggle website without the `[member][exp-id]`
description prefix. The submitted labels are compared with `argmax(test_logits)` of every
merged bundle: a file made from a bundle agrees with it on (nearly) every test row, while two
different models of similar quality agree on roughly 95%.

Public interface:

    MIN_AGREEMENT = 0.995   the best bundle must agree on at least this share of rows ...
    MIN_MARGIN = 0.01       ... and beat the runner-up by at least this much, unless it is the
                            only bundle that agrees on every row

    parse_labels(text, filenames) -> str
        A submission CSV (`filename,label`) -> one digit per test file in `filenames` order.
        ValueError if a file is missing, repeated or unknown, or a label is not a class.

    decode(labels) -> numpy.ndarray     the stored digit string as class indices

    bundle_labels(snapshot) -> dict[str, numpy.ndarray]
        exp_id -> argmax(test_logits) for every experiment whose test logits load.

    best_match(labels, candidates) -> Match | None
        @dataclass(frozen=True) Match: exp_id: str; agreement: float
"""

from __future__ import annotations

import csv
import io
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from g3.data import N_CLASSES, N_TEST

log = logging.getLogger("hub")

MIN_AGREEMENT = 0.995
MIN_MARGIN = 0.01


@dataclass(frozen=True)
class Match:
    exp_id: str
    agreement: float


def parse_labels(text: str, filenames: Sequence[str]) -> str:
    """The labels of a submission CSV as one digit per test file, in `filenames` order."""
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    if reader.fieldnames is None or not {"filename", "label"} <= set(reader.fieldnames):
        raise ValueError("the file has no filename,label header")
    by_name: dict[str, str] = {}
    for row in reader:
        name, label = (row["filename"] or "").strip(), (row["label"] or "").strip()
        if name in by_name:
            raise ValueError(f"{name} appears twice")
        if label not in {str(c) for c in range(N_CLASSES)}:
            raise ValueError(f"{name} has label {label!r}, not a class index 0-{N_CLASSES - 1}")
        by_name[name] = label
    missing = [name for name in filenames if name not in by_name]
    if missing or len(by_name) != len(filenames):
        raise ValueError(f"the file does not list exactly the {len(filenames)} test files")
    return "".join(by_name[name] for name in filenames)


def decode(labels: str) -> np.ndarray:
    """A stored label string (one digit per test file) as an array of class indices."""
    return np.frombuffer(labels.encode("ascii"), dtype=np.uint8) - ord("0")


def bundle_labels(snapshot) -> dict[str, np.ndarray]:
    """argmax(test_logits) of every experiment in the snapshot whose logits load."""
    labels: dict[str, np.ndarray] = {}
    for exp_id, exp in snapshot.experiments.items():
        try:
            logits = np.load(exp.path / "test_logits.npy", allow_pickle=False)
        except (OSError, ValueError) as exc:
            log.warning("cannot read test logits of %s: %s", exp_id, exc)
            continue
        if logits.shape == (N_TEST, N_CLASSES):
            labels[exp_id] = logits.argmax(axis=1)
    return labels


def best_match(labels: str, candidates: Mapping[str, np.ndarray]) -> Match | None:
    """The experiment these labels came from, if one stands out clearly; else None."""
    submitted = decode(labels)
    scores = sorted(
        ((float(np.mean(submitted == predicted)), exp_id) for exp_id, predicted in candidates.items()),
        reverse=True,
    )
    if not scores:
        return None
    best, exp_id = scores[0]
    runner_up = scores[1][0] if len(scores) > 1 else 0.0
    # An exact copy of one bundle is certain, however similar the next one is (soups that share
    # runs agree on over 99%). Two identical bundles stay ambiguous.
    exact = best == 1.0 and runner_up < 1.0
    if not exact and (best < MIN_AGREEMENT or best - runner_up < MIN_MARGIN):
        return None
    return Match(exp_id=exp_id, agreement=best)
