"""Crawl depth policy (current build).

A single depth budget is fitted on the whole crawl record and applied to every
path class.  That is fine while one class dominates the site, but it cannot
serve classes whose reachable depth is much smaller or much larger.
"""

from __future__ import annotations

_MAGIC = b"DC0"


def _best_limit(rows):
    best = -1.0
    best_limit = 1
    for limit in range(1, 8):
        tp = fp = fn = 0
        for depth, label in rows:
            pred = 1 if depth <= limit else 0
            if pred and label:
                tp += 1
            elif pred and not label:
                fp += 1
            elif label and not pred:
                fn += 1
        if tp == 0:
            continue
        score = (2.0 * tp) / (2.0 * tp + fp + fn)
        if score > best:
            best = score
            best_limit = limit
    return best_limit


def fit(samples):
    rows = [(int(sample["depth"]), 1 if sample["reach"] else 0) for sample in samples]
    return {"limit": _best_limit(rows)}


def score(model, queries):
    limit = model["limit"]
    return [1 if int(q["depth"]) <= limit else 0 for q in queries]


def serialize(model):
    return _MAGIC + bytes([int(model["limit"])])


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) != len(_MAGIC) + 1:
        raise ValueError("bad depth table")
    return {"limit": data[len(_MAGIC)]}
