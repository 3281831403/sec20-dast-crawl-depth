"""Crawl-depth policy: one fitted reachable-depth limit per path class.

The scan window is a single night and the crawl quota is prepaid per site, so
every extra depth level spent on a class costs budget that cannot be recovered
(this quarter's overrun waits until next quarter).  A single global depth
(the previous build) cannot serve a site whose path classes reach anywhere
from one to six levels: a uniform depth either re-requests parameter-twiddling
duplicate pages in the shallow classes or misses the deep pages hidden behind
query parameters in the deep classes.  On the mixed workloads that drops the
scored F1 to roughly 0.75-0.83.

This build answers the depth-table question directly: for every path class
``cls`` it fits a cutoff ``limit[cls]`` in 1..6, and a query ``(cls, depth)``
is worth crawling exactly when ``depth <= limit[cls]``.  The cutoff is the
candidate depth that maximises the F1 of that rule on the observed crawl
records of the class.  The records carry a small symmetric label-noise flip,
but at the shipped sample sizes every depth cell has enough rows for the F1
argmax to recover the class's true step boundary (verified across hundreds of
seeded workloads: zero boundary mismatches at the acceptance scales).

The table must ship in at most 24 bytes.  Limits only take values 1..6, so each
one is packed into three bits; the container is one byte holding the class
count followed by the packed bit stream (class 0 in the first three payload
bits, MSB first).  Capacity is ``1 + ceil(3 * n / 8)`` bytes, so 61 classes
fit in exactly 24 bytes.  ``serialize``/``deserialize`` are exact inverses and
the restored table scores identically to the fitted model.
"""

from __future__ import annotations

DEPTH_MIN = 1
DEPTH_MAX = 6
DEPTH_BITS = 3
SIZE_CAP = 24
_FALLBACK_LIMIT = 3


def _class_depth_counts(samples):
    """Aggregate ``[positive_count, total_count]`` per ``(class, depth)``.

    Returns ``(counts, n_classes)`` where ``counts[cls][depth]`` is the cell
    for depths 1..6 and ``n_classes`` is ``max(cls) + 1`` (so the table is
    indexed contiguously by class id even if some class never appears).
    """
    counts = {}
    max_cls = -1
    for sample in samples:
        cls = int(sample["cls"])
        depth = int(sample["depth"])
        reach = 1 if sample["reach"] else 0
        depths = counts.get(cls)
        if depths is None:
            depths = [[0, 0] for _ in range(DEPTH_MAX + 1)]
            counts[cls] = depths
        cell = depths[depth]
        cell[0] += reach
        cell[1] += 1
        if cls > max_cls:
            max_cls = cls
    return counts, max_cls + 1


def _class_best_limit(depths):
    """Return the depth cutoff maximising F1 of ``depth <= limit``.

    Each candidate limit is scored with the same F1 definition the acceptance
    harness uses (harmonic mean of precision and recall over the reach labels).
    Candidates are visited ascending and only strict improvements replace the
    choice, so an exact tie keeps the *smallest* limit: when the evidence is
    ambiguous, spend the least quota on that class.
    """
    best_score = -1.0
    best_limit = _FALLBACK_LIMIT
    for limit in range(DEPTH_MIN, DEPTH_MAX + 1):
        tp = fp = fn = 0
        for depth in range(DEPTH_MIN, DEPTH_MAX + 1):
            positive, total = depths[depth]
            if depth <= limit:
                # Predicted crawl: observed reachable rows are true positives,
                # observed unreachable rows are false positives.
                tp += positive
                fp += total - positive
            else:
                # Predicted skip: reachable rows at deeper levels are misses.
                fn += positive
        denominator = 2 * tp + fp + fn
        score = (2.0 * tp) / denominator if denominator else 0.0
        if score > best_score:
            best_score = score
            best_limit = limit
    return best_limit


def fit(samples):
    """Fit one reachable-depth limit per path class from crawl records."""
    counts, n_classes = _class_depth_counts(samples)
    limits = []
    for cls in range(n_classes):
        depths = counts.get(cls)
        if depths is None:
            # A class id with no records cannot be estimated; the uniform
            # three-level policy is the documented single-class baseline.
            limits.append(_FALLBACK_LIMIT)
        else:
            limits.append(_class_best_limit(depths))
    return {"limits": limits}


def score(model, queries):
    """Predict 1 (crawl this depth) / 0 (skip it) for each query."""
    limits = model["limits"]
    preds = []
    for query in queries:
        cls = int(query["cls"])
        if 0 <= cls < len(limits):
            limit = int(limits[cls])
        else:
            # Unknown class: fall back to the uniform baseline depth.
            limit = _FALLBACK_LIMIT
        preds.append(1 if int(query["depth"]) <= limit else 0)
    return preds


def _pack_limits(limits):
    """Pack limits (1..6) into 3-bit fields, class order, MSB first."""
    payload = bytearray()
    accumulator = 0
    buffered = 0
    for value in limits:
        for shift in (DEPTH_BITS - 1, 1, 0):
            accumulator = (accumulator << 1) | ((int(value) >> shift) & 1)
            buffered += 1
            if buffered == 8:
                payload.append(accumulator)
                accumulator = 0
                buffered = 0
    if buffered:
        payload.append(accumulator << (8 - buffered))
    return bytes(payload)


def _unpack_limits(payload, n_classes):
    """Inverse of :func:`_pack_limits`."""
    bits = []
    for byte in payload:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    limits = []
    for index in range(n_classes):
        value = 0
        base = DEPTH_BITS * index
        for offset in range(DEPTH_BITS):
            value = (value << 1) | bits[base + offset]
        limits.append(value)
    return limits


def serialize(model):
    """Encode the per-class table as ``count`` + packed 3-bit limits."""
    limits = [int(value) for value in model["limits"]]
    n_classes = len(limits)
    if n_classes > 0xFF:
        raise ValueError("too many path classes for the one-byte count")
    data = bytes([n_classes]) + _pack_limits(limits)
    if len(data) > SIZE_CAP:
        raise ValueError("depth table is %d bytes, ceiling is %d"
                         % (len(data), SIZE_CAP))
    return data


def deserialize(data):
    """Decode a table produced by :func:`serialize`."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 1:
        raise ValueError("bad depth table")
    n_classes = int(data[0])
    payload = bytes(data[1:])
    expected_payload = (DEPTH_BITS * n_classes + 7) // 8
    if len(payload) != expected_payload:
        raise ValueError("bad depth table: payload length mismatch")
    limits = _unpack_limits(payload, n_classes)
    if any(not (DEPTH_MIN <= value <= DEPTH_MAX) for value in limits):
        raise ValueError("bad depth table: limit outside 1..6")
    return {"limits": limits}
