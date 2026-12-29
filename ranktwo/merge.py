"""Compare pooled top two with one winner per source on fixed candidate unions."""

import numpy as np

from .statistics import paired


def top_two(relevant, source):
    """Count hits in the pooled and source-preserving top two.

    Input is sorted by descending retrieval score with a deterministic
    tie break. The last axis holds candidates. Source membership is binary.
    """
    hits, group = np.asarray(relevant, dtype=bool), np.asarray(source)
    if hits.shape != group.shape or hits.shape[-1] < 2 or not np.isin(group, (0, 1)).all():
        raise ValueError("Expected aligned relevance and binary list membership.")
    alternate = group != group[..., :1]
    if not alternate.any(axis=-1).all():
        raise ValueError("A winner from each list must be available.")
    other = alternate.argmax(axis=-1)[..., None]
    second = np.take_along_axis(hits, other, axis=-1)[..., 0]
    return hits[..., :2].sum(axis=-1), hits[..., 0].astype(int) + second


def compare(data, held_out=False):
    rows = []
    for mode in ("one", "mix"):
        hits = data.get(mode + "_relevant", data["one_relevant"])
        pool, keep = top_two(hits, data[mode + "_source"])
        if mode == "one" and ((keep < pool) & hits[..., 0]).any():
            raise ValueError("With one match per source a correct winner cannot lose a hit.")
        delta = keep - pool
        # Ten merges share a photograph. Sign flips operate on photographs.
        prob = paired(delta.sum(axis=0))
        rows.append(dict(
            mode=mode, n=delta.size, pool=50 * pool.mean(), keep=50 * keep.mean(),
            gain=50 * delta.mean(), both_raw=100 * (pool == 2).mean(),
            both_keep=100 * (keep == 2).mean(), repairs=(delta > 0).sum(),
            harms=(delta < 0).sum(), p=prob, adj=min(1, prob * (8 if held_out else 16)),
        ))
    np.testing.assert_allclose(rows[0]["pool"], rows[1]["pool"], atol=1e-9)
    return rows


def split_probability(n, depth):
    """Rank distribution of the first other-source item given an equal random split."""
    if not (n >= 1 and 2 <= depth <= 2 * n):
        raise ValueError("Depth must be between 2 and the size of the union.")
    probability = np.zeros(depth)
    tail = 1.
    for r in range(2, min(n + 1, depth) + 1):
        probability[r - 1] = tail * n / (2 * n + 1 - r)
        tail *= (n + 1 - r) / (2 * n + 1 - r)
    return probability, tail


def expectation(data, rows):
    """Bound the population P@2 change using the exact pooled top twenty."""
    hits = data["one_relevant"][..., :20]
    weights, tail = split_probability(hits.shape[1], 20)
    lower = 50 * ((hits @ weights) - hits[..., 1]).mean()
    upper = lower + 50 * tail
    gain, sample = (row["gain"] for row in rows)
    return dict(
        delta_one=gain, sampled=sample, expected_lower=lower, expected_upper=upper,
        abs_gap=abs(sample - lower), crossing=-100 * lower / (gain - lower),
        cross_lo=-100 * upper / (gain - upper),
    )
