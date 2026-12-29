"""Two-sided paired tests. Aggregate repeated observations before calling."""

from collections import Counter
import numpy as np


def clustered(values, groups):
    """Sum per-item changes over items sharing a template or a sentence."""
    _, index = np.unique(groups, return_inverse=True)
    return np.bincount(index.ravel(), weights=values)


def _integers(values):
    x = np.asarray(values)
    if x.ndim != 1 or not np.isfinite(x).all() or not np.allclose(x, np.rint(x), rtol=0, atol=1e-6):
        raise ValueError("Use integer contrasts or scale fractions by a common denominator.")
    return np.rint(x).astype(np.int64)


def exact(values):
    """Exact sign-flip tail mass by dynamic programming over integer sums."""
    x = _integers(values)
    mass = {0: 1}
    for delta in x[x != 0].tolist():
        out = Counter()
        for total, count in mass.items():
            out[total + delta] += count
            out[total - delta] += count
        mass = out
    threshold = abs(x.sum())
    return sum(v for k, v in mass.items() if abs(k) >= threshold) / sum(mass.values())


def paired(values, draws=100_000, seed=69011):
    """Sample the sign-flip null using bins of equal absolute change."""
    x = _integers(values)
    rng = np.random.default_rng(seed)
    simulated = np.zeros(draws, dtype=np.int64)
    for size, count in sorted(Counter(abs(x)).items()):
        if size:
            simulated += size * (2 * rng.binomial(count, 0.5, draws) - count)
    return (1 + (abs(simulated) >= abs(x.sum())).sum()) / (draws + 1)
