"""Per-complex scalars computed from model output.

recovery  : fraction of selected positions whose argmax matches the native residue
nll       : mean negative log probability of the native residue at those positions

Both take an explicit position mask, because every number in this project is
restricted to a residue set defined by distance to the ligand, and that
restriction is the thing most likely to differ from the published protocol.

Writes nothing.
"""

import torch

# Pre-specified 2026-12-04, before any chemistry condition had been scored: the
# smallest chemical effect worth calling meaningful is 10% of the measured
# ligand-conditioning benefit, C1 -> C0 = 0.2067 recovery and 0.5935 nats over
# 317 complexes. An effect whose interval excludes this bounds chemistry below
# a tenth of what the ligand buys; the margin is not to be revised afterwards.
EQUIVALENCE_MARGIN = {"recovery": 0.0207, "nll": 0.0593}


def recovery(predicted, native, mask):
    """Fraction of masked positions where the predicted residue is the native one."""
    assert mask.any(), "empty position mask"
    return float(((predicted == native) & mask).sum()) / float(mask.sum())


def nll(log_probs, native, mask):
    """Mean negative log probability of the native residue over masked positions."""
    assert mask.any(), "empty position mask"
    picked = log_probs.gather(-1, native.long().unsqueeze(-1)).squeeze(-1)
    return float(-(picked[mask]).mean())


def jensen_shannon(log_p, log_q):
    """JSD in bits between two rows of log probabilities.

    Stored rows are the 20 amino acids out of a 21-way softmax, so they are
    renormalised here rather than assumed to sum to one.
    """
    p, q = log_p.exp(), log_q.exp()
    p, q = p / p.sum(-1, keepdim=True), q / q.sum(-1, keepdim=True)
    m = 0.5 * (p + q)
    # a * log(a/m) is 0 at a = 0; clamping the ratio keeps the log finite there.
    divergence = lambda a: (a * (a / m).clamp_min(1e-12).log2()).sum(-1)
    return 0.5 * (divergence(p) + divergence(q))


def bootstrap(per_complex, resamples=10000, seed=0, alpha=0.05):
    """Percentile interval over complexes, returned as (mean, lo, hi).

    Complexes, never residues: residues within one protein are strongly
    correlated, so resampling them would invent precision the data lacks.
    """
    values = torch.as_tensor(per_complex, dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randint(len(values), (resamples, len(values)), generator=generator)
    means = values[draws].mean(dim=1)
    bounds = torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64)
    lo, hi = torch.quantile(means, bounds).tolist()
    return float(values.mean()), lo, hi


def over_complexes(statistic, complexes, resamples=4000, seed=0):
    """Complex-level bootstrap of any statistic that takes a list of complexes.

    bootstrap() above resamples a column of per-complex numbers; this resamples
    the complexes themselves, which is what a ratio of two means needs.
    """
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randint(len(complexes), (resamples, len(complexes)), generator=generator)
    values = [statistic([complexes[i] for i in row.tolist()]) for row in draws]
    bounds = torch.tensor([0.025, 0.975], dtype=torch.float64)
    lo, hi = torch.quantile(torch.tensor(values, dtype=torch.float64), bounds).tolist()
    return statistic(complexes), lo, hi


def pooled(per_complex, weights=None):
    """Macro mean over complexes, or micro mean when per-position weights are given."""
    values = torch.as_tensor(per_complex, dtype=torch.float64)
    if weights is None:
        return float(values.mean())
    w = torch.as_tensor(weights, dtype=torch.float64)
    return float((values * w).sum() / w.sum())
