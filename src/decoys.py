"""C5: a different molecule in the same pocket, posed to match the target's shape.

A decoy changes shape and chemistry at once, so one decoy per target settles
nothing. The library below spans a range of shape match instead, so that dNLL
can be regressed on mismatch and the intercept read as the cost of changing
chemistry at matched shape.

Candidates are the other targets in the manifest: real ligands in real
conformations, already fetched, already filtered to the same drug-like range.

Shape is measured with one radius for every heavy atom. Element-specific radii
would let chemistry leak into the axis that is supposed to be free of it.

Writes nothing.
"""

import itertools

import numpy as np

RADIUS, WEIGHT = 1.7, 2.7  # the usual hard-sphere Gaussian: p = 2.7 at the vdW radius
ALPHA = np.pi * (3 * WEIGHT / (4 * np.pi * RADIUS ** 3)) ** (2 / 3)


def axes(coords):
    """Principal axes as columns, and the scale-free moment ratios beside them."""
    centred = coords - coords.mean(0)
    moments, vectors = np.linalg.eigh(centred.T @ centred)
    return vectors, moments / moments.sum()


def _proper_rotations():
    """The 24 axis assignments that are rotations: 6 orderings, 4 usable sign choices."""
    out = [np.eye(3)[list(p)] * np.array(s)[:, None]
           for p in itertools.permutations(range(3))
           for s in itertools.product((1, -1), repeat=3)]
    return np.array([m for m in out if np.linalg.det(m) > 0])


ROTATIONS = _proper_rotations()


def poses(decoy, target):
    """The decoy in each of the 24 alignments of its principal frame onto the target's."""
    local = (decoy - decoy.mean(0)) @ axes(decoy)[0]
    return np.einsum("ij,rjk,lk->ril", local, ROTATIONS, axes(target)[0]) + target.mean(0)


def overlap(a, b):
    """Gaussian volume Tanimoto: 1 for coincident clouds, 0 for distant ones.

    The Gaussian prefactor is the same for every pair here and cancels in the
    ratio, so only the exponent is kept.
    """
    volume = lambda x, y: np.exp(
        -0.5 * ALPHA * ((x[:, None] - y[None]) ** 2).sum(-1)).sum()
    together = volume(a, b)
    return together / (volume(a, a) + volume(b, b) - together)


def pose(decoy, target, keepout, clash=2.0):
    """Best-overlapping alignment that keeps every atom clear of the protein.

    None when all 24 clash, which is the honest answer for a decoy that cannot
    be put in this pocket at all. The bound is inclusive so that a molecule
    posed onto itself is never rejected by its own clearance.
    """
    clear = [p for p in poses(decoy, target)
             if ((p[:, None] - keepout[None]) ** 2).sum(-1).min() >= clash ** 2]
    if not clear:
        return None
    return max(((overlap(p, target), p) for p in clear), key=lambda s: s[0])


def library(target, pool, keepout, count=8, size=0.5, nearest=40, clash=2.0):
    """`count` decoys spanning the shape match actually achievable in this pocket.

    Candidates are cut to a comparable heavy-atom count, ranked by how close
    their moment ratios are, then spread evenly over the overlap they achieve:
    a library clustered at one match quality cannot identify an intercept.
    """
    ratios = axes(target)[1]
    comparable = [(np.linalg.norm(axes(c)[1] - ratios), name, c) for name, c in pool
                  if abs(np.log(len(c) / len(target))) <= np.log(1 + size)]
    posed = []
    for _, name, candidate in sorted(comparable, key=lambda c: c[0])[:nearest]:
        placed = pose(candidate, target, keepout, clash)
        if placed is not None:
            posed.append((placed[0], name, placed[1]))
    posed.sort()
    # Even steps through the ranked list, so the spread is over achieved match
    # rather than over the ranking the filters happened to produce.
    picks = np.linspace(0, len(posed) - 1, min(count, len(posed))).round().astype(int)
    return [posed[i] for i in dict.fromkeys(picks.tolist())]
