"""The conditions of the paper's Table 1, as pure functions on (Y, Y_t, Y_m).

The model consumes exactly these three tensors: coordinates, an element index
into LigandMPNN's element table, and a mask. No bonds, no formal charges, no
atom names, no ligand identity. Permuting Y_t with Y held fixed therefore
changes element identity and nothing else, which is the causal handle the whole
project rests on.

Perturbations are applied to the tensors and never to the PDB, because ProDy
re-infers elements from atom names when the element column is blank, which
would silently discard the change.

Every condition acts only where Y_m is nonzero, so after restrict_to_target it
reaches the target ligand and nothing else. C5, the posed decoy, is the one
condition that moves geometry, and it lives in run/decoysweep.py because it
replaces the tensors outright rather than editing them.

Writes nothing.
"""

import torch

from src import channels

CARBON, NITROGEN, OXYGEN, SULFUR, XENON = 6, 7, 8, 16, 54
POLAR = (NITROGEN, OXYGEN, SULFUR)


def true_ligand(Y, Y_t, Y_m):
    """C0: the reference condition, and the input PMPNN sees under ProteinMPNN weights."""
    return Y, Y_t, Y_m


def remove_ligand(Y, Y_t, Y_m):
    """C1: ligand hidden from the model, same weights. Geometry untouched."""
    return Y, Y_t, torch.zeros_like(Y_m)


def set_element(Y, Y_t, Y_m, element=CARBON):
    """C3/C4: every visible ligand atom becomes one element."""
    return Y, torch.where(Y_m.bool(), torch.full_like(Y_t, element), Y_t), Y_m


def substitute_element(Y, Y_t, Y_m, source, target):
    """SWAP: every visible atom of one element becomes another, geometry fixed.

    Directed, so the displaced set is exactly the source element's atoms and is
    identical across every target sharing that source. The arms of one ladder
    are therefore matched on displacement by construction, not by weighting.
    """
    return Y, torch.where(Y_m.bool() & (Y_t == source),
                          torch.full_like(Y_t, target), Y_t), Y_m


def relabel_atom(Y, Y_t, Y_m, index, element=CARBON):
    """Saliency: one atom takes a new element. Geometry and mask bitwise fixed.

    Relabelling a carbon to carbon is a silent no-op, so the chemical arm is
    restricted to non-carbon atoms by the caller rather than filtered here.
    """
    out = Y_t.clone()
    out[index] = element
    return Y, out, Y_m


def hide_atom(Y, Y_t, Y_m, index):
    """Saliency: one atom leaves the conditioning. Geometry and labels fixed.

    The counterpart to relabel_atom: that one asks whether an atom's identity
    matters, this one whether its presence does.
    """
    out = Y_m.clone()
    out[index] = 0
    return Y, Y_t, out


def permute_elements(Y, Y_t, Y_m, target=1.0, among=None, seed=0):
    """C2: relabel `target` of the displaceable atoms, element multiset preserved.

    Displaces within one atom of `target * displaceable()`, except that one swap
    is always made when the pool affords one, so a rung is never a silent no-op.
    """
    generator = torch.Generator().manual_seed(seed)
    pool = _pool(Y_t, Y_m, among)
    pool = pool[torch.randperm(len(pool), generator=generator)].tolist()
    labels = Y_t.cpu()[pool]
    pairs = _swap_pairs(labels.long())
    # Half rounds up, and a rung never falls to zero while a swap is available:
    # a rung that silently reproduced C7 would contribute a structural zero to
    # the dose-response curve, which is the one thing C5 must not do.
    keep = torch.randperm(len(pairs), generator=generator)[
        : max(1, int(target * len(pairs) + 0.5))]
    out = Y_t.clone()
    for i, j in (pairs[k] for k in keep.tolist()):
        out[pool[i]], out[pool[j]] = labels[j], labels[i]
    return Y, out, Y_m


def displaceable(Y_t, Y_m, among=None):
    """Visible atoms a multiset-preserving relabelling can reach; zero means a no-op.

    One less than the pool when the pool is odd, because the construction below
    moves atoms two at a time.
    """
    return 2 * len(_swap_pairs(Y_t.cpu()[_pool(Y_t, Y_m, among)].long()))


def displacement_fraction(before, after):
    """Fraction of the atoms the model could see whose element label changed."""
    visible = before["Y_m"].bool()
    changed = (before["Y_t"] != after["Y_t"]) & visible
    return float(changed.sum()) / float(visible.sum())


def _pool(Y_t, Y_m, among):
    """Indices of the atoms a permutation may touch. CPU, so a seed means the
    same permutation whatever device the tensors are on."""
    Y_t = Y_t.cpu()
    keep = Y_m.cpu().bool()
    if among is not None:
        keep = keep & torch.isin(Y_t, torch.tensor(among, dtype=Y_t.dtype))
    return keep.nonzero().flatten()


def _swap_pairs(elements):
    """Disjoint pairs of unlike atoms, as many as the element multiset allows.

    Lay the atoms out in blocks of one element, longest block first, and pair
    position i with i + h for h = max(longest block, ceil(n/2)). The two members
    of a pair are always in different blocks, since positions within one block
    differ by less than its length and every length is at most h. That is also
    the maximum: each pair needs an atom from outside the longest block, so
    there can be no more than n - h of them.
    """
    n = len(elements)
    if n < 2:
        return []
    counts = torch.bincount(elements)
    by_element = torch.argsort(elements, stable=True)
    order = by_element[torch.argsort(-counts[elements[by_element]], stable=True)]
    h = max(int(counts.max()), (n + 1) // 2)
    return [(int(order[i]), int(order[i + h])) for i in range(n - h)]


def apply(protein, perturbation, **kwargs):
    """Return a shallow copy of the protein dict with the perturbation applied."""
    out = dict(protein)
    out["Y"], out["Y_t"], out["Y_m"] = perturbation(
        protein["Y"], protein["Y_t"], protein["Y_m"], **kwargs
    )
    assert torch.equal(out["Y"], protein["Y"]), "perturbation moved ligand geometry"
    return out


CONDITIONS = {
    "C0": (true_ligand, {}),
    "C1": (remove_ligand, {}),
    "C2-25": (permute_elements, {"target": 0.25}),
    "C2-50": (permute_elements, {"target": 0.50}),
    "C2-100": (permute_elements, {"target": 1.00}),
    "C3": (set_element, {"element": CARBON}),
    "C4": (set_element, {"element": XENON}),
    # Not in the paper's table. PMPNN is ProteinMPNN on the same pockets, kept
    # for continuity with the published 13-point figure but never a baseline:
    # it has 48 edges to LigandMPNN's 32, so it is not weight-matched. C2-NOS
    # permutes within N/O/S only, a displacement-matched partner for C2-25.
    "PMPNN": (true_ligand, {}),
    "C2-NOS": (permute_elements, {"among": POLAR}),
}

# The channel ablations leave the tensors alone and mask the weights
# instead; see src/channels.py. They share C0's input so the sweep loop
# needs no special case.
CONDITIONS.update({name: (true_ligand, {}) for name in channels.ABLATIONS})

# C6 zeroes all 147 columns, which is a vector the model never meets: even a
# padding atom has Y_t = 0 and so lights column 0, group 0 and period 0. C6n
# is the in-distribution counterpart -- the element index set to the table's
# own null entry, the atom still visible and still carrying geometry -- so the
# pair separates "no chemical information" from "no input the model knows".
CONDITIONS["C6n"] = (set_element, {"element": 0})

# The isosteric ladder. Each source element gets a same-group arm, where the
# substitute sits directly below it in the periodic table, and one or two
# same-period arms, where it sits beside it. Every arm of one source displaces
# exactly the same atoms, so the comparison within a source needs no matching.
#
# Sources are the three elements the test set can power: C 7031 atoms, O 1094,
# N 1053 across the 317 targets. F 104 carries the halogen arm; S, P, Br and I
# are reported where they appear and claimed for nothing.
SILICON, PHOSPHORUS, FLUORINE, CHLORINE = 14, 15, 9, 17
LADDER = {
    "SWAP-O>S": (OXYGEN, SULFUR), "SWAP-O>N": (OXYGEN, NITROGEN),
    "SWAP-O>C": (OXYGEN, CARBON),
    "SWAP-N>P": (NITROGEN, PHOSPHORUS), "SWAP-N>O": (NITROGEN, OXYGEN),
    "SWAP-N>C": (NITROGEN, CARBON),
    "SWAP-C>Si": (CARBON, SILICON), "SWAP-C>N": (CARBON, NITROGEN),
    "SWAP-C>O": (CARBON, OXYGEN),
    "SWAP-S>O": (SULFUR, OXYGEN), "SWAP-F>Cl": (FLUORINE, CHLORINE),
}
CONDITIONS.update({name: (substitute_element, {"source": s, "target": t})
                   for name, (s, t) in LADDER.items()})
