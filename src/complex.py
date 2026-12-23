"""Load one complex and label every ligand atom it hands to the model.

parse_PDB returns the ligand as three flat tensors (Y, Y_t, Y_m) with no record
of which hetero residue each atom came from, and it selects
"not protein and not water", which sweeps in crystallisation additives
alongside the ligand of interest. `load` recovers that provenance from the
ProDy selection parse_PDB already returns, and asserts its own element indexing
reproduces parse_PDB's bitwise, so the two cannot drift apart.

Any element missing from LigandMPNN's table silently maps to index 0 and is
masked out of the conditioning entirely; `load` counts those rather than
letting them vanish.

Writes nothing.
"""

import numpy as np
import torch

from . import scoring


def load(pdb_path, device="cpu", all_atoms=False):
    """parse_PDB's protein dict, plus per-ligand-atom chain/resname/resnum labels.

    all_atoms fills xyz_37 past the backbone, which contact_type needs and
    nothing else does. It leaves X, mask, Y, Y_t, Y_m and S untouched, so a
    scoring run is unaffected by which way it is set.
    """
    scoring.vendored()
    from data_utils import element_list, parse_PDB

    protein, _, other_atoms, _, _ = parse_PDB(
        str(pdb_path), device=device, parse_all_atoms=all_atoms)
    if other_atoms is None:
        raise ValueError(f"{pdb_path}: no non-protein, non-water atoms")

    # range stops at len-1, not len: the last element of the table is unreachable.
    # Reproduced exactly, because the assertion below compares against parse_PDB.
    element_dict = dict(zip(element_list, range(1, len(element_list))))
    Y_t = np.array(
        [element_dict.get(e.upper(), 0) for e in other_atoms.getElements()], np.int32
    )
    keep = (Y_t != 1) & (Y_t != 0)
    unknown = int((Y_t == 0).sum())

    assert torch.equal(
        torch.tensor(Y_t[keep], device=device, dtype=torch.int32), protein["Y_t"]
    ), f"{pdb_path}: element indexing diverged from parse_PDB"

    elements = np.char.upper(other_atoms.getElements().astype(str))
    labels = {
        "resname": other_atoms.getResnames()[keep],
        "chid": other_atoms.getChids()[keep],
        "resnum": other_atoms.getResnums()[keep],
        "element": elements[keep],
        "name": other_atoms.getNames()[keep],
        "n_unknown_element": unknown,
        "dropped_elements": sorted(set(elements[Y_t == 0].tolist())),
    }
    return protein, labels


def restrict_to_target(protein, labels, target):
    """Mask every hetero atom outside the target residue, in every condition.

    get_nearest_neighbours pushes masked atoms to distance 1000 before taking
    the 25 nearest, so a masked additive cannot occupy a slot a target atom
    would otherwise fill.
    """
    keep = target_mask(labels, target)
    out = dict(protein)
    out["Y_m"] = protein["Y_m"] * torch.as_tensor(
        keep, device=protein["Y_m"].device, dtype=protein["Y_m"].dtype)
    assert out["Y_m"].sum() > 0, f"{target}: target ligand has no unmasked atoms"
    return out


def target_mask(labels, target):
    """Which of the ligand atoms parse_PDB returned belong to the chosen residue."""
    chid, resname, resnum = target
    return ((labels["chid"] == chid) & (labels["resname"] == resname)
            & (labels["resnum"].astype(int) == int(resnum)))


def features(protein, atom_context_num, seed, model_type="ligand_mpnn", **kwargs):
    """featurize() plus the batch_size and randn keys the scoring methods expect."""
    scoring.vendored()
    from data_utils import featurize

    protein = dict(protein)
    # run.py designs every chain unless told otherwise; match that default.
    protein.setdefault("chain_mask", torch.ones_like(protein["mask"]))
    feature_dict = featurize(
        protein,
        number_of_ligand_atoms=atom_context_num,
        model_type=model_type,
        **kwargs,
    )
    feature_dict["batch_size"] = 1
    generator = torch.Generator(device="cpu").manual_seed(seed)
    feature_dict["randn"] = torch.randn(
        [1, feature_dict["mask"].shape[1]], generator=generator
    ).to(feature_dict["mask"].device)
    return feature_dict


def cbeta(protein):
    """Virtual CB per residue, by the same construction featurize uses."""
    N, CA, C = protein["X"][:, 0], protein["X"][:, 1], protein["X"][:, 2]
    b, c = CA - N, C - CA
    a = torch.cross(b, c, dim=-1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA


def distance_to_ligand(protein):
    """Per-residue distance from CB to the nearest unmasked ligand heavy atom."""
    Y, Y_m = protein["Y"], protein["Y_m"].bool()
    if not Y_m.any():
        return torch.full((protein["X"].shape[0],), float("inf"))
    d = torch.cdist(cbeta(protein), Y[Y_m])
    return d.min(dim=-1).values


# Hydrogen bonds are read off heavy-atom geometry because parse_PDB drops every
# hydrogen, so a donor and an acceptor are indistinguishable here: any N or O
# close to any ligand N or O counts. Sulfur is left out -- S...O contacts are
# real but weak, and including them would blur the one contrast the secondary
# hypothesis turns on. Slots are parse_PDB's xyz_37 ordering.
POLAR_SLOTS = (0, 4, 8, 9, 14, 15, 16, 17, 23, 24, 25, 26, 27, 29, 30, 31, 35, 36)
HBOND, CHARGED = 3.5, 4.0


def contact_distances(protein, labels, target, charged):
    """Per-residue nearest salt-bridge and hydrogen-bond distance to the target.

    Distances rather than classes, so varying either radius costs an analysis
    pass instead of a re-annotation. `charged` is the ligand's charged atom
    names. A ligand with no charged atom, or none with N or O, yields inf, which
    classifies as apolar under any radius.
    """
    is_target = target_mask(labels, target)
    present = protein["xyz_37_m"].bool()
    assert present[:, 5:].any(), "xyz_37 holds backbone only; load with all_atoms=True"

    Y = protein["Y"][torch.as_tensor(is_target, device=protein["Y"].device)]
    xyz = protein["xyz_37"]
    distance = torch.cdist(xyz.reshape(-1, 3), Y).reshape(len(xyz), xyz.shape[1], -1)
    distance = torch.where(present[..., None], distance, torch.inf)

    polar = torch.zeros(xyz.shape[1], dtype=torch.bool, device=xyz.device)
    polar[list(POLAR_SLOTS)] = True
    acceptor = torch.as_tensor(np.isin(labels["element"][is_target], ["N", "O"]))
    ionic = torch.as_tensor(np.isin(labels["name"][is_target], sorted(charged)))

    nearest = lambda d: (d.flatten(1).min(-1).values.cpu() if d.shape[-1]
                         else torch.full((len(d),), torch.inf))
    return nearest(distance[..., ionic]), nearest(distance[:, polar][..., acceptor])


def contact_type(salt, hbond, charged_radius=CHARGED, hbond_radius=HBOND):
    """Exclusive contact class from the two distances.

    A residue that is both charged and hydrogen-bonded is called charged: the
    classes have to be exclusive to be averaged over, and the charged claim is
    the stronger one.
    """
    return np.where(salt < charged_radius, "charged",
                    np.where(hbond < hbond_radius, "hbond", "apolar"))
