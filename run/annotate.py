"""Per-residue contact types for the scored table. No scoring of its own.

The positions are reselected exactly as the sweep selected them -- same load,
same target restriction, same 12 A cutoff on the same distance -- so the rows
come out in the sweep's order and the analysis can pair them positionally
instead of joining on a key that insertion codes make non-unique.

Charge is not in the structure, so it comes from the chemical component
dictionary; see src/chemistry.py for what that costs.

Writes contacts.parquet.
"""

import argparse
import collections
import csv
from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem

from src import chemistry
from src import complex as cx

ROOT = Path(__file__).resolve().parents[1]


def annotate(a):
    rows, dropped = [], []
    for r in csv.DictReader(open(a.manifest)):
        target = (r["chain"], r["resname"], r["resnum"])
        try:
            charge = chemistry.charged_atoms(r["resname"], a.components, a.rule)
        except Chem.rdchem.MolSanitizeException as e:
            dropped.append(f"{r['pdb_id']} {r['resname']} {e}")
            continue

        path = Path(a.structures) / f"{r['pdb_id']}_{r['assembly']}.pdb"
        protein, labels = cx.load(path, a.device, all_atoms=True)
        reference = cx.restrict_to_target(protein, labels, target)
        names = set(labels["name"][cx.target_mask(labels, target)].tolist())
        # Deposited atom names and the component's own names do drift apart --
        # 1elb's 0Z4 names an isopropyl C1'/C2'/C3' where the CCD says C7/C8/C9.
        # Guessing the correspondence would put charge on the wrong atoms, so
        # the complex leaves the contact-type cut and says so.
        if not names <= set(charge):
            dropped.append(f"{r['pdb_id']} {r['resname']} names {sorted(names - set(charge))}")
            continue
        salt, hbond = cx.contact_distances(
            reference, labels, target, {n for n, c in charge.items() if c})
        kinds = cx.contact_type(salt, hbond)
        distance = cx.distance_to_ligand(reference)
        indices = ((distance < a.cutoff) & reference["mask"].bool()).nonzero().flatten()
        # `row` is the position's rank within the complex, which is the sweep's
        # own order. (pdb_id, chain, residue_index) is not a key: parse_PDB
        # drops insertion codes, so 13 complexes collide on it.
        rows.extend({
            "pdb_id": r["pdb_id"], "row": k, "chain": reference["chain_letters"][i],
            "residue_index": int(reference["R_idx"][i]),
            "min_dist_to_ligand": float(distance[i]), "contact_type": str(kinds[i]),
            "dist_charged": float(salt[i]), "dist_hbond": float(hbond[i]),
            "n_charged_ligand_atoms": sum(charge.values()),
        } for k, i in enumerate(indices.tolist()))
        counts = collections.Counter(kinds[i] for i in indices.tolist())
        print(f"{r['pdb_id']} {r['resname']} n={len(indices)} "
              + " ".join(f"{k}={counts[k]}" for k in ("charged", "hbond", "apolar")),
              flush=True)
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"{len(rows)} rows -> {a.out}; dropped {len(dropped)} {dropped}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default=str(ROOT / "manifest.csv"))
    p.add_argument("--structures", default=str(ROOT / "data/structures"))
    p.add_argument("--components", default=str(ROOT / "data/components"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--cutoff", type=float, default=12.0)
    p.add_argument("--rule", default="current", choices=sorted(chemistry.RULES))
    p.add_argument("--out", default=str(ROOT / "contacts.parquet"))
    annotate(p.parse_args())
