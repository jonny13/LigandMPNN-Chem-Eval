"""Choose one target ligand per complex and write the manifest.

parse_PDB selects "not protein and not water", sweeping crystallisation
additives in alongside the ligand. The target is the largest remaining hetero
residue; everything else is masked out of Y_m, so conditions differ only in it.

Writes manifest.csv, and a histogram of targets so a bad selection is visible.
"""

import argparse
import collections
import csv
import json
from pathlib import Path

from src import complex as cx

# Crystallisation additives, buffers and cryoprotectants big enough to survive
# the heavy-atom filter. Smaller ones fall out on count alone but are named
# anyway, so the list states the rule rather than its residue.
ADDITIVES = frozenset("""
    GOL EDO PEG PGE PG4 P6G 1PE SO4 PO4 ACT ACY MPD DMS TRS IMD MES EPE FMT
    CIT FLC TLA MLI BME DTT SCN AZI NO3 EOH IPA BTB BCT CAC SIN""".split())
MIN_HEAVY = 6


def residues(labels):
    """Hetero residues as (chain, resname, resnum) -> element counts."""
    groups = collections.defaultdict(collections.Counter)
    for chid, resname, resnum, element in zip(
        labels["chid"], labels["resname"], labels["resnum"], labels["element"]
    ):
        groups[(str(chid), str(resname), int(resnum))][str(element)] += 1
    return groups


def select_target(groups):
    """Largest non-additive hetero residue; ties to lowest chain, then lowest resnum."""
    eligible = {k: v for k, v in groups.items() if k[1] not in ADDITIVES}
    order = lambda kv: (-sum(kv[1].values()), kv[0][0], kv[0][2])
    ranked = sorted(eligible.items(), key=order)
    if not ranked or sum(ranked[0][1].values()) < MIN_HEAVY:
        return None
    return ranked[0]


def formula(counts):
    return "".join(f"{element}{n}" for element, n in sorted(counts.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids", required=True, nargs="+")
    p.add_argument("--structures", default="data/structures")
    p.add_argument("--convention", default="asu")
    p.add_argument("--cutoff", type=float, default=5.0)
    p.add_argument("--out", default="manifest.csv")
    a = p.parse_args()

    rows, dropped = [], []
    for ids_file in a.ids:
        for pdb in json.loads(Path(ids_file).read_text()):
            path = Path(a.structures) / f"{pdb}_{a.convention}.pdb"
            if not path.exists():
                dropped.append((pdb, "no structure file"))
                continue
            protein, labels = cx.load(path)
            groups = residues(labels)
            target = select_target(groups)
            if target is None:
                dropped.append((pdb, f"no hetero residue with >= {MIN_HEAVY} heavy atoms"))
                continue
            (chid, resname, resnum), counts = target
            restricted = cx.restrict_to_target(protein, labels, (chid, resname, resnum))
            near = (cx.distance_to_ligand(restricted) < a.cutoff) & protein["mask"].bool()
            rows.append({
                "pdb_id": pdb, "chain": chid, "resname": resname, "resnum": resnum,
                "n_heavy": sum(counts.values()), "formula": formula(counts),
                "n_pocket_residues": int(near.sum()),
                "n_other_het_residues": len(groups) - 1,
                "assembly": a.convention, "set": Path(ids_file).stem})

    with open(a.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} complexes written to {a.out}, {len(dropped)} dropped")
    for pdb, why in dropped:
        print(f"  dropped {pdb}: {why}")
    common = collections.Counter(r["resname"] for r in rows).most_common(12)
    print("most common targets:", " ".join(f"{n}x{r}" for r, n in common))
