"""Which ligand atoms carry charge at physiological pH.

The contact types need this and the model never sees it: the conditioning
tensors carry element and coordinate and nothing else. Charge has to come from
outside the structure, so it comes from the PDB chemical component dictionary,
which gives bonds, atom names and elements for every ligand in the test set.

The CCD's own formal charges describe an idealised, usually neutral form --
ATP's phosphates are recorded uncharged, haem's pyrrole nitrogens are not -- so
they cannot be trusted alone. What is asked instead is which functional groups
are ionised at pH 7, by substructure match; the CCD's charges enter only
through the two patterns that look for an explicit ion.

Writes data/components/{CCD}.cif, a cache of exactly what RCSB served.
"""

import urllib.request
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")  # CCD ideal coordinates are flagged 2D; the warning is noise

BOND_ORDER = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE,
              "TRIP": Chem.BondType.TRIPLE, "AROM": Chem.BondType.AROMATIC}

# Ionised at pH 7. Phosphate takes one acidic oxygen, not two, because a
# phosphodiester backbone carries a charge on every bridging phosphorus.
PATTERNS = {
    "carboxylate": "[CX3](=O)[OX1H0-,OX2H1]",
    "phosphate": "[PX4](=O)[OX1H0-,OX2H1]",
    "sulfonate": "[SX4](=O)(=O)[OX1H0-,OX2H1]",
    "amine": "[NX3;!$(N[#6]=[O,S,N]);!$(N[a]);!$(N[#7,#8]);!$(N=*)]",
    "amidine": "[CX3](=[NX2,NX3+,nX3+])[NX3,nX3]",
    "tetrazole": "[nX3H1,nX2-]1nnnc1",
    "cation": "[#7+,#15+,#16+;!$([#7+][#8-])]",
    "anion": "[O-,S-,N-;!$([#8-][#7+])]",
    # Only in the loose rule: both sit near pH 7 rather than safely past it.
    # Imidazole's pKa is about 6, so it is partly protonated; an aniline
    # nitrogen is nearer 4.6 and is mostly not, which is why `amine` excludes
    # it. Including them asks whether the result survives over-calling charge.
    "imidazole": "[nX3H1,nX2]1cncc1",
    "aniline": "[NX3;$(N[a]);!$(N[#6]=[O,S,N]);!$(N=*)]",
}
QUERIES = {name: Chem.MolFromSmarts(s) for name, s in PATTERNS.items()}
assert all(QUERIES.values()), "unparsable SMARTS"

# `current` is the published rule and reproduces contacts.parquet exactly.
# `strict` keeps only groups whose pH-7 charge is not in doubt -- the three
# strong acids, tetrazole, and an explicit formal charge -- dropping `amine`,
# which is the most permissive pattern here, and `amidine` with it. `loose`
# over-calls instead. The report's largest number rests on this definition and
# nothing had measured how much it moves when the definition moves.
PUBLISHED = ("carboxylate", "phosphate", "sulfonate", "amine", "amidine",
             "tetrazole", "cation", "anion")
RULES = {
    "strict": ("carboxylate", "phosphate", "sulfonate", "tetrazole", "cation", "anion"),
    "current": PUBLISHED,
    "loose": PUBLISHED + ("imidazole", "aniline"),
}


def charged_atoms(resname, cache, rule="current"):
    """Every heavy atom of the ligand, flagged for membership of a pH-7 ion.

    The whole mapping rather than just the hits, so a caller can tell an
    uncharged ligand from a component whose atom names do not match the
    structure it is supposed to describe.
    """
    mol, index = molecule(component(resname, cache))
    hits = set()
    for name in RULES[rule]:
        for match in mol.GetSubstructMatches(QUERIES[name]):
            hits.update(match)
    return {name: i in hits for name, i in index.items()
            if mol.GetAtomWithIdx(i).GetAtomicNum() > 1}


def molecule(cif):
    """An RDKit molecule from a CCD component, with hydrogens kept explicit.

    Kept explicit because the patterns above distinguish -OH from -O(-) by
    connection count, which collapses the moment hydrogens are implicit.
    """
    mol, index = Chem.RWMol(), {}
    for atom in rows(cif, "chem_comp_atom"):
        element = Chem.Atom(atom["type_symbol"].capitalize())
        # A handful of entries leave the charge unset rather than zero.
        element.SetFormalCharge(int(atom["charge"].replace("?", "0")))
        element.SetNoImplicit(True)
        index[atom["atom_id"]] = mol.AddAtom(element)
    for bond in rows(cif, "chem_comp_bond"):
        mol.AddBond(index[bond["atom_id_1"]], index[bond["atom_id_2"]],
                    BOND_ORDER[bond["value_order"]])
    built = mol.GetMol()
    # Raises on a component whose own valences do not add up. One does: 6XP
    # draws C15 with four connections and a double bond. The contact cut drops
    # it rather than guessing which of the two bonds the depositor meant.
    Chem.SanitizeMol(built)
    return built, index


def component(resname, cache):
    """The CCD entry for one residue name, downloaded once and cached."""
    path = Path(cache) / f"{resname}.cif"
    if not path.exists():
        urllib.request.urlretrieve(
            f"https://files.rcsb.org/ligands/download/{resname}.cif", path)
    return path.read_text()


def rows(cif, block):
    """One dict per row of a named mmCIF loop, keyed by the tag after the dot.

    Enough of mmCIF for the two loops read here: whitespace columns, with the
    double quotes the dictionary puts around a primed atom name removed. A
    value containing a space would need a real parser; none here does.
    """
    unquote = lambda f: f[1:-1] if len(f) > 1 and f[0] == f[-1] == '"' else f
    header, out = [], []
    for line in cif.splitlines():
        if line.startswith(f"_{block}."):
            header.append(line.split(".", 1)[1].strip())
        elif header:
            if line.startswith(("#", "_", "loop_")):
                break
            out.append(dict(zip(header, map(unquote, line.split()))))
    return out
