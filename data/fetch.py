"""Download structures from RCSB in both assembly conventions.

Which convention reproduces the published recovery is unpinned and is settled
in gate G0, so both are fetched. PDB format, not mmCIF: LigandMPNN uses ProDy.

Writes data/structures/{pdb}_{convention}.pdb.
"""

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

SOURCE = {"asu": "{pdb}.pdb", "assembly1": "{pdb}.pdb1"}


def fetch(pdb, convention, out_dir):
    """Download one structure unless it is already present. Returns its path."""
    path = Path(out_dir) / f"{pdb}_{convention}.pdb"
    if not (path.exists() and path.stat().st_size):
        url = "https://files.rcsb.org/download/" + SOURCE[convention].format(pdb=pdb.lower())
        urllib.request.urlretrieve(url, path)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids", required=True, help="LigandMPNN training/test_*.json")
    p.add_argument("--convention", choices=sorted(SOURCE), required=True)
    p.add_argument("--out", default="data/structures")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    missing = []
    for pdb in json.loads(Path(a.ids).read_text()):
        try:
            fetch(pdb, a.convention, a.out)
        except urllib.error.HTTPError as e:
            missing.append(f"{pdb} HTTP {e.code}")
    print(f"{a.convention}: {len(missing)} unavailable {missing}")
