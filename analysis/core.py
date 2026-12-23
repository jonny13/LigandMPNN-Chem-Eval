"""Condition effects, the C2 dose-response, and the three cuts of the table.

    python -m analysis.core summary
    python -m analysis.core strata

Both are pre-registered; the rules are the constants below and the verdict
logic that reads them. Exploratory re-cuts of the same tables live in
notebooks/, not here. Figures 1 to 4 render this module.
"""

import argparse
from pathlib import Path

import numpy as np

from src import frames, metrics

RUNGS = ("C2-25", "C2-50", "C2-100")
ORDER = ("PMPNN", "C1", *RUNGS, "C3", "C4", "C2-NOS")
STRATA_ORDER = ("C1", *RUNGS, "C3", "C4", "C2-NOS")

# Pre-specified 2026-12-06, before any contact type had been crossed with a
# score. Chemical sensitivity concentrates at hydrogen-bonded and charged
# contacts, tested as the per-complex polar-minus-apolar difference in dNLL,
# paired within complex: above zero supported, below refuted, inside this
# fraction of the pocket effect spread evenly, otherwise undecided. The
# fraction is the 10% already fixed for the primary question.
#
# The verdict is read from the nearest distance bin, not the whole pocket: a
# hydrogen bond is a 3.5 A contact by definition, so a pocket-wide contrast
# would confound contact type with distance. Both print; only MATCHED decides.
CONCENTRATION_MARGIN = 0.10
MATCHED = 0


def effects(frame, cutoff):
    """Per-complex jsd/dnll/drec for every condition, at the pocket cutoff."""
    pocket = frame[frame.distance < cutoff]
    out = {}
    for condition in frames.conditions(frame):
        columns = {f"{m}_{condition}": m for m in ("jsd", "dnll", "drec")}
        out[condition] = pocket[["pdb", *columns]].groupby("pdb").mean().rename(
            columns=columns)
    return out, len(pocket)


def summary(a):
    frame, displacement = frames.table(a.results)
    effect, n = effects(frame, a.cutoff)
    complexes = sorted(effect["C0"].index)
    margin = metrics.EQUIVALENCE_MARGIN
    print(f"{n} positions, {len(complexes)} complexes, {a.cutoff} A pocket")
    print(f"margin {margin['recovery']:.4f} recovery / {margin['nll']:.4f} nats, "
          f"pre-specified\n")
    print(f"{'cond':>7} {'disp':>5} | {'JSD vs C0 (bits)':>24} | "
          f"{'dNLL vs C0':>27} | {'drecovery':>26}")
    for condition in ORDER:
        cells = []
        for column, limit in (("jsd", None), ("dnll", margin["nll"]),
                              ("drec", margin["recovery"])):
            mean, lo, hi = metrics.bootstrap(effect[condition][column].values)
            tag = "" if limit is None else (
                " EQ " if hi < limit else " OVER" if lo > limit else " ~  ")
            cells.append(f"{mean:+.4f} [{lo:+.4f},{hi:+.4f}]{tag}")
        print(f"{condition:>7} {displacement[condition].mean():>5.2f} | {cells[0]:>24} | "
              f"{cells[1]:>27} | {cells[2]:>26}")
    print("\nEQ interval below the margin, OVER entirely above it, ~ straddles it")

    # Through the origin: zero displacement is C0, and zero effect by construction.
    def slope(sample):
        x = np.concatenate([displacement[c][sample].values for c in RUNGS])
        y = np.concatenate([effect[c].dnll[sample].values for c in RUNGS])
        return float((x * y).sum() / (x * x).sum())

    mean, lo, hi = metrics.over_complexes(slope, complexes)
    print(f"\nC2 dose-response {mean:.4f} nats per unit displacement [{lo:.4f}, {hi:.4f}]")
    print("a steric conditioning predicts 0.0 here")
    for condition in (*RUNGS, "C2-NOS", "C3", "C4"):
        observed = effect[condition].dnll.mean()
        predicted = mean * displacement[condition].mean()
        print(f"  {condition:>7} disp {displacement[condition].mean():.2f}  "
              f"observed {observed:.4f}  C2 trend {predicted:.4f}  "
              f"ratio {observed / predicted:.2f}")
    print("\nchemistry's share of the conditioning benefit, dNLL against C1's:")
    for condition in ("C2-100", "C3", "C4"):
        share = lambda s, c=condition: float(
            effect[c].dnll[s].mean() / effect["C1"].dnll[s].mean())
        mean, lo, hi = metrics.over_complexes(share, complexes)
        verdict = "ABOVE" if lo > a.share_margin else "below"
        print(f"  {condition:>7} {mean:.3f} [{lo:.3f}, {hi:.3f}]  {verdict} "
              f"the {a.share_margin:.0%} margin")


def distance_profile(frame, conditions):
    """The distance cut, and the monotonicity gate it has to pass.

    The gate asks that nothing rises with distance, not that every step falls:
    an outer bin where the effect has died leaves a difference consistent with
    zero, and demanding a strict decrease would fail a flat tail that is
    simply the absence of signal.
    """
    print(f"\n{'':>8} " + " ".join(f"{str(b):>22}" for b in sorted(
        frame.bin.unique(), key=lambda b: b.left)))
    failures = []
    for condition in conditions:
        column = "dnll_" + condition
        levels = frames.by_stratum(frame, column, "bin")
        order = sorted(levels, key=lambda b: b.left)
        print(f"{condition:>8} " + " ".join(f"{frames.cell(levels[b]):>22}" for b in order))
        for near, far in zip(order, order[1:]):
            subset = frame[frame.bin.isin([near, far])]
            difference = frames.contrast(subset, column, [near], stratum="bin")
            mean, lo, hi = frames.interval(difference)
            if hi < 0:
                failures.append(
                    f"{condition} {near}->{far} rises {mean:+.4f} [{lo:+.4f},{hi:+.4f}]")
    return failures


def strata(a):
    everything, _ = frames.table(a.results, a.contacts)
    pocket = everything[everything.distance < a.cutoff]
    print(f"{len(pocket)} positions in {pocket.pdb.nunique()} complexes within "
          f"{a.cutoff} A; {len(everything)} out to {frames.BINS[-1]} A")

    print("\n--- divergence first, then dNLL, both against C0, by contact type ---")
    counts = pocket.contact.value_counts()
    print(f"{'':>8} " + " ".join(
        f"{k + f' (n={counts.get(k, 0)})':>26}" for k in ("charged", "hbond", "apolar")))
    for condition in STRATA_ORDER:
        for metric in ("jsd", "dnll", "drec"):
            levels = frames.by_stratum(pocket, f"{metric}_{condition}", "contact")
            print(f"{condition if metric == 'jsd' else '':>8} " + " ".join(
                f"{frames.cell(levels[k]) if k in levels else '':>26}"
                for k in ("charged", "hbond", "apolar")) + f"  {metric}")

    print("\n--- secondary hypothesis: does chemistry concentrate at polar contacts? ---")
    print("pre-specified above; polar is charged or hbond, paired within complex")
    for kind, level in pocket.groupby("contact", observed=True).distance:
        print(f"  {kind:>8} mean distance {level.mean():.2f} A over {len(level)} residues")
    bins = sorted(pocket.bin.unique(), key=lambda b: b.left)
    matched = pocket[pocket.bin == bins[MATCHED]]
    for condition in STRATA_ORDER:
        column = "dnll_" + condition
        band = CONCENTRATION_MARGIN * abs(pocket.groupby("pdb")[column].mean().mean())
        cells = []
        for frame in (pocket, matched):
            difference = frames.contrast(frame, column, frames.POLAR)
            mean, lo, hi = frames.interval(difference)
            verdict = ("supported" if lo > 0 else "refuted" if hi < 0 else
                       "spread evenly" if -band < lo and hi < band else "undecided")
            cells.append(
                f"{mean:+.4f} [{lo:+.4f},{hi:+.4f}] n={len(difference):>3} {verdict:>13}")
        print(f"{condition:>8} pocket {cells[0]}")
        print(f"{'':>8} {str(bins[MATCHED]):>6} {cells[1]}  <- the verdict")

    print("\n--- chemistry's share of the conditioning benefit, by stratum ---")
    print("C2-100 dNLL over C1 dNLL: the element labels' part of what the ligand buys")
    for name, cut in (("contact", pocket), ("bin", everything)):
        for level, group in cut.groupby(name, observed=True):
            mean, lo, hi = frames.share(group, "C2-100")
            print(f"  {str(level):>12} {mean:7.1%} [{lo:6.1%},{hi:6.1%}] "
                  f"over {group.pdb.nunique()} complexes")

    print("\n--- distance cut, dNLL against C0 ---")
    failures = distance_profile(everything, STRATA_ORDER)
    print("\nGATE distance decay monotone:", "PASS" if not failures else f"FAIL {failures}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("summary", "strata"))
    p.add_argument("--results", default=str(root / "results.parquet"))
    p.add_argument("--contacts", default=str(root / "contacts.parquet"))
    p.add_argument("--cutoff", type=float, default=5.0)
    p.add_argument("--share_margin", type=float, default=0.10)
    args = p.parse_args()
    {"summary": summary, "strata": strata}[args.command](args)
