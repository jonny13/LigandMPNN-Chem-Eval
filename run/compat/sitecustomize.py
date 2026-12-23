"""Restore numpy aliases removed in 1.24, for the LigandMPNN subprocess only.

run.py imports sc_utils -> openfold -> openfold/np/residue_constants.py, which
still writes np.int. Only the G0 design path goes through run.py. Python loads
this automatically when run/compat is on the child's PYTHONPATH, which keeps
the vendored checkout untouched.
"""

import numpy

for name, builtin in (("int", int), ("float", float), ("bool", bool), ("object", object)):
    if not hasattr(numpy, name):
        setattr(numpy, name, builtin)
