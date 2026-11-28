"""SILVER sign labels from teacher text + region (0 absent, 1 present, 2 not assessable).

A sign is 'not assessable' when the photo region cannot show it (e.g. mouth erosions on a flank photo).
These labels are machine-derived and must be reported as silver; vet labels override them.
"""
import numpy as np
import pandas as pd

ABSENT, PRESENT, NA = 0, 1, 2

def _region_ok(region: str, allowed: list) -> bool:
    if not allowed: return True
    r = str(region).lower()
    return r in ("unknown", "nan", "") or any(a in r for a in allowed)

def silver_signs(df: pd.DataFrame, pack: dict) -> np.ndarray:
    names = list(pack["signs"])
    Y = np.zeros((len(df), len(names)), dtype=np.int64)
    for i, (txt, reg) in enumerate(zip(df.visible_findings.fillna(""), df.region.fillna("unknown"))):
        t = str(txt).lower()
        for j, n in enumerate(names):
            s = pack["signs"][n]
            if not _region_ok(reg, s["regions"]): Y[i, j] = NA
            elif any(k in t for k in s["keywords"]): Y[i, j] = PRESENT
            elif not t.strip(): Y[i, j] = NA      # no text (external) -> unknown
    return Y

def sign_names(pack: dict) -> list: return list(pack["signs"])
