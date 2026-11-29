"""Near-duplicate detection with perceptual hashes (fixes leakage across splits).

Two images are linked when pHash AND dHash Hamming distances are both <= threshold.
Connected components become 'groups'; a group never crosses a split.
"""
import numpy as np
import pandas as pd
from PIL import Image

def _hashes(path):
    """Returns (phash, dhash) bits or (None, None) if the file cannot be decoded."""
    import imagehash
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        return None, None
    return imagehash.phash(im).hash.flatten(), imagehash.dhash(im).hash.flatten()

class _UF:
    def __init__(self, n): self.p = list(range(n))
    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def union(self, a, b): self.p[self.find(a)] = self.find(b)

def find_groups(df: pd.DataFrame, thr: int = 6, path_col: str = "path") -> pd.DataFrame:
    from tqdm.auto import tqdm
    hs = [_hashes(p) for p in tqdm(df[path_col], desc="hashing images")]
    bad = [h[0] is None for h in hs]
    if any(bad):
        print(f"[dedup] dropped {sum(bad)} unreadable images")
        df = df[[not b for b in bad]].reset_index(drop=True); hs = [h for h, b in zip(hs, bad) if not b]
    ph, dh = zip(*hs)
    ph = np.packbits(np.array(ph, dtype=bool), axis=1)
    dh = np.packbits(np.array(dh, dtype=bool), axis=1)
    pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    n = len(df); uf = _UF(n); pairs = []
    for i in tqdm(range(n - 1), desc="comparing images", mininterval=2):
        dp = pop[np.bitwise_xor(ph[i + 1:], ph[i])].sum(1)
        dd = pop[np.bitwise_xor(dh[i + 1:], dh[i])].sum(1)
        for j in np.where((dp <= thr) & (dd <= thr))[0]:
            uf.union(i, i + 1 + j); pairs.append((i, i + 1 + j, int(dp[j]), int(dd[j])))
    out = df.copy()
    # group name = smallest image id in the group, so names do not depend on row order (reproducible splits)
    roots = [uf.find(i) for i in range(n)]
    keys = df["id"].astype(str).tolist() if "id" in df else [str(i) for i in range(n)]
    first = {}
    for r, k in zip(roots, keys): first[r] = min(first.get(r, k), k)
    out["dup_group"] = ["g:" + first[r] for r in roots]
    out.attrs["pairs"] = pairs
    return out

def leak_report(df: pd.DataFrame, split_col: str) -> pd.DataFrame:
    """Groups that appear in more than one split, and groups with conflicting labels."""
    g = df.groupby("dup_group").agg(n=("id", "size"), splits=(split_col, lambda s: ",".join(sorted(set(s)))),
                                    labels=("disease", lambda s: ",".join(sorted(set(s)))))
    g = g[g.n > 1]
    g["cross_split"] = g.splits.str.contains(",")
    g["label_conflict"] = g.labels.str.contains(",")
    return g.sort_values("n", ascending=False)
