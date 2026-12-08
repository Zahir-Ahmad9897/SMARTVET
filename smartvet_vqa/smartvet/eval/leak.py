"""Leakage tools for the evaluation paper (notebook 08). No deep-learning import.

- duplicate links by type: exact (same file bytes), near (pHash and dHash close), similar (rotation-aware embedding);
- duplicate groups (connected links), random and grouped folds, leak flags per image;
- planted copies of test images (controlled leak) and the job plan for the two-GPU queue.
"""
import hashlib, io
from itertools import combinations
import numpy as np
import pandas as pd
from PIL import Image

TYPES = ["exact", "near", "similar", "indirect"]          # strongest first; indirect = same group through a chain only
COPY_TYPES = ["exact", "flip", "rotate", "crop"]

def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def hash_pairs(paths, thr=6, workers=4):
    """Pairs (i, j, distance) with pHash AND dHash Hamming distance <= thr (same rule as data/dedup.py)."""
    from concurrent.futures import ThreadPoolExecutor
    from ..data.dedup import _hashes
    with ThreadPoolExecutor(workers) as ex: hs = list(ex.map(_hashes, list(paths)))
    bad = [h[0] is None for h in hs]
    assert not any(bad), f"{sum(bad)} unreadable images: remove them before hashing"
    ph = np.packbits(np.array([h[0] for h in hs], dtype=bool), axis=1)
    dh = np.packbits(np.array([h[1] for h in hs], dtype=bool), axis=1)
    pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    out = []
    for i in range(len(hs) - 1):
        dp = pop[np.bitwise_xor(ph[i + 1:], ph[i])].sum(1); dd = pop[np.bitwise_xor(dh[i + 1:], dh[i])].sum(1)
        for j in np.where((dp <= thr) & (dd <= thr))[0]: out.append((i, i + 1 + int(j), int(max(dp[j], dd[j]))))
    return out

def pair_table(md5, hpairs, spairs=None):
    """One row per linked pair (i < j) with its strongest type.
    md5: list of file hashes. hpairs: (i, j, distance) from hash_pairs. spairs: (i, j, sim) arrays from the embedding search."""
    d = {}
    if spairs is not None:
        for i, j, s in zip(*spairs): d[(int(min(i, j)), int(max(i, j)))] = ["similar", float(s), np.nan]
    for i, j, h in hpairs:
        e = d.setdefault((int(i), int(j)), ["near", np.nan, h]); e[0], e[2] = "near", h
    by = pd.Series(np.arange(len(md5))).groupby(np.asarray(md5)).apply(list)
    for idx in by[by.map(len) > 1]:
        for a, b in combinations(sorted(idx), 2):
            e = d.setdefault((a, b), ["exact", np.nan, 0]); e[0] = "exact"
    rows = [(i, j, t, s, h) for (i, j), (t, s, h) in sorted(d.items())]
    return pd.DataFrame(rows, columns=["i", "j", "type", "sim", "hash_dist"])

def groups_from_pairs(ids, i, j):
    """Connected components of the links. Group name = 'g:' + smallest id in the group (does not depend on row order)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(ids); i, j = np.asarray(i, int), np.asarray(j, int)
    lab = connected_components(coo_matrix((np.ones(len(i), bool), (i, j)), shape=(n, n)), directed=False)[1]
    first = pd.Series(np.asarray(ids, str)).groupby(lab).min()
    return ("g:" + first.loc[lab]).values

def group_stats(groups):
    s = pd.Series(groups).value_counts()
    return {"images": int(s.sum()), "groups": int(len(s)), "groups_with_copies": int((s > 1).sum()),
            "images_in_copy_groups": int(s[s > 1].sum()), "share_in_copy_groups": float(s[s > 1].sum() / s.sum()),
            "largest_group": int(s.max())}

def make_folds(y, groups, k=5, seed=42):
    """Returns (random fold, grouped fold) per image. Random = stratified, ignores copies. Grouped = a copy group stays in one fold."""
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    y = np.asarray(y); r = np.full(len(y), -1); g = np.full(len(y), -1)
    for f, (_, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(y, y)): r[te] = f
    for f, (_, te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(y, y, groups)): g[te] = f
    return r, g

def leak_types(part, pairs, groups):
    """part: partition id per image (fold number, or 0 = train and 1 = test); -1 = image not used.
    An image is leaked when a linked image sits in ANOTHER partition. Returns '' or the strongest link type."""
    part = np.asarray(part); n = len(part); rank = np.full(n, 9)
    if len(pairs):
        i, j = pairs.i.values, pairs.j.values; t = pairs.type.map({"exact": 0, "near": 1, "similar": 2}).values
        m = (part[i] >= 0) & (part[j] >= 0) & (part[i] != part[j])
        np.minimum.at(rank, i[m], t[m]); np.minimum.at(rank, j[m], t[m])
    used = part >= 0
    nun = pd.DataFrame({"g": np.asarray(groups)[used], "p": part[used]}).groupby("g").p.nunique()
    multi = used & pd.Series(np.asarray(groups)).isin(nun.index[nun > 1]).values
    rank[multi & (rank == 9)] = 3
    return np.array(TYPES + [""] * 6)[rank]

def make_copy(arr, kind, seed=0):
    """A planted copy of one cached image (uint8 HxWx3), same shape. Mimics the copy types found in public sets."""
    rng = np.random.default_rng(seed); im = Image.fromarray(arr); H, W = arr.shape[:2]
    if kind == "exact": return arr.copy()
    if kind == "flip": return np.asarray(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    if kind == "rotate":                                       # black corners, like the rotated copies in the data
        return np.asarray(im.rotate(float(rng.choice([-25, -15, 15, 25])), resample=Image.BILINEAR))
    if kind == "crop":                                         # 80% crop, resized back, saved again as JPEG
        s = int(0.8 * H); t, l = int(rng.integers(0, H - s + 1)), int(rng.integers(0, W - s + 1))
        b = io.BytesIO(); im.crop((l, t, l + s, t + s)).resize((W, H), Image.BILINEAR).save(b, "JPEG", quality=60)
        return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
    raise ValueError(kind)

def add_copies(T, base_idx):
    """Appends one row per (image in base_idx, copy type). Returns the longer table; new rows have kind='copy'."""
    T = T.copy(); T["kind"] = "real"; T["copy_of"] = -1; T["copy_type"] = ""
    rows = []
    for t in COPY_TYPES:
        c = T.iloc[np.asarray(base_idx)].copy()
        c["copy_of"] = np.asarray(base_idx); c["copy_type"] = t; c["kind"] = "copy"; c["id"] = c.id.astype(str) + "#" + t
        rows.append(c)
    return pd.concat([T] + rows, ignore_index=True)

def fill_copies(cache, T):
    """Writes the planted copies into the cache rows of the 'copy' entries of T."""
    for r in np.where(T.kind.values == "copy")[0]:
        src = int(T.copy_of.values[r])
        cache[r] = make_copy(np.asarray(cache[src]), T.copy_type.values[r], seed=src)

def build_plan(T, models, seeds, k=5, dose_rates=(0.1, 0.25, 0.5, 1.0), type_rate=0.5, controls=(), pub_min=300, seed=0):
    """Index sets and the ordered job list.

    T columns used: source, kind, copy_of, copy_type, y, random5, group5, split_leak, split_clean, ext_clean,
    pub_random5, pub_group5. Experiments:
      cv    internal random 5-fold vs grouped 5-fold; every model also predicts the external photos
      orig  the released split (leaky) vs the clean split
      dose  grouped fold 0 with planted copies of a share of its test photos in training (rate and copy type)
      pub   random vs grouped 5-fold inside each public set; the model also predicts all internal photos
    """
    real = (T.kind == "real").values; internal = real & (T.source == "internal").values
    S, J = {}, []
    def put(name, mask_or_idx):
        a = np.asarray(mask_or_idx); S[name] = np.sort(np.where(a)[0] if a.dtype == bool else a).astype(np.int32); return name
    put("ext", real & ~internal & T.ext_clean.values); put("int.all", internal)
    for p in ["random5", "group5"]:
        for f in range(k):
            put(f"int.{p}.f{f}.te", internal & (T[p].values == f)); put(f"int.{p}.f{f}.tr", internal & (T[p].values != f))
    for p, col in [("leak", "split_leak"), ("clean", "split_clean")]:
        if col in T:
            put(f"orig.{p}.tr", internal & T[col].isin(["train", "val"]).values); put(f"orig.{p}.te", internal & (T[col] == "test").values)
    te0 = S["int.group5.f0.te"]; perm = np.random.default_rng(seed).permutation(te0)
    pos = {int(v): q for q, v in enumerate(perm)}
    cp = np.where(T.kind.values == "copy")[0]; c_of, c_ty = T.copy_of.values[cp], T.copy_type.values[cp]
    c_pos = np.array([pos.get(int(v), 10 ** 9) for v in c_of])
    dose = []
    rates = sorted(set(list(dose_rates) + [type_rate]))
    for r in rates:
        m = int(round(r * len(perm))); put(f"dose.r{r}.leaked", perm[:m])
        want = [("mix", r)] if r in dose_rates else []
        if r == type_rate: want += [(t, r) for t in COPY_TYPES]
        for t, _ in want:
            if t == "mix": sel = (c_pos < m) & (c_ty == np.array(COPY_TYPES)[np.minimum(c_pos, 10 ** 8) % len(COPY_TYPES)])
            else: sel = (c_pos < m) & (c_ty == t)
            put(f"dose.{t}.r{r}.tr", np.r_[S["int.group5.f0.tr"], cp[sel]]); dose.append((t, r))
    pubs = []
    for s in sorted(set(T.source[real & ~internal])):
        m = real & (T.source == s).values & (T.pub_random5.values >= 0)
        if m.sum() >= pub_min and T.y[m].nunique() >= 2:
            pubs.append(s)
            for p in ["random5", "group5"]:
                for f in range(k):
                    put(f"pub.{s}.{p}.f{f}.te", m & (T[f"pub_{p}"].values == f)); put(f"pub.{s}.{p}.f{f}.tr", m & (T[f"pub_{p}"].values != f))
    def job(exp, data, proto, fold, model, sd, train, evals, ctrl=()):
        J.append({"id": f"{exp}.{data}.{proto}.f{fold}.{model}.s{sd}", "exp": exp, "data": data, "proto": proto, "fold": fold,
                  "model": model, "seed": int(sd), "train": train, "evals": evals, "controls": list(ctrl)})
    for sd in seeds:
        for f in range(k):
            for p in ["random5", "group5"]:
                for m_ in models:
                    job("cv", "internal", p, f, m_, sd, f"int.{p}.f{f}.tr", {"test": f"int.{p}.f{f}.te", "ext": "ext"}, controls)
        for p in ["leak", "clean"]:
            if f"orig.{p}.tr" in S:
                for m_ in models: job("orig", "internal", p, 0, m_, sd, f"orig.{p}.tr", {"test": f"orig.{p}.te"})
        for t, r in dose:
            for m_ in models: job("dose", "internal", f"{t}@{r}", 0, m_, sd, f"dose.{t}.r{r}.tr", {"test": "int.group5.f0.te"})
        if sd == seeds[0]:
            for s in pubs:
                for f in range(k):
                    for p in ["random5", "group5"]:
                        for m_ in models:
                            job("pub", s, p, f, m_, sd, f"pub.{s}.{p}.f{f}.tr", {"test": f"pub.{s}.{p}.f{f}.te", "int": "int.all"})
    return S, J

def control_bases(T, te0, tr0, seed=0):
    """Size control for the planted-copy test: as many TRAINING photos of each class as the test fold has.
    Copies of these photos make the training set bigger by the same amount, but none of them is a copy of a test photo."""
    rng = np.random.default_rng(seed + 1); y = np.asarray(T.y.values); te0, tr0 = np.asarray(te0), np.asarray(tr0); out = []
    for c in sorted(set(y[te0])):
        pool = tr0[y[tr0] == c]; out.append(rng.choice(pool, min(len(pool), int((y[te0] == c).sum())), replace=False))
    return np.sort(np.concatenate(out))

def extra_plan(T, S, models, seeds, k=5, dose_rates=(0.1, 0.25, 0.5, 1.0), ctrl_seeds=3, seed=0):
    """Three extra checks, added to the sets S (changed in place). Returns the extra jobs.
      cv2      a second fold assignment (columns random5_b, group5_b): does the gap depend on how the groups fell into folds?
      cvrule   grouped folds made with another copy rule (columns group5_s096, group5_s090, ...): does the gap depend on the rule?
      dosectl  planted copies of TRAINING photos, same number and copy types as the planted copies of test photos:
               separates "a copy of the test photo is in training" from "the training set is bigger"
    cv2 and cvrule use the first seed; dosectl uses the first `ctrl_seeds` seeds."""
    real = (T.kind == "real").values; internal = real & (T.source == "internal").values; J = []
    def put(name, mask_or_idx):
        a = np.asarray(mask_or_idx); S[name] = np.sort(np.where(a)[0] if a.dtype == bool else a).astype(np.int32); return name
    def job(exp, proto, fold, model, sd, train, test):
        J.append({"id": f"{exp}.internal.{proto}.f{fold}.{model}.s{sd}", "exp": exp, "data": "internal", "proto": proto, "fold": fold,
                  "model": model, "seed": int(sd), "train": train, "evals": {"test": test}, "controls": []})
    def folds(exp, tag, col, proto):
        if col not in T or not (T[col].values[internal] >= 0).all(): return
        for f in range(k):
            te = put(f"{tag}.f{f}.te", internal & (T[col].values == f)); tr = put(f"{tag}.f{f}.tr", internal & (T[col].values != f))
            for m_ in models: job(exp, proto, f, m_, seeds[0], tr, te)
    for p in ["random5", "group5"]: folds("cv2", f"int2.{p}", p + "_b", p)
    for col in sorted(c for c in T.columns if c.startswith("group5_s")): folds("cvrule", f"intr.{col}", col, col)
    te0 = S["int.group5.f0.te"]; perm = np.random.default_rng(seed).permutation(te0); y = T.y.values
    cp = np.where(T.kind.values == "copy")[0]; ctrl = cp[~np.isin(T.copy_of.values[cp], te0)]
    if len(ctrl):
        bases = np.unique(T.copy_of.values[ctrl]); slot = {}          # control photo -> place of a test photo of the same class
        for c in sorted(set(y[perm])):
            for q, b in zip([q for q, v in enumerate(perm) if y[v] == c], bases[y[bases] == c]): slot[int(b)] = q
        c_pos = np.array([slot.get(int(v), 10 ** 9) for v in T.copy_of.values[ctrl]]); c_ty = T.copy_type.values[ctrl]
        for r in dose_rates:
            m = int(round(r * len(perm))); sel = (c_pos < m) & (c_ty == np.array(COPY_TYPES)[np.minimum(c_pos, 10 ** 8) % len(COPY_TYPES)])
            tr = put(f"dosectl.mix.r{r}.tr", np.r_[S["int.group5.f0.tr"], ctrl[sel]])
            for sd in seeds[:ctrl_seeds]:
                for m_ in models: job("dosectl", f"mix@{r}", 0, m_, sd, tr, "int.group5.f0.te")
    return J
