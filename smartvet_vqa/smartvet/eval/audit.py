"""Tables of the evaluation paper (notebook 08), built from the saved job results. numpy / pandas / scikit-learn only.

Every table works on a partly finished run: it uses the jobs whose <id>.npz exists.
Internal accuracy = all photos pooled over the 5 folds (each photo is tested once per protocol, model and seed).
"""
import json, os, warnings
import numpy as np, pandas as pd
from .metrics import full_metrics, paired_boot_diff, confusion
from .stats import mcnemar_exact, holm, macro_f1
from .leak import TYPES, group_stats

KEY = ["acc", "balanced_acc", "macro_f1", "macro_f1_present", "mcc", "kappa", "auroc_macro", "auroc_sick", "sick_recall",
       "miss_rate", "healthy_cleared", "sick_right_disease", "ece", "brier", "nll"]
NAN = float("nan")

def read_runs(run_dir, jobs):
    out = []
    for j in jobs:
        p = os.path.join(run_dir, j["id"] + ".npz")
        if not os.path.exists(p): continue
        z = np.load(p); meta = json.load(open(p[:-4] + ".json")) if os.path.exists(p[:-4] + ".json") else {}
        out.append({**j, "z": {k: z[k] for k in z.files}, "meta": meta})
    return out

def frame(runs, T, exp, name="test"):
    """One row per (job, image): prediction and probabilities for the eval set `name` of the jobs of experiment `exp`."""
    parts = []
    for r in runs:
        if r["exp"] != exp or name + "_idx" not in r["z"]: continue
        idx = r["z"][name + "_idx"].astype(int); pr = r["z"][name + "_prob"].astype(np.float32)
        d = pd.DataFrame({"idx": idx, "pred": pr.argmax(1) if len(idx) else np.zeros(0, int)})
        for c in range(pr.shape[1]): d[f"p{c}"] = pr[:, c]
        for k in ["data", "proto", "fold", "model", "seed"]: d[k] = r[k]
        parts.append(d)
    if not parts: return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["y"] = T.y.values[df.idx.values]; df["correct"] = (df.pred.values == df.y.values).astype(float)
    df["source"] = T.source.values[df.idx.values]; df["group"] = T.dup_group.values[df.idx.values]
    return df

def _pcols(df): return [c for c in df.columns if c[0] == "p" and c[1:].isdigit()]

def metric_table(df, classes, by):
    if not len(df): return pd.DataFrame()
    P, rows = _pcols(df), []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **full_metrics(g.y.values, g[P].values, classes)})
    return pd.DataFrame(rows)

def over_seeds(mt, by):
    """Mean over seeds, SD over seeds for the main metrics (nan with one seed), and the number of seeds."""
    if not len(mt): return mt
    num = [c for c in mt.columns if c not in by + ["seed", "fold"] and pd.api.types.is_numeric_dtype(mt[c])]
    g = mt.groupby(by, sort=False)
    out = g[num].mean().join(g[[c for c in KEY if c in num]].std(ddof=1).add_suffix("_sd"))
    out["seeds"] = g.size()
    return out.reset_index()

def _fold_mean(mt, by):
    num = [c for c in mt.columns if c not in by + ["fold"] and pd.api.types.is_numeric_dtype(mt[c])]
    return mt.groupby(by, sort=False)[num].mean().reset_index()

def ladder(cv, ext, classes):
    """Main table: the same models on (1) random folds, (2) grouped folds, (3) photos from other sources."""
    rows = []
    if len(cv):
        m = metric_table(cv, classes, ["proto", "model", "seed"])
        m["test"] = "internal, " + m.proto.map({"random5": "random 5-fold (copies cross folds)", "group5": "grouped 5-fold (no copies)"})
        rows.append(m)
    if len(ext):
        e = ext[ext.proto == "group5"]
        for name, d in [("external, all sources", e)] + [(f"external, {s}", e[e.source == s]) for s in sorted(e.source.unique())]:
            m = _fold_mean(metric_table(d, classes, ["model", "seed", "fold"]), ["model", "seed"]); m["test"] = name; rows.append(m)
    return over_seeds(pd.concat(rows, ignore_index=True), ["test", "model"]) if rows else pd.DataFrame()

def _paired(d, T, a="random5", b="group5"):
    """Per photo: share of seeds that were correct under protocol a and b (photos that have both)."""
    w = d.pivot_table(index="idx", columns="proto", values="correct", aggfunc="mean")
    if a not in w or b not in w: return None
    return w[[a, b]].dropna()

def inflation(cv, T, by="model"):
    """Accuracy with copies across folds minus accuracy without, on the same photos. CI: bootstrap over copy groups."""
    rows, pv = [], {}
    for key, d in cv.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,); name = "|".join(map(str, key))
        w = _paired(d, T)
        if w is None or not len(w): continue
        g = T.dup_group.values[w.index.values]
        diff, lo, hi = paired_boot_diff(w.random5.values, w.group5.values, g)
        ar, ag = paired_boot_diff(w.random5.values, None, g), paired_boot_diff(w.group5.values, None, g)
        rows.append({**dict(zip([by] if isinstance(by, str) else by, key)), "n": len(w), "acc_random5": ar[0], "acc_random5_lo": ar[1],
                     "acc_random5_hi": ar[2], "acc_group5": ag[0], "acc_group5_lo": ag[1], "acc_group5_hi": ag[2],
                     "inflation": diff, "inflation_lo": lo, "inflation_hi": hi, "_k": name})
        for sd, ds in d.groupby("seed"):
            pa, pb = ds[ds.proto == "random5"].set_index("idx").pred, ds[ds.proto == "group5"].set_index("idx").pred
            ix = pa.index.intersection(pb.index)
            if len(ix): pv[f"{name}#{sd}"] = mcnemar_exact(T.y.values[ix.values], pa.loc[ix].values, pb.loc[ix].values)["p"]
    hp = holm(pv) if pv else {}
    for r in rows:
        name = r.pop("_k"); ps = [v for k, v in hp.items() if k.rsplit("#", 1)[0] == name]; raw = [v for k, v in pv.items() if k.rsplit("#", 1)[0] == name]
        r.update({"mcnemar_p_min": min(raw) if raw else NAN, "mcnemar_p_max": max(raw) if raw else NAN,
                  "mcnemar_p_holm_max": max(ps) if ps else NAN, "seeds_significant_holm_0.05": int(sum(p < 0.05 for p in ps)), "seeds": len(ps)})
    return pd.DataFrame(rows)

def leaked_subsets(cv, T, col="leak_random5"):
    """The gain split by photo: photos with a copy in another fold (by link type) against photos with none."""
    rows, lt = [], T[col].values
    for model, d in cv.groupby("model", sort=False):
        w = _paired(d, T)
        if w is None: continue
        t, g = lt[w.index.values], T.dup_group.values[w.index.values]
        for name, m in [("not leaked", t == ""), ("leaked, any type", t != "")] + [(f"leaked, {k}", t == k) for k in TYPES]:
            if not m.any(): continue
            diff, lo, hi = paired_boot_diff(w.random5.values[m], w.group5.values[m], g[m])
            rows.append({"model": model, "subset": name, "n": int(m.sum()), "acc_random5": float(w.random5.values[m].mean()),
                         "acc_group5": float(w.group5.values[m].mean()), "gain": diff, "gain_lo": lo, "gain_hi": hi})
    return pd.DataFrame(rows)

def orig_table(og, T, classes):
    """The released split (copies between train and test) against the clean split, all models."""
    if not len(og): return pd.DataFrame()
    out = over_seeds(metric_table(og, classes, ["proto", "model", "seed"]), ["proto", "model"])
    lk = og[og.proto == "leak"].assign(leaked=lambda d: T.leak_orig.values[d.idx.values] != "")
    if len(lk):
        s = lk.groupby(["model", "seed", "leaked"]).correct.mean().unstack("leaked").groupby("model").mean()
        s = s.rename(columns={True: "acc_leaked_photos", False: "acc_not_leaked_photos"}); s["share_leaked"] = lk.groupby("model").leaked.mean()
        s["proto"] = "leak"; out = out.merge(s.reset_index(), on=["proto", "model"], how="left")
    return out

def dose_table(ds, cv, sets):
    """Planted copies: accuracy on the SAME test photos as more of them get a copy in training (and by copy type)."""
    if not len(ds): return pd.DataFrame(), pd.DataFrame()
    base, rows = cv[(cv.proto == "group5") & (cv.fold == 0)] if len(cv) else cv, []
    for (proto, model, seed), d in ds.groupby(["proto", "model", "seed"], sort=False):
        t, r = proto.split("@"); d = d.set_index("idx"); L = d.index.isin(sets[f"dose.r{r}.leaked"])
        row = {"copy_type": t, "rate": float(r), "model": model, "seed": seed, "n": len(d), "n_with_copy": int(L.sum()),
               "acc": d.correct.mean(), "acc_with_copy": d.correct[L].mean() if L.any() else NAN,
               "acc_without_copy": d.correct[~L].mean() if (~L).any() else NAN}
        b = base[(base.model == model) & (base.seed == seed)].set_index("idx").correct.reindex(d.index) if len(base) else pd.Series(dtype=float)
        if len(b) and b.notna().all():
            row.update({"clean_acc": b.mean(), "clean_acc_same_photos": b[L].mean() if L.any() else NAN,
                        "inflation": d.correct.mean() - b.mean(), "gain_on_photos_with_copy": (d.correct[L].mean() - b[L].mean()) if L.any() else NAN})
        rows.append(row)
    D = pd.DataFrame(rows); num = [c for c in D.columns if c not in ["copy_type", "rate", "model", "seed"]]
    g = D.groupby(["copy_type", "rate", "model"], sort=False)
    S = g[num].mean().join(g[[c for c in ["acc", "inflation"] if c in D]].std(ddof=1).add_suffix("_sd")); S["seeds"] = g.size()
    return D, S.reset_index()

def shortcut_features(cache, n):
    """4x4 and 8x8 thumbnails (block means) and an 8x8x8 colour histogram for the first n cached images."""
    X = {"thumb4": [], "thumb8": [], "colour_hist": []}
    for s in range(0, n, 256):
        u = np.asarray(cache[s:min(n, s + 256)]); a = u.astype(np.float32) / 255; B, H = a.shape[:2]
        for g in (4, 8):
            c = H // g; X[f"thumb{g}"].append(a[:, :g * c, :g * c].reshape(B, g, c, g, c, 3).mean((2, 4)).reshape(B, -1))
        q = (u[:, ::2, ::2] // 32).astype(np.int32); code = (q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]).reshape(B, -1)
        h = np.stack([np.bincount(c_, minlength=512) for c_ in code]).astype(np.float32); X["colour_hist"].append(h / h.sum(1, keepdims=True))
    return {k: np.concatenate(v) for k, v in X.items()}

def shortcut_table(F, T, sets, classes, seed=42):
    """Logistic regression on inputs that cannot show a lesion (body part shown, tiny thumbnail, colours), same folds as the models."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.pipeline import make_pipeline
    y, rows, feats = T.y.values, [], dict(F)
    k = sum(1 for n in sets if n.startswith("int.group5.f") and n.endswith(".te"))
    if "view" in T: feats["body_part_shown"] = T["view"].fillna("").replace("", "unknown").astype(str).values[:, None]
    ext = sets.get("ext", np.zeros(0, int))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for proto in ["random5", "group5"]:
            for name in list(feats) + ["permuted_labels_thumb8"]:
                base = name.replace("permuted_labels_", ""); X = feats[base]; pin, pex = [], []
                for f in range(k):
                    tr, te = sets[f"int.{proto}.f{f}.tr"], sets[f"int.{proto}.f{f}.te"]
                    ytr = np.random.default_rng(seed + f).permutation(y[tr]) if name.startswith("permuted") else y[tr]
                    enc = OneHotEncoder(handle_unknown="ignore") if base == "body_part_shown" else StandardScaler()
                    clf = make_pipeline(enc, LogisticRegression(max_iter=2000, C=1.0)).fit(X[tr], ytr)
                    pin.append(pd.DataFrame({"idx": te, "pred": clf.predict(X[te])}))
                    if base != "body_part_shown" and len(ext): pex.append(float((clf.predict(X[ext]) == y[ext]).mean()))
                d = pd.concat(pin); c = (d.pred.values == y[d.idx.values]).astype(float)
                a, lo, hi = paired_boot_diff(c, None, T.dup_group.values[d.idx.values])
                rows.append({"baseline": name, "proto": proto, "n": len(d), "acc_internal": a, "acc_lo": lo, "acc_hi": hi,
                             "macro_f1_internal": macro_f1(y[d.idx.values], d.pred.values, len(classes)),
                             "acc_external": float(np.mean(pex)) if pex else NAN})
    return pd.DataFrame(rows)

def view_tables(cv, T):
    """Class by body part shown, accuracy per body part, and accuracy on photos whose class is NOT the usual class of their body part."""
    I = T[(T.kind == "real") & (T.source == "internal")]
    view = T["view"].fillna("").replace("", "unknown").values
    ct = pd.crosstab(pd.Series(view[I.index.values], name="body_part_shown"), I.disease.values, colnames=["disease"])
    usual = ct.idxmax(1)
    typical = pd.Series(view).map(usual).values == T.disease.values
    if not len(cv): return ct, pd.DataFrame(), pd.DataFrame()
    df = cv.assign(view=view[cv.idx.values], usual_class_for_view=typical[cv.idx.values])
    va = df.groupby(["proto", "model", "seed", "view"]).correct.mean().groupby(["proto", "model", "view"]).mean().unstack("view").rename_axis(columns=None).reset_index()
    ta = df.groupby(["proto", "model", "seed", "usual_class_for_view"]).correct.mean().groupby(["proto", "model", "usual_class_for_view"]).mean().unstack()
    ta = ta.rename(columns={True: "acc_usual_class", False: "acc_unusual_class"}).rename_axis(columns=None).reset_index()
    ta["n_unusual"] = int((~typical[I.index.values]).sum()); ta["n_usual"] = int(typical[I.index.values].sum())
    return ct, va, ta

def controls_table(runs, T):
    """Accuracy of the trained models when the test photo is changed (no colour, 8x8 pixels, shuffled blocks, centre or border hidden)."""
    rows = []
    for r in runs:
        if r["exp"] != "cv": continue
        idx = r["z"]["test_idx"].astype(int); y = T.y.values[idx]
        b = {"proto": r["proto"], "model": r["model"], "seed": r["seed"], "n": len(idx)}
        rows.append({**b, "control": "none", "ok": int((r["z"]["test_prob"].argmax(1) == y).sum())})
        rows += [{**b, "control": k[5:], "ok": int((r["z"][k].argmax(1) == y).sum())} for k in r["z"] if k.startswith("ctrl_")]
    if not rows: return pd.DataFrame()
    D = pd.DataFrame(rows).groupby(["proto", "model", "seed", "control"], sort=False)[["ok", "n"]].sum()
    D["acc"] = D.ok / D.n
    return D.acc.groupby(["proto", "model", "control"], sort=False).mean().unstack("control").rename_axis(columns=None).reset_index()

def efficiency_table(eff_rows, runs):
    E = pd.DataFrame(eff_rows or [])
    M = pd.DataFrame([{"model": r["model"], **{k: r["meta"].get(k) for k in ["train_n", "train_s", "total_s", "train_img_per_s", "peak_mem_mb"]}}
                      for r in runs if r["exp"] == "cv" and r["meta"]])
    if not len(M): return E
    A = M.groupby("model").agg(train_s_per_run=("train_s", "mean"), total_s_per_run=("total_s", "mean"), train_img_per_s=("train_img_per_s", "mean"),
                               peak_train_mem_mb=("peak_mem_mb", "max"), cv_runs=("train_s", "size")).reset_index()
    return E.merge(A, on="model", how="outer") if len(E) else A

def public_tables(pb, pint, T, classes):
    """Random against grouped folds INSIDE each public set, and how those models do on the internal photos."""
    if not len(pb): return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    m = over_seeds(metric_table(pb, classes, ["data", "proto", "model", "seed"]), ["data", "proto", "model"])
    inf = inflation(pb, T, by=["data", "model"])
    cross = pd.DataFrame()
    if len(pint):
        cross = over_seeds(_fold_mean(metric_table(pint, classes, ["data", "proto", "model", "seed", "fold"]), ["data", "proto", "model", "seed"]),
                           ["data", "proto", "model"])
    return m, inf, cross

def vet_table(cv, T):
    """Accuracy against the veterinarian's diagnosis on the photos the vet confirmed (the vet saw the AI answer: AI-assisted labels)."""
    if not len(cv) or "vet_y" not in T: return pd.DataFrame()
    d = cv[(T.vet_y.values >= 0)[cv.idx.values]]
    if not len(d): return pd.DataFrame()
    yv = T.vet_y.values[d.idx.values]
    d = d.assign(vs_vet=(d.pred.values == yv).astype(float), vs_dataset=d.correct.values, label_changed=(yv != d.y.values).astype(float))
    s = d.groupby(["proto", "model", "seed"]).agg(n=("idx", "size"), acc_vs_vet_diagnosis=("vs_vet", "mean"),
                                                  acc_vs_dataset_label=("vs_dataset", "mean"), labels_changed_by_vet=("label_changed", "mean"))
    return s.groupby(["proto", "model"]).mean().reset_index()

def confusions(cv, ext, classes):
    out = {}
    for name, d in [("internal", cv), ("external", ext)]:
        if not len(d): continue
        for (proto, model), g in d.groupby(["proto", "model"], sort=False):
            out[f"{name}|{proto}|{model}"] = confusion(g.y.values, g.pred.values, len(classes)).tolist()
    return out

def audit_sources(T, pairs, classes):
    """Copies inside each source and between sources."""
    R = T[T.kind == "real"]; src = T.source.values; rows = []
    gs = R.groupby("dup_group").source.nunique(); multi_src = set(gs.index[gs > 1])
    pi, pj = (src[pairs.i.values], src[pairs.j.values]) if len(pairs) else (np.array([]), np.array([]))
    for s, d in R.groupby("source", sort=False):
        st = group_stats(d.dup_group.values); inside = pairs[(pi == s) & (pj == s)] if len(pairs) else pairs
        rows.append({"source": s, "images": len(d), **{f"n_{c}": int((d.disease == c).sum()) for c in classes},
                     "copy_groups": st["groups_with_copies"], "images_in_copy_groups": st["images_in_copy_groups"],
                     "share_in_copy_groups": st["share_in_copy_groups"], "largest_group": st["largest_group"],
                     **{f"pairs_{t}": int((inside.type == t).sum()) if len(inside) else 0 for t in TYPES[:3]},
                     "groups_with_two_labels": int((d.groupby("dup_group").disease.nunique() > 1).sum()),
                     "images_linked_to_another_source": int(d.dup_group.isin(multi_src).sum())})
    cross = pd.DataFrame()
    if len(pairs) and (pi != pj).any():
        x, z = pi[pi != pj].astype(str), pj[pi != pj].astype(str)
        c = pairs[pi != pj].assign(a=np.where(x <= z, x, z), b=np.where(x <= z, z, x))
        cross = c.groupby(["a", "b", "type"]).size().unstack("type", fill_value=0).reset_index().rename(columns={"a": "source_a", "b": "source_b"})
    return pd.DataFrame(rows), cross

def leak_rates(named):
    """named: {split name: leak type ('' = none) of each TEST photo}. Share of test photos with a copy in training."""
    rows = []
    for name, t in named.items():
        t = np.asarray(t)
        if len(t): rows.append({"split": name, "test_photos": len(t), "leaked": int((t != "").sum()), "share_leaked": float((t != "").mean()),
                                **{f"share_{k}": float((t == k).mean()) for k in TYPES}})
    return pd.DataFrame(rows)

def build_tables(T, pairs, sets, jobs, run_dir, out_dir, classes, eff_rows=None, F=None, log=print):
    """Runs every table, saves each as CSV in out_dir, returns {name: DataFrame}. A table that fails is reported and skipped."""
    os.makedirs(out_dir, exist_ok=True); runs = read_runs(run_dir, jobs); R = {}
    log(f"jobs done: {len(runs)} of {len(jobs)} | by experiment: {pd.Series([r['exp'] for r in runs]).value_counts().to_dict()}")
    cv, ext, og, ds = frame(runs, T, "cv"), frame(runs, T, "cv", "ext"), frame(runs, T, "orig"), frame(runs, T, "dose")
    pb, pint = frame(runs, T, "pub"), frame(runs, T, "pub", "int")
    def do(name, fn):
        try:
            r = fn()
            for n_, d in (r.items() if isinstance(r, dict) else [(name, r)]):
                if isinstance(d, pd.DataFrame) and len(d): R[n_] = d; d.to_csv(os.path.join(out_dir, n_ + ".csv"), index=not isinstance(d.index, pd.RangeIndex))
        except Exception as e:
            log(f"[table {name}] skipped: {type(e).__name__}: {e}")
    do("main_ladder", lambda: ladder(cv, ext, classes))
    do("inflation", lambda: inflation(cv, T))
    do("leaked_subsets", lambda: leaked_subsets(cv, T))
    do("released_vs_clean_split", lambda: orig_table(og, T, classes))
    do("dose", lambda: dict(zip(["dose_per_seed", "dose_response"], dose_table(ds, cv, sets))))
    do("view", lambda: dict(zip(["class_by_body_part", "accuracy_by_body_part", "accuracy_usual_vs_unusual_class"], view_tables(cv, T))))
    do("image_controls", lambda: controls_table(runs, T))
    do("efficiency", lambda: efficiency_table(eff_rows, runs))
    do("public", lambda: dict(zip(["public_sets_cv", "public_sets_inflation", "public_to_internal"], public_tables(pb, pint, T, classes))))
    do("vet_confirmed_subset", lambda: vet_table(cv, T))
    do("audit", lambda: dict(zip(["audit_sources", "audit_cross_source_pairs"], audit_sources(T, pairs, classes))))
    if F is not None: do("shortcut_baselines", lambda: shortcut_table(F, T, sets, classes))
    try:
        json.dump(confusions(cv, ext, classes), open(os.path.join(out_dir, "confusion_matrices.json"), "w"))
        if len(cv):
            cv.assign(id=T.id.values[cv.idx.values]).drop(columns=["group"]).to_csv(os.path.join(out_dir, "per_image_cv.csv.gz"), index=False, float_format="%.4f")
    except Exception as e:
        log(f"[per-image files] skipped: {type(e).__name__}: {e}")
    R["_frames"] = {"cv": cv, "ext": ext, "orig": og, "dose": ds, "pub": pb}
    return R
