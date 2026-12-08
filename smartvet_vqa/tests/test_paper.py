"""Tests for the evaluation-paper code (notebook 08): metrics, leak tools, job plan, tables, and one tiny training job."""
import json, os
import numpy as np, pandas as pd, pytest
from PIL import Image
from smartvet.config import CLASSES
from smartvet.eval.metrics import full_metrics, paired_boot_diff, ece
from smartvet.eval import leak, audit

def test_full_metrics_perfect_and_sick_only():
    y = np.array([0, 1, 2] * 10); m = full_metrics(y, np.eye(3)[y], CLASSES)
    assert m["acc"] == 1 and m["mcc"] == pytest.approx(1) and m["miss_rate"] == 0 and m["healthy_cleared"] == 1 and m["auroc_macro"] == 1
    ys = np.array([0, 2, 0, 2]); ms = full_metrics(ys, np.eye(3)[ys], CLASSES)          # no Healthy photo, like Zenodo
    assert ms["macro_f1_present"] == 1 and ms["macro_f1"] == pytest.approx(2 / 3) and np.isnan(ms["auroc_sick"]) and np.isnan(ms["healthy_cleared"])

def test_miss_rate_and_ece():
    y = np.array([0, 0, 2, 2, 1]); p = np.eye(3)[[1, 0, 2, 1, 1]]                        # 2 of 4 sick called Healthy
    m = full_metrics(y, p, CLASSES); assert m["miss_rate"] == 0.5 and m["sick_recall"] == 0.5
    assert ece(np.array([[0.5, 0.5, 0.0]] * 4), np.array([0, 0, 1, 1])) == pytest.approx(0.0)

def test_paired_boot_diff():
    a = np.r_[np.ones(50), np.zeros(50)]; d, lo, hi = paired_boot_diff(a, a, n=200); assert d == lo == hi == 0
    d, lo, hi = paired_boot_diff(np.ones(100), a, groups=np.arange(100) // 2, n=200); assert d == 0.5 and lo < 0.5 < hi

def test_hash_pairs_and_groups(tmp_path):
    rng = np.random.default_rng(0); a = (rng.random((64, 64, 3)) * 255).astype("uint8"); b = (rng.random((64, 64, 3)) * 255).astype("uint8")
    for n, arr in [("a", a), ("b", a), ("c", b), ("d", a)]: Image.fromarray(arr).save(tmp_path / f"{n}.png")
    paths = [str(tmp_path / f"{n}.png") for n in "abcd"]
    hp = leak.hash_pairs(paths); P = leak.pair_table([leak.md5_file(p) for p in paths], hp)
    assert set(zip(P.i, P.j)) == {(0, 1), (0, 3), (1, 3)} and (P.type == "exact").all()
    g = leak.groups_from_pairs(list("abcd"), P.i, P.j); assert g[0] == g[1] == g[3] == "g:a" and g[2] == "g:c"

def test_folds_and_leak_types():
    y = np.array([0, 1, 2] * 40); groups = np.array([f"g{i // 2}" for i in range(120)])   # pairs (0,1), (2,3), ...
    y[1::2] = y[0::2]
    r, g = leak.make_folds(y, groups, 5, 0)
    assert pd.DataFrame({"g": groups, "f": g}).groupby("g").f.nunique().max() == 1
    P = pd.DataFrame({"i": np.arange(0, 120, 2), "j": np.arange(1, 120, 2), "type": "near"})
    assert (leak.leak_types(g, P, groups) == "").all()
    lt = leak.leak_types(r, P, groups); cross = r[0::2] != r[1::2]
    assert cross.any() and (lt[0::2][cross] == "near").all() and (lt[0::2][~cross] == "").all()
    part = np.full(120, -1); part[0], part[1] = 0, 1                                      # train / test with one copy pair
    assert list(leak.leak_types(part, P, groups)[:3]) == ["near", "near", ""]

def test_make_copy_shapes():
    a = (np.random.default_rng(0).random((32, 32, 3)) * 255).astype("uint8")
    for t in leak.COPY_TYPES:
        c = leak.make_copy(a, t, 1); assert c.shape == a.shape and c.dtype == np.uint8
    assert (leak.make_copy(a, "exact") == a).all() and (leak.make_copy(a, "flip") == a[:, ::-1]).all()

def _toy(n_int=300, n_pub=120, seed=0):
    """Internal photos with copy pairs + one public set; returns table (with planted-copy rows), pairs, sets, jobs."""
    rng = np.random.default_rng(seed); n = n_int + n_pub
    y = rng.integers(0, 3, n); y[n_int:] = rng.choice([0, 2], n_pub)
    T = pd.DataFrame({"id": [f"img{i:04d}" for i in range(n)], "source": ["internal"] * n_int + ["pubA"] * n_pub, "y": y})
    T["disease"] = np.array(CLASSES)[y]; T["view"] = np.where(T.source == "internal", np.array(["mouth/head", "body/skin", "foot/leg"])[(y + (rng.random(n) < 0.15)) % 3], None)
    a = rng.choice(n_int, 120, replace=False); i, j = np.minimum(a[:60], a[60:]), np.maximum(a[:60], a[60:])
    T.loc[j, "y"] = T.y.values[i]; T["disease"] = np.array(CLASSES)[T.y.values]
    pa = rng.choice(np.arange(n_int, n), 40, replace=False)
    P = pd.DataFrame({"i": np.r_[i, np.minimum(pa[:20], pa[20:])], "j": np.r_[j, np.maximum(pa[:20], pa[20:])],
                      "type": rng.choice(["exact", "near", "similar"], 80), "sim": np.nan, "hash_dist": np.nan})
    T.loc[P.j.values[60:], "y"] = T.y.values[P.i.values[60:]]; T["disease"] = np.array(CLASSES)[T.y.values]
    T["dup_group"] = leak.groups_from_pairs(T.id.values, P.i, P.j)
    it = (T.source == "internal").values
    for c in ["random5", "group5", "pub_random5", "pub_group5"]: T[c] = -1
    T.loc[it, "random5"], T.loc[it, "group5"] = leak.make_folds(T.y.values[it], T.dup_group.values[it], 5, 42)
    T.loc[~it, "pub_random5"], T.loc[~it, "pub_group5"] = leak.make_folds(T.y.values[~it], T.dup_group.values[~it], 5, 42)
    T["split_leak"] = np.where(it, np.where(T.random5 == 0, "test", np.where(T.random5 == 1, "val", "train")), "")
    T["split_clean"] = np.where(it, np.where(T.group5 == 0, "test", np.where(T.group5 == 1, "val", "train")), "")
    T["ext_clean"] = ~it; T["leak_random5"] = leak.leak_types(T.random5.values, P, T.dup_group.values)
    T["leak_orig"] = leak.leak_types(np.where(T.split_leak == "test", 1, np.where(T.split_leak == "", -1, 0)), P, T.dup_group.values)
    T["vet_y"] = np.where((T.split_clean == "test") & (rng.random(n) < 0.8), T.y, -1)
    T = leak.add_copies(T, np.where(it & (T.group5 == 0).values)[0])
    S, J = leak.build_plan(T, ["m1", "m2"], [42, 43], controls=["no_colour"], pub_min=50)
    return T, P, S, J

def test_plan_sets():
    T, P, S, J = _toy()
    assert len({j["id"] for j in J}) == len(J)
    for f in range(5):
        assert not set(S[f"int.group5.f{f}.tr"]) & set(S[f"int.group5.f{f}.te"])
        assert not set(T.dup_group.values[S[f"int.group5.f{f}.tr"]]) & set(T.dup_group.values[S[f"int.group5.f{f}.te"]])
    te = S["int.group5.f0.te"]; real = (T.kind == "real").values
    for t in ["mix"] + leak.COPY_TYPES:
        tr = S[f"dose.{t}.r0.5.tr"]; cp = tr[~real[tr]]
        assert set(T.copy_of.values[cp]) == set(S["dose.r0.5.leaked"]) and len(cp) == len(S["dose.r0.5.leaked"]) == round(0.5 * len(te))
        assert (T.copy_type.values[cp] == t).all() if t != "mix" else len(set(T.copy_type.values[cp])) == 4
    assert set(S["dose.r0.1.leaked"]) < set(S["dose.r0.5.leaked"]) < set(S["dose.r1.0.leaked"]) == set(te)
    assert {j["exp"] for j in J} == {"cv", "orig", "dose", "pub"} and all(j["seed"] == 42 for j in J if j["exp"] == "pub")
    assert [j["seed"] for j in J] == sorted(j["seed"] for j in J)                         # the first seed is complete before the next starts

def test_tables_from_fake_runs(tmp_path):
    T, P, S, J = _toy(); rng = np.random.default_rng(1); y = T.y.values; runs = tmp_path / "runs"; runs.mkdir()
    def fake(idx, sure):
        p = np.where(rng.random(len(idx)) < 0.7, y[idx], (y[idx] + 1) % 3); p = np.where(sure, y[idx], p)
        return (np.eye(3)[p] * 0.8 + 0.1).astype(np.float16)
    for j in J:
        res = {}; tr = set(T.dup_group.values[S[j["train"]]])
        for name, key in j["evals"].items():
            idx = S[key]; sure = np.isin(T.dup_group.values[idx], list(tr)) & (T.dup_group.map(T.dup_group.value_counts()).values[idx] > 1) if name == "test" else np.zeros(len(idx), bool)
            if j["exp"] == "dose": sure = np.isin(idx, S[f"dose.r{j['proto'].split('@')[1]}.leaked"])
            res[name + "_idx"], res[name + "_prob"] = idx, fake(idx, sure)
        for c in j["controls"]: res["ctrl_" + c] = fake(S[j["evals"]["test"]], False)
        np.savez_compressed(runs / (j["id"] + ".npz"), **res)
        json.dump({"train_n": len(S[j["train"]]), "train_s": 1.0, "total_s": 2.0, "train_img_per_s": 9.0, "peak_mem_mb": 5.0}, open(runs / (j["id"] + ".json"), "w"))
    n_real = int((T.kind == "real").sum())
    cache = (rng.random((len(T), 32, 32, 3)) * 255).astype(np.uint8)
    msgs = []
    R = audit.build_tables(T, P, S, J, str(runs), str(tmp_path / "out"), CLASSES, eff_rows=[{"model": "m1", "params_M": 1.0}],
                           F=audit.shortcut_features(cache, n_real), log=msgs.append)
    assert not [m for m in msgs if "skipped" in m], msgs
    for name in ["main_ladder", "inflation", "leaked_subsets", "released_vs_clean_split", "dose_per_seed", "dose_response", "class_by_body_part",
                 "accuracy_by_body_part", "accuracy_usual_vs_unusual_class", "image_controls", "efficiency", "public_sets_cv",
                 "public_sets_inflation", "public_to_internal", "vet_confirmed_subset", "audit_sources", "shortcut_baselines"]:
        assert name in R and os.path.exists(tmp_path / "out" / (name + ".csv")), name
    inf = R["inflation"]; assert (inf.inflation > 0).all() and (inf.n == 300).all()
    ls = R["leaked_subsets"]; assert (ls[ls.subset == "leaked, any type"].acc_random5 == 1).all()
    assert abs(ls[ls.subset == "not leaked"].gain).max() < 0.15
    d = R["dose_response"]; full = d[(d.copy_type == "mix") & (d.rate == 1.0)]; assert (full.acc == 1).all() and (full.inflation > 0.15).all()
    assert (R["released_vs_clean_split"].query("proto == 'leak'").acc_leaked_photos == 1).all()
    lad = R["main_ladder"]; assert lad.test.str.startswith("external").any() and (lad.seeds == 2).all()
    lr = audit.leak_rates({"random5": T.leak_random5.values[:300], "group5": leak.leak_types(T.group5.values[:n_real], P, T.dup_group.values[:n_real])[:300]})
    assert lr.share_leaked[0] > 0 and lr.share_leaked[1] == 0
    assert (R["shortcut_baselines"].baseline == "body_part_shown").any() and len(R["audit_sources"]) == 2

def test_training_job_on_cpu(tmp_path):
    torch = pytest.importorskip("torch"); pytest.importorskip("timm")
    from smartvet.model import cvtrain
    g = torch.Generator().manual_seed(0); xb = torch.randint(0, 255, (4, 40, 40, 3), dtype=torch.uint8)
    x = cvtrain.gpu_train_batch(xb, 32, g); assert x.shape == (4, 3, 32, 32) and torch.isfinite(x).all()
    assert torch.allclose(cvtrain.gpu_eval_batch(xb, 32)[0, :, 0, 0] * torch.tensor(cvtrain.STD) + torch.tensor(cvtrain.MEAN), xb[0, 4, 4].float() / 255, atol=1e-5)
    f = xb.permute(0, 3, 1, 2).float() / 255
    for c in cvtrain.CONTROLS:
        o = cvtrain.apply_control(f[:, :, :35, :35], c); assert o.shape == (4, 3, 35, 35) and float(o.min()) >= 0 and float(o.max()) <= 1
    assert torch.equal(cvtrain.apply_control(f, "centre_hidden")[:, :, 0], f[:, :, 0]) and not torch.equal(cvtrain.apply_control(f, "centre_hidden"), f)
    rng = np.random.default_rng(0); cache = (rng.random((24, 72, 72, 3)) * 255).astype(np.uint8); y = np.arange(24) % 3
    work = tmp_path; np.save(work / "cache.npy", cache); np.save(work / "labels.npy", y)
    np.savez(work / "sets.npz", tr=np.arange(16, dtype=np.int32), te=np.arange(16, 24, dtype=np.int32))
    json.dump({"epochs": 1, "bs": 8, "size": 64, "pretrained": False}, open(work / "config.json", "w"))
    job = {"id": "t.internal.group5.f0.efficientnet_b0.s1", "exp": "cv", "data": "internal", "proto": "group5", "fold": 0,
           "model": "efficientnet_b0", "seed": 1, "train": "tr", "evals": {"test": "te"}, "controls": ["no_colour"]}
    json.dump([job], open(work / "jobs.json", "w"))
    cvtrain.worker(str(work))
    z = np.load(work / "runs" / (job["id"] + ".npz")); m = json.load(open(work / "runs" / (job["id"] + ".json")))
    assert z["test_prob"].shape == (8, 3) and z["ctrl_no_colour"].shape == (8, 3) and np.allclose(z["test_prob"].astype(float).sum(1), 1, atol=1e-2)
    assert list(z["test_idx"]) == list(range(16, 24)) and m["train_n"] == 16 and len(m["hist"]) == 1
    cvtrain.worker(str(work))                                                             # second call: nothing to do, no error

def test_extra_plan():
    """Second fold assignment, another copy rule, and the size control of the planted-copy test."""
    T, P, S, J = _toy()
    T = T[T.kind == "real"].drop(columns=["kind", "copy_of", "copy_type"]).reset_index(drop=True); it = (T.source == "internal").values
    T["random5_b"] = -1; T["group5_b"] = -1; T["group5_s096"] = -1
    T.loc[it, "random5_b"], T.loc[it, "group5_b"] = leak.make_folds(T.y.values[it], T.dup_group.values[it], 5, 7)
    T.loc[it, "group5_s096"] = leak.make_folds(T.y.values[it], T.id.values[it], 5, 42)[1]
    te0, tr0 = np.where(it & (T.group5 == 0).values)[0], np.where(it & (T.group5 != 0).values)[0]
    cb = leak.control_bases(T, te0, tr0)
    assert not set(cb) & set(te0) and (np.bincount(T.y.values[cb], minlength=3) == np.bincount(T.y.values[te0], minlength=3)).all()
    T = leak.add_copies(T, np.r_[te0, cb])
    S, J = leak.build_plan(T, ["m1", "m2"], [42, 43], controls=["no_colour"], pub_min=50); n0 = len(S)
    X = leak.extra_plan(T, S, ["m1"], [42, 43], ctrl_seeds=1)
    assert len({j["id"] for j in J + X}) == len(J) + len(X) and all(j["train"] in S and j["evals"]["test"] in S for j in X)
    assert pd.Series([j["exp"] for j in X]).value_counts().to_dict() == {"cv2": 10, "cvrule": 5, "dosectl": 4}
    real = (T.kind == "real").values
    for f in range(5):
        assert not set(T.dup_group.values[S[f"int2.group5.f{f}.tr"]]) & set(T.dup_group.values[S[f"int2.group5.f{f}.te"]])
    assert any((S[f"int2.group5.f{f}.te"] != S[f"int.group5.f{f}.te"]).any() if len(S[f"int2.group5.f{f}.te"]) == len(S[f"int.group5.f{f}.te"]) else True for f in range(5))
    for r in [0.1, 0.25, 0.5, 1.0]:
        a, b = S[f"dose.mix.r{r}.tr"], S[f"dosectl.mix.r{r}.tr"]; ca, cb_ = a[~real[a]], b[~real[b]]
        assert len(ca) == len(cb_) > 0                                               # same number of extra training photos
        assert sorted(T.copy_type.values[ca]) == sorted(T.copy_type.values[cb_])      # same copy types
        assert (np.bincount(T.y.values[ca], minlength=3) == np.bincount(T.y.values[cb_], minlength=3)).all()   # same classes
        assert not set(T.copy_of.values[cb_]) & set(te0) and set(T.copy_of.values[ca]) <= set(te0)             # control: no copy of a test photo
