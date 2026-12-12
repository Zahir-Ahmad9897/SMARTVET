# %% [markdown]
# # Notebook 13: source shortcut (gate 1.4) and border shortcut (gate 1.7) on the clean photos v1
# **Settings:** GPU **T4 x2**, Internet ON, Kaggle Secret `HF_TOKEN` (can read and write `zahir9897/smartvet-sg-results`). Run with **Save Version -> Save & Run All (Commit)**. About 10 to 20 minutes (UNVERIFIED: not timed yet).
#
# **Why:** in the list v1 most sources hold only one or two classes (for example `lumpy_unbal` is all LSD, `cows_fmd` has almost no FMD). A model can then learn "which source" instead of "which disease". Gate 1.4 asks for a model trained to predict the source, tested and reported. Gate 1.7 asks the same for the photo border (background).
#
# **What it does:**
# 1. Frozen DINOv2 ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`, 252 px, the same encoder as notebook 07c) gives one embedding per clean photo in two views: **full** photo, and **border only** (outer 15% of each side kept, the centre filled with grey). One worker per GPU (cuda:0, cuda:1).
# 2. Simple features on the CPU: 8x8 thumbnail, colour histogram, photo size (width, height, aspect).
# 3. Linear probes (logistic regression, balanced class weights, C = 1, seed 42), trained on the `train` split, scored on `test` (and `val`), balanced accuracy and macro F1 with 95% bootstrap CI over `split_group`:
#    - A. class from the source name alone (how much the source alone tells), plus Cramer's V of source x class;
#    - B. source from each feature (can a model learn the source?);
#    - C. source inside one class, from the full embedding (source cues that are not the disease);
#    - D. class from each feature, overall and per source (border = gate 1.7);
#    - E. leave one source out: class from the full embedding, trained without one mixed source (and without its copy groups), tested on that source.
#
# **Input:** `smartvet-sg-results/nb11_clean_photos_v1/clean_photos_v1.zip` + `manifest.csv` (notebook 11).
#
# **Output** (saved to `smartvet-sg-results/nb13_source_check_v2/`; run 1 stays in `nb13_source_check_v1/`): `features.npz` (embeddings, ids), `probe_results.csv` (one row per test), `per_source.csv`, `loso.csv`, `summary.json`. On the computer: `python tools/source_check.py pull` copies the small tables to `results/source_check_v1/`.
#
#
# **Run 2 (2026-12-12, folder `_v2`):** same tests on the final list (3,988 photos, split v3). The class probes are also scored on `external` (held-out sources, vet labels) and on the test without collages (`test_no_collage`; collages are mostly LSD and were kept in the list). Test and external labels are the vet diagnosis; train and val labels are folder names.
#
# **Honesty:** class names are UNVERIFIED (folder or file names). A linear probe on a frozen encoder is a lower bound on what a fine-tuned model can learn. The pass rule of gates 1.4 and 1.7 is "tested and reported": this notebook reports, the student decides what to do with a strong shortcut.

# %% 1. Setup
import os, sys, json, time, zipfile, subprocess
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
import numpy as np, pandas as pd, torch
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download
SEED = 42; np.random.seed(SEED)

HF_OUT, HF_DIR, NB11 = 'zahir9897/smartvet-sg-results', 'nb13_source_check_v2', 'nb11_clean_photos_v1'
ENC, SIZE, BORDER = 'vit_base_patch14_dinov2.lvd142m', 252, 0.15
MIN_SOURCE = 20                # sources with fewer photos are joined as "other" for the source tests
N_BOOT = 1000
WORK, OUT = '/tmp/nb13', '/kaggle/working/nb13_out'
os.makedirs(WORK, exist_ok=True); os.makedirs(OUT, exist_ok=True)
api = HfApi(token=os.environ['HF_TOKEN']); T0 = time.time()
def save(msg):
    api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo=HF_DIR, commit_message=f'nb13: {msg}')
    print(f'saved to HF: {msg} | {time.time() - T0:.0f} s')
NGPU = torch.cuda.device_count(); print('GPUs:', NGPU)

# %% 2. Clean photos v1
M = pd.read_csv(hf_hub_download(HF_OUT, f'{NB11}/manifest.csv', repo_type='model', token=os.environ['HF_TOKEN']), keep_default_na=False)
z = zipfile.ZipFile(hf_hub_download(HF_OUT, f'{NB11}/clean_photos_v1.zip', repo_type='model', token=os.environ['HF_TOKEN']))
z.extractall(f'{WORK}/img')
M['path'] = f'{WORK}/img/' + M.file
assert all(os.path.exists(p) for p in M.path), 'a photo of the manifest is missing in the zip'
M['collage'] = M.id.isin(set(pd.read_csv(hf_hub_download(HF_OUT, 'nb13_source_check_v2/input/collage_ids.csv', repo_type='model', token=os.environ['HF_TOKEN'])).id)).astype(int)   # photos the student marked as collage
M['src'] = M.source.where(M.source.map(M.source.value_counts()) >= MIN_SOURCE, 'other')
print('photos:', len(M)); print(pd.crosstab(M.source, M.label, margins=True)); print(pd.crosstab(M.src, M.split))

# %% 3. DINOv2 embeddings, full photo and border only, one worker per GPU
WORKER = r'''
import sys, numpy as np, pandas as pd, torch, timm
from PIL import Image
part, out, enc, size, border = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
torch.manual_seed(42)
P = pd.read_csv(part, keep_default_na=False)
m = timm.create_model(enc, pretrained=True, img_size=size, num_classes=0).cuda().eval().half()
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
b = int(round(border * size))
def views(p):
    a = np.asarray(Image.open(p).convert('RGB').resize((size, size), Image.BICUBIC), np.float32) / 255   # whole photo, squeezed to a square
    full = (a - MEAN) / STD
    bo = full.copy(); bo[b:size - b, b:size - b] = 0.0                                                  # 0 after normalising = ImageNet mean grey
    return full, bo
F, B = [], []
with torch.no_grad():
    for i in range(0, len(P), 64):
        v = [views(p) for p in P.path[i:i + 64]]
        for k, store in ((0, F), (1, B)):
            x = torch.from_numpy(np.stack([t[k] for t in v]).transpose(0, 3, 1, 2)).cuda().half()
            store.append(m(x).float().cpu().numpy())
        print(i + len(v), 'of', len(P), flush=True)
np.savez(out, ids=P.id.values, full=np.concatenate(F), border=np.concatenate(B))
'''
open(f'{WORK}/worker.py', 'w').write(WORKER)
n_work = max(1, min(2, NGPU)); procs, outs = [], []
for g, part in enumerate(np.array_split(np.arange(len(M)), n_work)):
    pf, of = f'{WORK}/part{g}.csv', f'{WORK}/emb{g}.npz'
    M.iloc[part][['id', 'path']].to_csv(pf, index=False); outs.append(of)
    procs.append(subprocess.Popen([sys.executable, f'{WORK}/worker.py', pf, of, ENC, str(SIZE), str(BORDER)],
                                  env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}, stdout=open(f'{WORK}/worker{g}.log', 'w'), stderr=subprocess.STDOUT))
print('workers:', n_work)
def last_line(f):
    l = open(f).read().strip().splitlines() if os.path.exists(f) else []
    return l[-1] if l else 'starting'
while any(p.poll() is None for p in procs):
    time.sleep(30)
    print(' | '.join(last_line(f'{WORK}/worker{g}.log') for g in range(n_work)), f'| {time.time() - T0:.0f} s', flush=True)
for g, p in enumerate(procs):
    assert p.returncode == 0, f'worker {g} failed:\n' + ''.join(open(f'{WORK}/worker{g}.log').readlines()[-15:])
E = [np.load(o, allow_pickle=True) for o in outs]
ids = np.concatenate([e['ids'] for e in E]); assert list(ids) == list(M.id), 'embedding order differs from the manifest'
FEAT = {'dino_full': np.concatenate([e['full'] for e in E]), 'dino_border': np.concatenate([e['border'] for e in E])}
np.savez_compressed(f'{OUT}/features.npz', ids=ids, **FEAT)
save('DINOv2 embeddings, full photo and border only')

# %% 4. Simple features on the CPU
def thumb(p, s=8): return np.asarray(Image.open(p).convert('RGB').resize((s, s), Image.BILINEAR), np.float32).ravel() / 255
def hist(p, bins=8):
    a = np.asarray(Image.open(p).convert('RGB').resize((128, 128)))
    h, _ = np.histogramdd(a.reshape(-1, 3), bins=(bins,) * 3, range=((0, 256),) * 3)
    return (h.ravel() / h.sum()).astype(np.float32)
FEAT['thumb8'] = np.stack([thumb(p) for p in M.path])
FEAT['colour_hist'] = np.stack([hist(p) for p in M.path])
wu, hu = M.w_used.astype(float).values, M.h_used.astype(float).values
FEAT['size'] = np.stack([np.log(wu), np.log(hu), np.log(wu / hu), M.w.astype(float).values / M.h.astype(float).values], 1)
print({k: v.shape for k, v in FEAT.items()}, f'| {time.time() - T0:.0f} s')

# %% 5. Probes
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, f1_score

def probe(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0, class_weight='balanced', random_state=SEED))

def scores(y, p, groups, seed=SEED):
    """Balanced accuracy and macro F1, 95% CI by resampling split groups (copies stay together)."""
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    labels = np.unique(y)
    ba = balanced_accuracy_score(y, p); f1 = f1_score(y, p, labels=labels, average='macro', zero_division=0)
    ug = np.unique(groups); idx = {g: np.flatnonzero(groups == g) for g in ug}; rng = np.random.default_rng(seed); bs = []
    for _ in range(N_BOOT):
        k = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if len(np.unique(y[k])) > 1: bs.append(balanced_accuracy_score(y[k], p[k]))
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return {'n': len(y), 'n_classes': len(labels), 'chance': 1 / len(labels), 'bal_acc': round(ba, 4), 'ba_lo': round(lo, 4), 'ba_hi': round(hi, 4), 'macro_f1': round(f1, 4)}

def cramers_v(a, b):
    from scipy.stats import chi2_contingency
    t = pd.crosstab(a, b).values; chi2 = chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(chi2 / (t.sum() * (min(t.shape) - 1))))

tr, va, te = (M.split == 'train').values, (M.split == 'val').values, (M.split == 'test').values
G = M.split_group.astype(str).values
ex = (M.split == 'external').values; is_col = (M.collage == 1).values
rows, per_src, preds = [], [], {}

# A. class from the source name alone: the most common class of each source in train
maj = M[tr].groupby('source').label.agg(lambda s: s.value_counts().idxmax())
for nm, m in (('val', va), ('test', te)):
    p = M.source[m].map(maj).fillna(M.label[tr].value_counts().idxmax())
    rows.append({'test': 'A_class_from_source_name', 'feature': 'source', 'target': 'class', 'eval': nm, **scores(M.label[m], p, G[m])})
cv = {'cramers_v_source_x_class_all': round(cramers_v(M.source, M.label), 4)}
print('A done', cv)

# B. source from each feature; D. class from each feature (dino_border = gate 1.7)
for target, col, test in (('source', 'src', 'B_source'), ('class', 'label', 'D_class')):
    y = M[col].values
    for f, X in FEAT.items():
        clf = probe().fit(X[tr], y[tr])
        evs = [('val', va), ('test', te)] + ([('external', ex), ('test_no_collage', te & ~is_col)] if target == 'class' else [])   # external sources are not in train: no source test there
        for nm, m in evs:
            if not m.any(): continue
            p = clf.predict(X[m]); rows.append({'test': test, 'feature': f, 'target': target, 'eval': nm, **scores(y[m], p, G[m])})
            if target == 'class' and nm == 'test': preds[f] = p
        print(test, f, {r['eval']: r['bal_acc'] for r in rows[-len(evs):]}, f'| {time.time() - T0:.0f} s', flush=True)

# D per source: class score of each feature inside each source of the test split (sources with 2+ classes and 10+ test photos)
for s, g in M[te].groupby('source'):
    if g.label.nunique() < 2 or len(g) < 10: continue
    k = np.flatnonzero(te)[np.isin(M.id[te].values, g.id.values)]
    for f, p in preds.items():
        sel = np.isin(np.flatnonzero(te), k)
        per_src.append({'source': s, 'feature': f, 'classes_in_source': ','.join(sorted(g.label.unique())), **scores(M.label.values[k], p[sel], G[k])})

# C. source inside one class (full embedding): sources with 20+ train and 5+ test photos of that class
for c in sorted(M.label.unique()):
    cnt_tr = M[tr & (M.label == c).values].source.value_counts(); cnt_te = M[te & (M.label == c).values].source.value_counts()
    keep = [s for s in cnt_tr.index if cnt_tr[s] >= 20 and cnt_te.get(s, 0) >= 5]
    if len(keep) < 2: continue
    mc = (M.label == c).values & M.source.isin(keep).values
    clf = probe().fit(FEAT['dino_full'][tr & mc], M.source.values[tr & mc])
    p = clf.predict(FEAT['dino_full'][te & mc])
    rows.append({'test': f'C_source_within_{c}', 'feature': 'dino_full', 'target': 'source', 'eval': 'test', 'sources': ','.join(keep), **scores(M.source.values[te & mc], p, G[te & mc])})
    print('C', c, keep, rows[-1]['bal_acc'])

# E. leave one source out: class from the full embedding; the left-out source and its copy groups are not in training
loso = []
big = M.groupby(['source', 'label']).size(); big = big[big >= 20]       # classes with 20+ photos in a source
mixed = [s for s in big.index.get_level_values(0).unique() if len(big[s]) >= 2]
for s in mixed:
    out_m = (M.source == s).values; grp = set(G[out_m])                    # copy groups of the source leave training too
    out_m = out_m & M.label.isin(big[s].index).values                      # scored only on its classes with 20+ photos
    train_m = tr & ~out_m & ~np.isin(G, list(grp))
    clf = probe().fit(FEAT['dino_full'][train_m], M.label.values[train_m])
    cls_out = sorted(M.label[out_m].unique())
    p = clf.predict(FEAT['dino_full'][out_m])
    r = {'left_out': s, 'classes_in_source': ','.join(cls_out), 'n_train': int(train_m.sum()), **scores(M.label.values[out_m], p, G[out_m])}
    same = [x for x in per_src if x['source'] == s and x['feature'] == 'dino_full']        # the in-source score of D for comparison (test split only)
    r['in_source_test_bal_acc'] = same[0]['bal_acc'] if same else np.nan
    r['pred_share'] = json.dumps({k: round(float(v), 3) for k, v in pd.Series(p).value_counts(normalize=True).items()})
    loso.append(r); print('E', s, r['bal_acc'], 'in-source', r['in_source_test_bal_acc'])

R = pd.DataFrame(rows); PS = pd.DataFrame(per_src); LO = pd.DataFrame(loso)
R.to_csv(f'{OUT}/probe_results.csv', index=False); PS.to_csv(f'{OUT}/per_source.csv', index=False); LO.to_csv(f'{OUT}/loso.csv', index=False)
print(R[R['eval'] == 'test'][['test', 'feature', 'target', 'n', 'chance', 'bal_acc', 'ba_lo', 'ba_hi']].to_string(index=False))

# %% 6. Summary and save
def ver(m):
    from importlib.metadata import version
    try: return version(m)
    except Exception: return 'not installed'
def get(test, feature, ev='test'):
    x = R[(R.test == test) & (R.feature == feature) & (R['eval'] == ev)]
    return None if x.empty else {k: (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v) for k, v in x.iloc[0][['n', 'chance', 'bal_acc', 'ba_lo', 'ba_hi', 'macro_f1']].items()}
summ = {'photos': len(M), 'per_source_and_class': {s: {c: int(n) for c, n in g.label.value_counts().sort_index().items()} for s, g in M.groupby('source')},
        **cv, 'source_classes_for_tests': sorted(M.src.unique()),
        'A_class_from_source_name_test': get('A_class_from_source_name', 'source'),
        'B_source_test': {f: get('B_source', f) for f in FEAT}, 'D_class_test': {f: get('D_class', f) for f in FEAT},
        'D_class_external': {f: get('D_class', f, 'external') for f in FEAT}, 'D_class_test_no_collage': {f: get('D_class', f, 'test_no_collage') for f in FEAT},
        'collages': {s: int(n) for s, n in M[M.collage == 1].split.value_counts().items()},
        'C_source_within_class_test': {t.replace('C_source_within_', ''): get(t, 'dino_full') for t in R.test.unique() if t.startswith('C_')},
        'E_leave_one_source_out': LO[['left_out', 'n', 'bal_acc', 'ba_lo', 'ba_hi', 'in_source_test_bal_acc']].to_dict('records'),
        'encoder': f'{ENC}, {SIZE} px, frozen, whole photo squeezed to a square; border view keeps {int(BORDER * 100)}% of each side',
        'probe': 'StandardScaler + LogisticRegression C=1, class_weight balanced, trained on train, scored on val and test',
        'ci': f'95% bootstrap over split_group, {N_BOOT} draws', 'gpus': NGPU, 'workers': n_work, 'seconds': round(time.time() - T0),
        **{m: ver(m) for m in ('torch', 'timm', 'scikit-learn')},
        'note': 'Linear probes on a frozen encoder: a lower bound on what a fine-tuned model can learn. Class names UNVERIFIED.'}
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1, default=str); print(json.dumps(summ, indent=1, default=str))
save('source and border shortcut probes')
