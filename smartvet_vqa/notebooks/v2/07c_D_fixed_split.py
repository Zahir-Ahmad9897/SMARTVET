# %% [markdown]
# # Notebook 07c-D: frozen model, fixed and repeated external splits (the last 07c notebook)
# **Settings:** GPU T4, Internet ON, Kaggle Secret `HF_TOKEN`, same data input as 07c-C. Run with **Save Version -> Save & Run All (Commit)**. Results go to Hugging Face `smartvet-sg-results/nb07c_D`.
#
# **Scope:** FMD, LSD, Healthy only. **No model choice in this notebook:** the model was chosen on dev images in 07c-C (MobileNetV4-M + distilled MobileNetV4-Hybrid-M). This notebook only measures it honestly.
#
# **Why 07c-D (problems found in 07c-C, verified in its logs and result files)**
# 1. **The external test photos changed between runs** (555 vs 542 photos): files were read in disk order and duplicate-group names depended on that order. Fixed: sorted file list, order-free group names, and the split is **saved to HF and re-used** by every later run. Each run prints a **fingerprint** of every split; equal fingerprints = identical photos.
# 2. **One split is not enough:** results moved by several points between runs. Now **5 external splits** (1/4 training, 1/4 threshold, 1/2 test, by duplicate group); every number is reported as mean +- SD over the 5 splits.
# 3. **The app export hung for 2 hours** (INT8 error on MobileNetV4-M, then no output during the hybrid export). The export is moved to notebook **07c-E (CPU only, no GPU quota)**, where every step runs in a separate process with a time limit. This notebook saves everything 07c-E needs (`app_inputs/`).
#
# **Fixed before results:** duplicate threshold 0.93 (the value both 07c-C runs picked), non-cattle P > 0.7, operating point **3% target miss** (5% was the 07c-C headline and failed on external photos: 6.3% miss; this is reported). Gate and body-part head use internal training photos only, so they are the same for every split.
#
# **Time:** about 1 hour (07c-C took 44 min for one split).

# %% [markdown]
# ## Cell 1: Setup

# %% 1. Setup
import os, sys, json, subprocess, time, glob, re, hashlib
subprocess.run('pip install -q timm imagehash easyocr', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], check=True)
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
subprocess.run(f'cd {ROOT} && python -m pytest -q tests', shell=True)
OUT = '/kaggle/working/results07c_D'; HF_DIR = 'nb07c_D'; AIN = f'{OUT}/app_inputs'
os.makedirs(AIN, exist_ok=True)
K = 5                                             # external splits
SEEDS = [42, 43, 44]
ALPHAS = [0.03, 0.05, 0.075, 0.10, 0.15, 0.20]
A_MAIN = 0.03                                     # operating point (high recall)
NONCATTLE_P = 0.7
DUP_THR = 0.93
SIZE = 384
W_SIGN = 3.0
CHOSEN = 'mnv4_m+mnv4_h_distill'                  # frozen: chosen on dev images in 07c-C
CONFIGS = {CHOSEN: ['mnv4_m', 'mnv4_h_distill'],
           'mnv4_m+mnv4_m_distill (07c-B)': ['mnv4_m', 'mnv4_m_distill'],
           'mnv4_h_distill alone': ['mnv4_h_distill'],
           'mnv4_m alone': ['mnv4_m']}

from huggingface_hub import HfApi, hf_hub_download
api = HfApi(token=os.environ['HF_TOKEN'])
HF_OUT = 'zahir9897/smartvet-sg-results'
def save_to_hf(msg):
    for attempt in range(3):
        try:
            api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo=HF_DIR, commit_message=msg)
            print('saved to HF:', msg); return
        except Exception as e:
            print('HF upload failed, retrying:', e); time.sleep(30)
def hf_file(path):
    return hf_hub_download(HF_OUT, path, token=os.environ['HF_TOKEN'])
T0 = time.time()
def elapsed(): return f'{(time.time() - T0) / 60:.1f} min'

# %% [markdown]
# ## Cell 2: Internal data (same internal TEST set as 07c-A/B/C; rows sorted by id so the val_fit / val_cal split is reproducible)

# %% 2. Internal data
import pandas as pd, numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from smartvet.config import load_pack, CLASSES
from smartvet.data.load import load_internal
pack = load_pack('cattle')
df = load_internal()
sp = pd.read_csv(hf_hub_download('zahir9897/smartvet-cnn-baselines', 'results/splits.csv', token=os.environ['HF_TOKEN']))
sp = sp[['id', 'split_clean', 'region', 'view', 'group_id']].rename(columns={'split_clean': 'split'})
df = df.drop(columns=['region']).merge(sp, on='id', how='inner').sort_values('id').reset_index(drop=True)
df['dup_group'] = 'g' + df.group_id.astype(str)
va = df[df.split == 'val']
_, cal = next(StratifiedGroupKFold(2, shuffle=True, random_state=0).split(va, va.disease, va.dup_group))
df.loc[va.index, 'split'] = 'val_fit'
df.loc[va.index[cal], 'split'] = 'val_cal'
assert df.groupby('dup_group').split.nunique().max() == 1, 'duplicate group crosses splits'
print(df.groupby(['split', 'disease']).size().unstack())

# %% [markdown]
# ## Cell 3: External data and the 5 saved splits (+ fingerprints)
# First run: the splits are made and saved to HF (`splits_external.csv`). Every later run loads that file, so the photos cannot change.

# %% 3. External data
from smartvet.data.external import load_external
from smartvet.data.dedup import find_groups
ext = load_external({}).sort_values('id').reset_index(drop=True)
both = find_groups(pd.concat([df.assign(split_orig=df.split), ext.assign(split_orig='external')], ignore_index=True))
seen = set(both[both.split_orig != 'external'].dup_group)
ext = both[(both.split_orig == 'external') & ~both.dup_group.isin(seen)].sort_values('id').reset_index(drop=True)
SCOLS = [f'split_{k}' for k in range(K)]
try:
    SPL = pd.read_csv(hf_file(f'{HF_DIR}/splits_external.csv'))
    print('external splits LOADED from HF (same photos as the first 07c-D run)')
    print('  saved photos not found now:', len(set(SPL.id) - set(ext.id)), '| new photos ignored:', len(set(ext.id) - set(SPL.id)))
    ext = ext.drop(columns=['dup_group']).merge(SPL, on='id', how='inner').rename(columns={'ext_group': 'dup_group'})
except Exception as e:
    print('no saved split on HF (', type(e).__name__, ') -> making the 5 splits now')
    lab = ext.source.astype(str) + '|' + ext.disease.astype(str)
    for k in range(K):
        s = np.full(len(ext), 'ext_test', dtype=object)
        f = list(StratifiedGroupKFold(4, shuffle=True, random_state=k).split(ext, lab, ext.dup_group))
        s[f[0][1]] = 'ext_fit'; s[f[1][1]] = 'ext_cal'; ext[f'split_{k}'] = s
    ext[['id', 'dup_group'] + SCOLS].rename(columns={'dup_group': 'ext_group'}).to_csv(f'{OUT}/splits_external.csv', index=False)
ext['split'] = 'external'
for c in SCOLS: assert ext.groupby('dup_group')[c].nunique().max() == 1, 'external duplicate group crosses splits'
def fingerprint(ids): return hashlib.sha1('\n'.join(sorted(map(str, ids))).encode()).hexdigest()[:10]
FP = {f'internal_{s}': fingerprint(df.id[df.split == s]) for s in ['train', 'val_fit', 'val_cal', 'test']}
FP['external_all'] = fingerprint(ext.id)
for c in SCOLS:
    for s in ['ext_fit', 'ext_cal', 'ext_test']: FP[f'{c}:{s}'] = fingerprint(ext.id[ext[c] == s])
json.dump(FP, open(f'{OUT}/split_fingerprints.json', 'w'), indent=1)
print('SPLIT FINGERPRINTS (must be identical in every run):'); print(json.dumps(FP, indent=1))
print(ext.groupby(['source', 'split_0', 'disease']).size().unstack(fill_value=0))
save_to_hf('external splits')

# %% [markdown]
# ## Cell 4: Labels. Vet diagnosis = truth for the internal test set

# %% 4. Labels
import torch
from smartvet.data.signs import silver_signs, sign_names
from smartvet.model.signs import evidence_mask
from smartvet.data.clean import region_group
SN = sign_names(pack)
ALL = pd.concat([df, ext], ignore_index=True)
ALL['is_ext'] = (ALL.split == 'external').values
ALL['grp'] = np.where(ALL.is_ext, 'ext:' + ALL.source.astype(str), 'internal')
SRC = sorted(ALL.loc[ALL.is_ext, 'source'].astype(str).unique())
H = CLASSES.index('Healthy')
try:
    vb = pd.read_csv(hf_file('nb07c_B/chosen_decisions.csv'))
    vb = vb[vb.split == 'test']; vb.index = vb.id.astype(str)
    VS, VDX = vb.vet_status, vb.label.where(vb.vet_status == 'confirmed', '')
    print('vet labels: from nb07c_B/chosen_decisions.csv')
except Exception as e:
    print('07c-B results not readable (', type(e).__name__, ') -> looking for a filled vet sheet on Kaggle input')
    cand = [p for p in sorted(glob.glob('/kaggle/input/**/*.csv', recursive=True))
            if 'vet_action' in pd.read_csv(p, nrows=1).columns]
    assert cand, 'no vet labels: attach the filled vet_sheet.csv (with vet_action column)'
    vet = pd.read_csv(cand[0]).fillna(''); vet.index = vet.image.astype(str).str.replace(r'\.jpg$', '', regex=True)
    dx = vet.vet_diagnosis.astype(str).str.strip()
    VS = pd.Series(np.where(vet.vet_action.astype(str).str.strip().eq('rejected') | dx.eq(''), 'rejected',
                            np.where(dx.isin(CLASSES), 'confirmed', 'unclear')), index=vet.index)
    VDX = dx.where(VS == 'confirmed', '')
it = (ALL.split == 'test').values
ids = ALL.id.astype(str)
ALL['vet_status'] = 'none'
ALL.loc[it, 'vet_status'] = ids[it].map(VS).fillna('not_reviewed').values
ALL['label'] = np.where(it & (ALL.vet_status == 'confirmed').values, ids.map(VDX).fillna('').values, ALL.disease)
print('vet status (internal test):', ALL.vet_status[it].value_counts().to_dict())
reg_txt = ALL['region'].fillna('') if 'region' in ALL else pd.Series('', index=ALL.index)
ALL['region_true'] = [region_group(i if e else r) for i, r, e in zip(ALL.id.astype(str), reg_txt, ALL.is_ext)]
y_all = ALL.label.map({c: i for i, c in enumerate(CLASSES)}).values
assert not pd.isna(y_all).any(), 'unknown label'
y_all = y_all.astype(int)
S_all = silver_signs(ALL, pack); S_all[ALL.is_ext.values] = -100
MASK = evidence_mask(pack, CLASSES)
Y_NAME, GROUPS, GRP = ALL.label.values, ALL.dup_group.values, ALL.grp.values
sick_all = y_all != H
INT_TEST_VET = np.where(it & (ALL.vet_status == 'confirmed').values)[0]
VETSETS = {k: np.where(it & (ALL.vet_status == k).values)[0] for k in ['confirmed', 'unclear', 'rejected']}
POOLS = ['train', 'val_fit', 'val_cal', 'ext_fit', 'ext_cal']
dev = 'cuda'
yt, St = torch.as_tensor(y_all, device=dev), torch.as_tensor(S_all, device=dev)
print('images:', len(ALL), '| internal vet-confirmed test:', len(INT_TEST_VET))

# %% [markdown]
# ## Cell 4b: Cattle-only input (text masked, animal crop) + non-cattle check (once for all images)

# %% 4b. Clean images
from PIL import Image, ImageDraw
from IPython.display import display
from smartvet.data.clean import clean_all, gate_rules, noncattle_prob, photo_tips, TIP_TEXT
META = clean_all(ALL.path.values, '/kaggle/working/images_clean')
ALL['path_orig'] = ALL.path.values
for c in META.columns: ALL[c] = META[c].values
ALL['path'] = ALL.path_clean
try:
    ALL['p_noncattle'] = noncattle_prob(ALL.path_orig.values)
except Exception as e:
    print('non-cattle check FAILED, nothing is removed:', type(e).__name__, str(e)[:200]); ALL['p_noncattle'] = 0.0
NC = (ALL.p_noncattle > NONCATTLE_P).values
if NC[(ALL.split == 'train').values].mean() > 0.10:
    print('WARNING: >10% of train flagged -> check unreliable, nothing removed'); NC[:] = False
print('flagged non-cattle (removed only from training/calibration pools):', int(NC.sum()), '| elapsed', elapsed())

# %% [markdown]
# ## Cell 4c: Rotation-aware duplicate similarity (once) and the 5 per-split pools
# An image in a lower-priority split (train < val_fit < calibration < test) is removed if it looks like a copy of an image in a higher-priority split. Fixed threshold 0.93.

# %% 4c. Duplicates + pools per split
from smartvet.model.feats import TokenEncoder, extract_tokens, rotation_embeddings
teacher = TokenEncoder('dinov2_b', size=252)
EMB = rotation_embeddings(teacher, ALL.path.values, size=252)
E = EMB.to(dev).float(); E0 = E[:, 0]; N = len(E)
SIMn = np.empty((N, N), np.float32)
for i in range(0, N, 256):
    SIMn[i:i + 256] = torch.einsum('avd,nd->avn', E[i:i + 256], E0).amax(1).cpu().numpy()
SIMn = np.maximum(SIMn, SIMn.T); np.fill_diagonal(SIMn, -1)
teacher.cpu(); del E, E0, EMB, teacher; torch.cuda.empty_cache()
RANK = {'train': 0, 'ext_fit': 0, 'val_fit': 1, 'val_cal': 2, 'ext_cal': 2, 'test': 3, 'ext_test': 3}
def split_names(k):
    s = ALL.split.values.astype(object).copy(); e = ALL.is_ext.values
    s[e] = ALL[f'split_{k}'].values[e]; return s
def make_pos(k):
    s = split_names(k)
    P = {n: np.where(s == n)[0] for n in POOLS + ['test', 'ext_test']}
    for n in POOLS: P[n] = P[n][~NC[P[n]]]
    rk = pd.Series(s).map(RANK).values; alive = np.zeros(N, bool)
    for n in P: alive[P[n]] = True
    rem = np.zeros(N, bool)
    for r in [0, 1, 2]:
        c = np.where((rk == r) & alive)[0]; hi = np.where((rk > r) & alive)[0]
        if len(c) and len(hi): rem[c] = (SIMn[np.ix_(c, hi)] >= DUP_THR).any(1)
    for n in POOLS: P[n] = P[n][~rem[P[n]]]
    return P, rem
POSK, DUPK = {}, {}
for k in range(K):
    POSK[k], DUPK[k] = make_pos(k)
    print(f'split {k}: duplicates removed {int(DUPK[k].sum())} |', {n: len(v) for n, v in POSK[k].items()})
print('elapsed', elapsed())

# %% [markdown]
# ## Cell 5: Encoders (no training: distilled students loaded from HF)

# %% 5. Encoders
student = TokenEncoder('mnv4_m', proj_dim=768)
student.load_state_dict(torch.load(hf_file('nb07c_A_clean/student_mnv4_m_distill.pt'), map_location='cpu'))
hyb = TokenEncoder('mnv4_h', proj_dim=768)
hyb.load_state_dict(torch.load(hf_file('nb07c_C/student_mnv4_h_distill.pt'), map_location='cpu'))
ENC = ['mnv4_m', 'mnv4_m_distill', 'mnv4_h_distill']
ENCODER_OBJ = {'mnv4_m': TokenEncoder('mnv4_m'), 'mnv4_m_distill': student, 'mnv4_h_distill': hyb}
PARAMS_M = {n: round(sum(p.numel() for p in ENCODER_OBJ[n].parameters()) / 1e6, 2) for n in ENC}
print('encoder params (M):', PARAMS_M)

# %% [markdown]
# ## Cell 6: Cache tokens (original + flipped view)

# %% 6. Tokens
from tqdm.auto import tqdm
TOK = {}
for name in ENC:
    TOK[name] = extract_tokens(ENCODER_OBJ[name], ALL.path.values, SIZE, desc=f'tokens {name}')
    ENCODER_OBJ[name].cpu(); print(name, tuple(TOK[name].shape), '| elapsed', elapsed())
torch.cuda.empty_cache()

# %% [markdown]
# ## Cell 7: "Take a new photo" gate + body-part head (internal training photos only -> same for every split)

# %% 7. Gate + body part
from smartvet.model.heads import patch_bank, normality_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
TR_INT = np.where((ALL.split == 'train').values & ~NC)[0]
VF_INT = np.where((ALL.split == 'val_fit').values & ~NC)[0]
X = TOK['mnv4_m'].to(dev)
CATTLE_BANK = patch_bank(X[TR_INT], n_keep=5000)
cattle = normality_score(X, CATTLE_BANK, reduce='mean')
T_CATTLE = float(np.quantile(cattle[VF_INT], 0.98))
BLUR_MIN = float(np.quantile(ALL.blur.values[TR_INT], 0.02))
GATE = gate_rules(ALL, blur_min=BLUR_MIN)
GATE[(GATE == '') & (cattle > T_CATTLE)] = 'does not look like cattle'
FEAT = X.float().mean((1, 2)).cpu().numpy(); del X; torch.cuda.empty_cache()
rtr = TR_INT[ALL.region_true.values[TR_INT] != '']
REG_SC = StandardScaler().fit(FEAT[rtr])
REG_LR = LogisticRegression(max_iter=3000, C=0.5, class_weight='balanced').fit(REG_SC.transform(FEAT[rtr]), ALL.region_true.values[rtr])
ALL['region_pred'] = REG_LR.predict(REG_SC.transform(FEAT))
p = INT_TEST_VET[ALL.region_true.values[INT_TEST_VET] != '']
print(f'body-part accuracy, internal test: {np.mean(ALL.region_pred.values[p] == ALL.region_true.values[p]):.3f} (n={len(p)})')
GV = [{'set': k, 'n': len(p), 'retake_rate': float((GATE[p] != '').mean()) if len(p) else np.nan,
       **pd.Series(GATE[p]).replace('', 'accepted').value_counts().to_dict()}
      for k, p in {**{'vet_' + a: b for a, b in VETSETS.items()}, 'external_all': np.where(ALL.is_ext)[0]}.items()]
GVT = pd.DataFrame(GV).fillna(0); GVT.to_csv(f'{OUT}/gate_vs_vet.csv', index=False)
print(GVT.round(3).to_string(index=False))

# %% [markdown]
# ## Cell 8: Heads on frozen tokens, for every split (main training set for all encoders; source-left-out sets for the chosen encoders)

# %% 8. Heads
from smartvet.model.heads import TokenSignModel, train_heads, predict_heads
from smartvet.eval.stats import macro_f1
def make_fn(name):
    c, t = TOK[name].size(-1), TOK[name].size(2)
    return lambda: TokenSignModel(c, t, len(SN), MASK)
def trainsets(k):
    P = POSK[k]; src_fit = ALL.source.astype(str).values[P['ext_fit']]
    T = {'int+ext': np.r_[P['train'], P['ext_fit']]}
    for s in SRC: T[f'int+ext_without_{s}'] = np.r_[P['train'], P['ext_fit'][src_fit != s]]
    return T
TSK = {k: trainsets(k) for k in range(K)}
UNSEEN_ENC = CONFIGS[CHOSEN]
RUN, LOG, HEAD_STATE = {}, [], {}
jobs = [(n, k, t, s) for n in ENC for k in range(K) for t in TSK[k] for s in SEEDS if t == 'int+ext' or n in UNSEEN_ENC]
cur = None
for n, k, tset, seed in tqdm(jobs, desc='head runs'):
    if cur != n: X = TOK[n].to(dev); cur = n
    m, info = train_heads(make_fn(n), X, yt, St, TSK[k][tset], POSK[k]['val_fit'], H, w_sign=W_SIGN, seed=seed)
    RUN[(k, tset, n, seed)] = predict_heads(m, X, np.arange(len(ALL)))
    if k == 0 and tset == 'int+ext':
        HEAD_STATE[(n, seed)] = {a: b.detach().cpu() for a, b in m.state_dict().items()}
    LOG.append({'encoder': n, 'split': k, 'trainset': tset, 'seed': seed, **info})
del X; torch.cuda.empty_cache()
pd.DataFrame(LOG).to_csv(f'{OUT}/train_log.csv', index=False)
print(pd.DataFrame(LOG).query("trainset == 'int+ext'").groupby('encoder').val_f1.agg(['mean', 'std']).round(4).to_string())
save_to_hf('heads'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 9: Safety evaluation on every split (per-source threshold; main protocol + one source fully unseen)

# %% 9. Safety
from smartvet.eval.safety import logit_sick, fit_temperature, RobustZ, crc_threshold, crc_threshold_groups, decide, safety_report
def member_params(run, fit):
    T = fit_temperature(run['logits'][fit], y_all[fit]); hp = fit[y_all[fit] == H]
    za, zb = RobustZ(logit_sick(run['logits'][hp], H, T)), RobustZ(run['gate'][hp])
    return {'T': float(T), 'a_med': float(za.med), 'a_s': float(za.s), 'b_med': float(zb.med), 'b_s': float(zb.s)}
def member_score(logits, gate, p):
    a = (logit_sick(logits, H, p['T']) - p['a_med']) / p['a_s']
    return np.maximum(a, (gate - p['b_med']) / p['b_s']), logits / p['T']
def ensemble(runs, fit):
    ms = [member_score(r['logits'], r['gate'], member_params(r, fit)) for r in runs]
    return np.mean([a for a, _ in ms], 0), np.mean([b for _, b in ms], 0)
def threshold(S, cal, a, mode='per_source'):
    cs = cal[sick_all[cal]]
    return crc_threshold_groups(S[cs], GRP[cs], a) if mode == 'per_source' else crc_threshold(S[cs], a)
def decisions(S, L, lam):
    d = decide(S, lam, L, CLASSES); d[GATE != ''] = 'retake'; return d
MAIN = '3_train+calibrate_on_external'
ROWS, SCORES = [], {}
for k in tqdm(range(K), desc='evaluation per split'):
    P = POSK[k]; src_cal = ALL.source.astype(str).values[P['ext_cal']]
    TESTS = {'internal_test_vet': INT_TEST_VET, 'ext_test_all': P['ext_test']}
    for s in SRC: TESTS[f'{s}|test_half'] = P['ext_test'][ALL.source.values[P['ext_test']] == s]
    PROTO = {MAIN: ('int+ext', SRC)}
    for s in SRC: PROTO[f'4_unseen_source_{s}'] = (f'int+ext_without_{s}', [x for x in SRC if x != s])
    for pname, (tset, srcs) in PROTO.items():
        for cname, names in CONFIGS.items():
            keys = [(k, tset, n, s) for n in names for s in SEEDS]
            if any(x not in RUN for x in keys): continue
            cal = np.r_[P['val_cal'], P['ext_cal'][np.isin(src_cal, srcs)]].astype(int)
            S, L = ensemble([RUN[x] for x in keys], P['val_fit'])
            if pname == MAIN: SCORES[(k, cname)] = (S, L, cal)
            for mode in (['per_source', 'pooled'] if cname == CHOSEN and pname == MAIN else ['per_source']):
                for a in ALPHAS:
                    lam = threshold(S, cal, a, mode); dec = decisions(S, L, lam)
                    base = {'split': k, 'protocol': pname, 'config': cname, 'cal': mode, 'alpha': a,
                            'valid': bool(np.isfinite(lam)), 'params_M': sum(PARAMS_M[n] for n in names)}
                    for tname, tp in TESTS.items():
                        if len(tp): ROWS.append({**base, 'test': tname, 'plain_macro_f1': macro_f1(y_all[tp], L[tp].argmax(1)),
                                                 **safety_report(Y_NAME[tp], dec[tp], GROUPS[tp])})
SF = pd.DataFrame(ROWS); SF.to_csv(f'{OUT}/safety_per_split.csv', index=False)
save_to_hf('safety per split'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 10: Results = mean +- SD over the 5 splits (test halves only). Recall = 1 - miss rate.

# %% 10. Results
MET = ['miss_rate', 'refer_rate', 'retake_rate', 'healthy_cleared', 'sick_right_disease', 'plain_macro_f1']
ps = SF.cal == 'per_source'
G = SF[ps].assign(held=lambda d: (d.miss_rate <= d.alpha).astype(int), valid=lambda d: d.valid.astype(int)).groupby(['protocol', 'config', 'test', 'alpha'])
SUM = G[MET].agg(['mean', 'std']); SUM.columns = [f'{a}_{b}' for a, b in SUM.columns]
SUM['splits_target_held'] = G.held.sum()
SUM['splits_valid'] = G.valid.sum()
SUM = SUM.reset_index(); SUM.to_csv(f'{OUT}/summary_over_splits.csv', index=False)
def pm(d, c): return d[f'{c}_mean'].map('{:.3f}'.format) + ' +- ' + d[f'{c}_std'].map('{:.3f}'.format)
def table(d):
    t = d[['config', 'test', 'alpha']].copy()
    for c in ['miss_rate', 'healthy_cleared', 'refer_rate', 'retake_rate', 'sick_right_disease']: t[c] = pm(d, c)
    t['target_held'] = d.splits_target_held.astype(str) + f'/{K}'; return t.to_string(index=False)
for a in [A_MAIN, 0.05]:
    d = SUM[(SUM.protocol == MAIN) & (SUM.alpha == a) & SUM.test.isin(['internal_test_vet', 'ext_test_all'])]
    print(f'\n=== MAIN protocol, target miss {a}, mean +- SD over {K} splits ===\n', table(d))
d = SUM[(SUM.protocol == MAIN) & (SUM.config == CHOSEN) & SUM.test.str.contains(r'\|test_half')]
print('\n=== chosen, per external source ===\n', table(d[d.alpha.isin([A_MAIN, 0.05])]))
d = SUM[SUM.protocol.str.startswith('4_') & (SUM.config == CHOSEN) & SUM.alpha.isin([A_MAIN, 0.05])]
print('\n=== chosen, one source fully unseen (not trained, not calibrated) ===\n',
      d.assign(config=d.protocol.str.replace('4_unseen_source_', 'unseen ')).pipe(table))
pool = SF[(SF.cal == 'pooled') & (SF.alpha == A_MAIN) & SF.test.str.contains(r'\|test_half')]
print('\n=== chosen, POOLED threshold (for comparison), miss per source ===\n',
      pool.groupby('test').miss_rate.agg(['mean', 'std']).round(3).to_string())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4.5))
for t, col in [('internal_test_vet', 'black'), ('ext_test_all', 'darkorange')]:
    d = SUM[(SUM.protocol == MAIN) & (SUM.config == CHOSEN) & (SUM.test == t)].sort_values('alpha')
    ax.errorbar(d.miss_rate_mean * 100, d.healthy_cleared_mean * 100, xerr=d.miss_rate_std * 100,
                yerr=d.healthy_cleared_std * 100, marker='o', color=col, capsize=3, label=t)
    for _, r in d.iterrows(): ax.annotate(f'{r.alpha:g}', (r.miss_rate_mean * 100, r.healthy_cleared_mean * 100),
                                          fontsize=7, xytext=(3, 3), textcoords='offset points')
ax.set_xlabel('sick cows called Healthy (%)'); ax.set_ylabel('healthy cows cleared (%)')
ax.set_title(f'{CHOSEN}: mean +- SD over {K} external splits (labels = target miss)', fontsize=8)
ax.grid(alpha=0.3); ax.legend(); fig.tight_layout(); fig.savefig(f'{OUT}/tradeoff_curve.png', dpi=150); display(fig); plt.close(fig)
# photo tips + decisions of the chosen system on split 0
S, L, cal = SCORES[(0, CHOSEN)]
LAM = {a: float(threshold(S, cal, a)) for a in ALPHAS}
dec = decisions(S, L, LAM[A_MAIN]); TIPS = photo_tips(ALL, ALL.region_pred.values, dec)
TT = []
for k_, p in {**{'vet_' + a: b for a, b in VETSETS.items()}, 'ext_test_split0': POSK[0]['ext_test']}.items():
    keys = pd.Series([x for t in TIPS[p] for x in t.split('|') if x]).value_counts().to_dict()
    TT.append({'set': k_, 'n': len(p), **pd.Series(dec[p]).value_counts().to_dict(), **{'tip:' + a: b for a, b in keys.items()}})
TTB = pd.DataFrame(TT).fillna(0); TTB.to_csv(f'{OUT}/decisions_and_tips_split0.csv', index=False)
print('\n=== decisions + photo tips, chosen system, split 0 (counts) ===\n', TTB.to_string(index=False))
pd.DataFrame({'id': ALL.id, 'split': split_names(0), 'source': ALL.source, 'label': ALL.label, 'vet_status': ALL.vet_status,
              'sick_score': S, 'decision': dec, 'retake_reason': GATE, 'tips': TIPS,
              'region_pred': ALL.region_pred}).to_csv(f'{OUT}/chosen_decisions_split0.csv', index=False)
save_to_hf('results over splits'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 11: Inputs for the app export (07c-E, CPU): heads, score constants, thresholds, gate, body-part head, and a check batch with the notebook's own outputs (split 0)

# %% 11. App inputs
from smartvet.model.data import transforms
names = CONFIGS[CHOSEN]; P = POSK[0]
MEMBERS = []
for n in names:
    for s in SEEDS:
        torch.save(HEAD_STATE[(n, s)], f'{AIN}/head_{n}_s{s}.pt')
        MEMBERS.append({'encoder': n, 'seed': s, 'head_file': f'head_{n}_s{s}.pt', **member_params(RUN[(0, 'int+ext', n, s)], P['val_fit'])})
rng = np.random.default_rng(0)
AG = np.r_[rng.choice(INT_TEST_VET, 48, replace=False), rng.choice(P['ext_test'], 48, replace=False)]
tf = transforms(SIZE)
xb = torch.stack([tf(Image.open(p_).convert('RGB')) for p_ in ALL.path.values[AG]]).numpy().astype(np.float16)
EL = np.stack([RUN[(0, 'int+ext', m['encoder'], m['seed'])]['logits'][AG] for m in MEMBERS], 1)
EG = np.stack([RUN[(0, 'int+ext', m['encoder'], m['seed'])]['gate'][AG] for m in MEMBERS], 1)
np.savez_compressed(f'{AIN}/check_batch.npz', x=xb, logits=EL, gate=EG, score=S[AG], decision=dec[AG].astype(str),
                    ids=ALL.id.values[AG].astype(str))
np.save(f'{AIN}/cattle_bank_fp16.npy', CATTLE_BANK.cpu().numpy().astype(np.float16))
APPIN = {
    'classes': CLASSES, 'healthy_index': H, 'input_px': SIZE, 'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225],
    'preprocess': 'clean (mask text, crop to animal) -> resize short side to input_px -> centre crop -> normalise',
    'chosen_config': CHOSEN, 'encoders': {'mnv4_m': {'timm': 'mobilenetv4_conv_medium.e500_r256_in1k', 'proj_dim': None, 'weights': 'timm pretrained'},
                                          'mnv4_h_distill': {'timm': 'mobilenetv4_hybrid_medium.ix_e550_r384_in1k', 'proj_dim': 768,
                                                             'weights': 'nb07c_C/student_mnv4_h_distill.pt'}},
    'n_signs': len(SN), 'members': MEMBERS,
    'score': 'per member: max((logit_sick(class_logits, T) - a_med) / a_s, (gate - b_med) / b_s); final = mean over members',
    'logit_sick': 'logsumexp(logits_disease / T) - logits_healthy / T',
    'decision': 'Healthy if score <= threshold; else top disease, or refer if the averaged logits/T still say Healthy',
    'thresholds_per_source': {str(a): LAM[a] for a in ALPHAS}, 'operating_point': A_MAIN,
    'gate': {'blur_min_laplacian_var_512px': BLUR_MIN, 'dark_below': 25, 'bright_above': 230, 'min_short_side_px': 150,
             'max_text_share': 0.30, 'cattle_bank': 'cattle_bank_fp16.npy (mnv4_m tokens)', 'cattle_max_mean_distance': T_CATTLE},
    'region_head': {'input': 'mean of mnv4_m tokens over both views and 36 positions', 'classes': list(REG_LR.classes_),
                    'scaler_mean': REG_SC.mean_.tolist(), 'scaler_scale': REG_SC.scale_.tolist(),
                    'coef': REG_LR.coef_.tolist(), 'intercept': REG_LR.intercept_.tolist()},
    'tips': TIP_TEXT, 'tip_rules': {'move_closer': 'animal box < 15% of photo or < 250 px', 'rotated': '>= 2 black corners',
                                    'region_*': 'added when the answer is Healthy or refer'},
    'split_fingerprints': FP}
json.dump(APPIN, open(f'{AIN}/app_inputs.json', 'w'), indent=1, default=float)
print('app inputs saved:', sorted(os.listdir(AIN)))
save_to_hf('app inputs'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 12: Final summary

# %% 12. Summary
fin = SUM[(SUM.protocol == MAIN) & (SUM.config == CHOSEN) & (SUM.alpha == A_MAIN)].set_index('test')
json.dump({'chosen_config': CHOSEN, 'chosen_in': '07c-C on dev images', 'operating_point': A_MAIN, 'splits': K,
           'threshold': 'per_source', 'duplicate_threshold': DUP_THR, 'noncattle_flagged': int(NC.sum()),
           'params_M': PARAMS_M, 'split_fingerprints': FP,
           'main_results_mean_sd': json.loads(fin.to_json(orient='index'))}, open(f'{OUT}/choice.json', 'w'), indent=1, default=float)
print(f'=== FINAL: {CHOSEN} | target miss {A_MAIN} | mean +- SD over {K} splits | recall = 1 - miss_rate ===')
print(table(fin.reset_index()))
save_to_hf('nb07c_D final')
print('ALL DONE in', elapsed(), ':', sorted(os.listdir(OUT)))
