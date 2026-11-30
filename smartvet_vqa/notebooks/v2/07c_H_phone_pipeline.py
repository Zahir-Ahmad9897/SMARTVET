# %% [markdown]
# # Notebook 07c-H: phone pipeline confirmed on 5 splits + phone pack v2 (the last 07c notebook)
# **Settings:** GPU T4, Internet ON, Kaggle Secret `HF_TOKEN`. Run with **Save Version -> Save & Run All (Commit)**. Results: HF `smartvet-sg-results/nb07c_H`.
#
# **Phone pipeline (NO OCR: text masking is only for cleaning the public training data):** photo -> long side <= 1024 -> SSDLite (320x320) finds the cow -> crop (+10%) -> model. Optional 3 views: crop + whole photo + centre zoom, combined by mean or max.
#
# **Why:** 07c-G (one split) found: text mask not needed, SSDLite as good as Faster R-CNN, 3 views lower the unseen-source miss. Differences were 1-3 photos, so this notebook repeats it on the **5 saved splits of 07c-D** (mean +- SD) before the app is built on it.
#
# **Compared (frozen model, each pipeline with its own threshold, calibration photos only):** current training cleaning (reference), phone 1 view, phone whole photo, phone 3 views mean, phone 3 views max. Protocols: MAIN and one source unseen.
# **Mode rule for the app (fixed before results):** target 3%: MAIN internal and external mean miss <= 3% and held in >= 4/5 splits, external healthy cleared >= 25%. Among those: lowest mean unseen-source miss; within 1 point -> fewer views.
#
# **Pack v2 (split 0, the deployed 07c-D heads):** classifier ONNX (07c-E) + SSDLite ONNX (exported here, time limit) + thresholds per mode + 48 check photos with expected box / score / decision per mode (computed with the ONNX files, i.e. what the phone must reproduce).
#
# **Time:** about 2 hours on GPU T4 (estimate; export steps run on CPU with time limits).

# %% [markdown]
# ## Cell 1: Setup

# %% 1. Setup
import os, sys, json, subprocess, time, glob, hashlib, shutil, zipfile
subprocess.run('pip install -q timm imagehash easyocr onnx onnxruntime', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], check=True)
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
subprocess.run(f'cd {ROOT} && python -m pytest -q tests', shell=True)
OUT = '/kaggle/working/results07c_H'; HF_DIR = 'nb07c_H'; PACK = f'{OUT}/phone_pack_v2'
os.makedirs(f'{PACK}/check_images', exist_ok=True)
K = 5
SEEDS = [42, 43, 44]
ALPHAS = [0.03, 0.05]
PACK_ALPHAS = [0.02, 0.03, 0.05, 0.075, 0.10]
A_MAIN = 0.03
NONCATTLE_P = 0.7
DUP_THR = 0.93
SIZE = 384
W_SIGN = 3.0
ENC = ['mnv4_m', 'mnv4_h_distill']
from huggingface_hub import HfApi, hf_hub_download
api = HfApi(token=os.environ['HF_TOKEN'])
HF_OUT = 'zahir9897/smartvet-sg-results'
def save_to_hf(msg, folder=OUT, ignore=('phone_pack_v2/*',)):
    for attempt in range(3):
        try:
            api.upload_folder(folder_path=folder, repo_id=HF_OUT, repo_type='model', path_in_repo=HF_DIR, commit_message=msg,
                              ignore_patterns=list(ignore)); print('saved to HF:', msg); return
        except Exception as e:
            print('HF upload failed, retrying:', e); time.sleep(30)
def hf_file(path): return hf_hub_download(HF_OUT, path, token=os.environ['HF_TOKEN'])
T0 = time.time()
def elapsed(): return f'{(time.time() - T0) / 60:.1f} min'

# %% [markdown]
# ## Cell 2: Data, labels and the 5 saved splits of 07c-D (fingerprints must match)

# %% 2. Data
import pandas as pd, numpy as np, torch
from sklearn.model_selection import StratifiedGroupKFold
from smartvet.config import load_pack, CLASSES
from smartvet.data.load import load_internal
from smartvet.data.external import load_external
from smartvet.data.dedup import find_groups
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
ext = load_external({}).sort_values('id').reset_index(drop=True)
both = find_groups(pd.concat([df.assign(split_orig=df.split), ext.assign(split_orig='external')], ignore_index=True))
seen = set(both[both.split_orig != 'external'].dup_group)
ext = both[(both.split_orig == 'external') & ~both.dup_group.isin(seen)].sort_values('id').reset_index(drop=True)
SPL = pd.read_csv(hf_file('nb07c_D/splits_external.csv'))
ext = ext.drop(columns=['dup_group']).merge(SPL, on='id', how='inner').rename(columns={'ext_group': 'dup_group'})
ext['split'] = 'external'
def fingerprint(ids): return hashlib.sha1('\n'.join(sorted(map(str, ids))).encode()).hexdigest()[:10]
FP = {f'internal_{s}': fingerprint(df.id[df.split == s]) for s in ['train', 'val_fit', 'val_cal', 'test']}
FP['external_all'] = fingerprint(ext.id)
for k in range(K):
    for s in ['ext_fit', 'ext_cal', 'ext_test']: FP[f'split_{k}:{s}'] = fingerprint(ext.id[ext[f'split_{k}'] == s])
FPD = json.load(open(hf_file('nb07c_D/split_fingerprints.json')))
bad = {k: (v, FPD.get(k)) for k, v in FP.items() if FPD.get(k) != v}
assert not bad, f'photos differ from 07c-D: {bad}'
print('fingerprints match 07c-D for all 5 splits (same photos)')
from smartvet.data.signs import silver_signs, sign_names
from smartvet.model.signs import evidence_mask
SN = sign_names(pack)
ALL = pd.concat([df, ext], ignore_index=True)
ALL['is_ext'] = (ALL.split == 'external').values
ALL['grp'] = np.where(ALL.is_ext, 'ext:' + ALL.source.astype(str), 'internal')
SRC = sorted(ALL.loc[ALL.is_ext, 'source'].astype(str).unique())
H = CLASSES.index('Healthy')
vb = pd.read_csv(hf_file('nb07c_B/chosen_decisions.csv')); vb = vb[vb.split == 'test']; vb.index = vb.id.astype(str)
VS, VDX = vb.vet_status, vb.label.where(vb.vet_status == 'confirmed', '')
it = (ALL.split == 'test').values; ids = ALL.id.astype(str)
ALL['vet_status'] = 'none'
ALL.loc[it, 'vet_status'] = ids[it].map(VS).fillna('not_reviewed').values
ALL['label'] = np.where(it & (ALL.vet_status == 'confirmed').values, ids.map(VDX).fillna('').values, ALL.disease)
y_all = ALL.label.map({c: i for i, c in enumerate(CLASSES)}).values
assert not pd.isna(y_all).any(), 'unknown label'
y_all = y_all.astype(int)
S_all = silver_signs(ALL, pack); S_all[ALL.is_ext.values] = -100
MASK = evidence_mask(pack, CLASSES)
Y_NAME, GROUPS, GRP = ALL.label.values, ALL.dup_group.values, ALL.grp.values
sick_all = y_all != H
INT_TEST_VET = np.where(it & (ALL.vet_status == 'confirmed').values)[0]
dev = 'cuda'
yt, St = torch.as_tensor(y_all, device=dev), torch.as_tensor(S_all, device=dev)
print('images:', len(ALL), '| sources:', SRC, '| internal vet-confirmed test:', len(INT_TEST_VET), '| elapsed', elapsed())

# %% [markdown]
# ## Cell 3: Training cleaning (unchanged, for training and the reference pipeline), non-cattle check, duplicate removal, 5 pools

# %% 3. Standard clean + pools
from smartvet.data.clean import clean_all, noncattle_prob
from smartvet.model.feats import TokenEncoder, extract_tokens, rotation_embeddings
META = clean_all(ALL.path.values, '/kaggle/working/images_clean')
ALL['path_orig'] = ALL.path.values
for c in META.columns: ALL[c] = META[c].values
ALL['path'] = ALL.path_clean
try:
    ALL['p_noncattle'] = noncattle_prob(ALL.path_orig.values)
except Exception as e:
    print('non-cattle check FAILED, nothing removed:', type(e).__name__); ALL['p_noncattle'] = 0.0
NC = (ALL.p_noncattle > NONCATTLE_P).values
if NC[(ALL.split == 'train').values].mean() > 0.10: NC[:] = False
teacher = TokenEncoder('dinov2_b', size=252)
EMB = rotation_embeddings(teacher, ALL.path.values, size=252)
E = EMB.to(dev).float(); E0 = E[:, 0]; N = len(E)
SIMn = np.empty((N, N), np.float32)
for i in range(0, N, 256): SIMn[i:i + 256] = torch.einsum('avd,nd->avn', E[i:i + 256], E0).amax(1).cpu().numpy()
SIMn = np.maximum(SIMn, SIMn.T); np.fill_diagonal(SIMn, -1)
teacher.cpu(); del E, E0, EMB, teacher; torch.cuda.empty_cache()
POOLS = ['train', 'val_fit', 'val_cal', 'ext_fit', 'ext_cal']
RANK = {'train': 0, 'ext_fit': 0, 'val_fit': 1, 'val_cal': 2, 'ext_cal': 2, 'test': 3, 'ext_test': 3}
def make_pos(k):
    s = ALL.split.values.astype(object).copy(); e = ALL.is_ext.values; s[e] = ALL[f'split_{k}'].values[e]
    P = {n: np.where(s == n)[0] for n in POOLS + ['test', 'ext_test']}
    for n in POOLS: P[n] = P[n][~NC[P[n]]]
    rk = pd.Series(s).map(RANK).values; alive = np.zeros(N, bool)
    for n in P: alive[P[n]] = True
    rem = np.zeros(N, bool)
    for r in [0, 1, 2]:
        c = np.where((rk == r) & alive)[0]; hi = np.where((rk > r) & alive)[0]
        if len(c) and len(hi): rem[c] = (SIMn[np.ix_(c, hi)] >= DUP_THR).any(1)
    for n in POOLS: P[n] = P[n][~rem[P[n]]]
    return P
POSK = {k: make_pos(k) for k in range(K)}
del SIMn
for k in range(K): print(f'split {k}:', {n: len(v) for n, v in POSK[k].items()})
print('elapsed', elapsed())

# %% [markdown]
# ## Cell 4: Tokens + heads for every split. Split 0 main heads = the DEPLOYED 07c-D heads (loaded, not retrained)

# %% 4. Heads
from smartvet.model.heads import TokenSignModel, train_heads, predict_heads
from tqdm.auto import tqdm
hyb = TokenEncoder('mnv4_h', proj_dim=768)
hyb.load_state_dict(torch.load(hf_file('nb07c_C/student_mnv4_h_distill.pt'), map_location='cpu'))
ENCODER_OBJ = {'mnv4_m': TokenEncoder('mnv4_m'), 'mnv4_h_distill': hyb}
TOK = {}
for n in ENC:
    TOK[n] = extract_tokens(ENCODER_OBJ[n], ALL.path.values, SIZE, desc=f'tokens {n}'); ENCODER_OBJ[n].cpu()
torch.cuda.empty_cache()
def make_fn(n):
    c, t = TOK[n].size(-1), TOK[n].size(2)
    return lambda: TokenSignModel(c, t, len(SN), MASK)
def tsets(k):
    P = POSK[k]; sf = ALL.source.astype(str).values[P['ext_fit']]
    T = {'int+ext': np.r_[P['train'], P['ext_fit']]}
    for s in SRC: T[f'int+ext_without_{s}'] = np.r_[P['train'], P['ext_fit'][sf != s]]
    return T
TSK = {k: tsets(k) for k in range(K)}
MODELS, PRED_STD = {}, {}
for n in ENC:
    X = TOK[n].to(dev)
    for k in tqdm(range(K), desc=f'heads {n}'):
        for tset in TSK[k]:
            for seed in SEEDS:
                if k == 0 and tset == 'int+ext':
                    m = make_fn(n)().to(dev)
                    m.load_state_dict(torch.load(hf_file(f'nb07c_D/app_inputs/head_{n}_s{seed}.pt'), map_location=dev))
                else:
                    m, _ = train_heads(make_fn(n), X, yt, St, TSK[k][tset], POSK[k]['val_fit'], H, w_sign=W_SIGN, seed=seed)
                PRED_STD[(k, tset, n, seed)] = predict_heads(m, X, np.arange(N)); MODELS[(k, tset, n, seed)] = m.cpu()
    del X; torch.cuda.empty_cache()
print('heads:', len(MODELS), '| elapsed', elapsed())

# %% [markdown]
# ## Cell 5: Phone pipeline views (no OCR) for all calibration and test photos of the 5 splits

# %% 5. Phone views
from PIL import Image
from smartvet.data.clean import PHONE, phone_load, det_input, phone_box, phone_views, _ssdlite
EV = np.unique(np.concatenate([np.r_[POSK[k]['val_cal'], POSK[k]['ext_cal'], POSK[k]['ext_test']] for k in range(K)] + [INT_TEST_VET]))
SSD, SSD_IDS = _ssdlite()
VDIR = '/kaggle/working/phone_views'; os.makedirs(VDIR, exist_ok=True)
VIEW_PATHS = {'cur': ALL.path.values[EV], 'P1': [], 'P2': [], 'P3': []}
BOX = []
for i, p in enumerate(tqdm(ALL.path_orig.values[EV], desc='phone pipeline')):
    a = phone_load(p, PHONE['max_side']); h, w = a.shape[:2]
    with torch.no_grad():
        d = SSD([torch.from_numpy(det_input(a, PHONE['det_px'])[0]).to(dev)])[0]
    b = phone_box(d['boxes'].cpu().numpy(), d['scores'].cpu().numpy(), d['labels'].cpu().numpy(), SSD_IDS, w, h,
                  PHONE['det_px'], PHONE['det_score'])
    BOX.append(b)
    for j, v in enumerate(phone_views(a, b, PHONE['zoom'])):
        f = f'{VDIR}/{i:05d}_P{j + 1}.png'; Image.fromarray(v).save(f); VIEW_PATHS[f'P{j + 1}'].append(f)
print('photos:', len(EV), '| SSDLite crop found:', round(np.mean([b is not None for b in BOX]), 3), '| elapsed', elapsed())
TOKV = {n: {v: extract_tokens(ENCODER_OBJ[n], ps, SIZE, desc=f'{n} {v}') for v, ps in VIEW_PATHS.items()} for n in ENC}
for n in ENC: ENCODER_OBJ[n].cpu()
torch.cuda.empty_cache()
PREDV = {}
for key, m in tqdm(MODELS.items(), desc='predict views'):
    m.to(dev)
    for v in VIEW_PATHS: PREDV[key + (v,)] = predict_heads(m, TOKV[key[2]][v].to(dev), np.arange(len(EV)))
    m.cpu()
print('elapsed', elapsed())

# %% [markdown]
# ## Cell 6: Safety per split, per pipeline (own threshold each), MAIN + unseen source

# %% 6. Safety
from smartvet.eval.safety import logit_sick, fit_temperature, RobustZ, crc_threshold_groups, decide, safety_report
def member_params(run, fit):
    T = fit_temperature(run['logits'][fit], y_all[fit]); hp = fit[y_all[fit] == H]
    za, zb = RobustZ(logit_sick(run['logits'][hp], H, T)), RobustZ(run['gate'][hp])
    return {'T': float(T), 'a_med': float(za.med), 'a_s': float(za.s), 'b_med': float(zb.med), 'b_s': float(zb.s)}
PRM = {key: member_params(r, POSK[key[0]]['val_fit']) for key, r in PRED_STD.items()}
pos = np.full(N, -1); pos[EV] = np.arange(len(EV))
def view_score(k, tset, v):
    Ss, Ls = [], []
    for n in ENC:
        for seed in SEEDS:
            r, p = PREDV[(k, tset, n, seed, v)], PRM[(k, tset, n, seed)]
            a = (logit_sick(r['logits'], H, p['T']) - p['a_med']) / p['a_s']
            Ss.append(np.maximum(a, (r['gate'] - p['b_med']) / p['b_s'])); Ls.append(r['logits'] / p['T'])
    return np.mean(Ss, 0), np.mean(Ls, 0)
PIPES = {'current: training cleaning (Faster R-CNN + OCR)': (['cur'], 'one'),
         'phone 1 view (SSDLite crop, no OCR)': (['P1'], 'one'),
         'phone whole photo (no crop, no OCR)': (['P2'], 'one'),
         'phone 3 views mean': (['P1', 'P2', 'P3'], 'mean'),
         'phone 3 views max': (['P1', 'P2', 'P3'], 'max')}
def combine(sc, rule):
    S = np.stack([a for a, _ in sc]); L = np.stack([b for _, b in sc])
    if rule == 'one': return S[0], L[0]
    if rule == 'mean': return S.mean(0), L.mean(0)
    j = S.argmax(0); return S.max(0), L[j, np.arange(S.shape[1])]
ROWS, LAMS0 = [], {}
for k in tqdm(range(K), desc='evaluation per split'):
    P = POSK[k]; sc_ = ALL.source.astype(str).values[P['ext_cal']]; st_ = ALL.source.astype(str).values[P['ext_test']]
    PROTO = {'MAIN': ('int+ext', SRC)}
    for s in SRC: PROTO[f'unseen_{s}'] = (f'int+ext_without_{s}', [x for x in SRC if x != s])
    for pname, (tset, srcs) in PROTO.items():
        cal = np.r_[P['val_cal'], P['ext_cal'][np.isin(sc_, srcs)]].astype(int); cs = cal[sick_all[cal]]
        if pname == 'MAIN':
            TESTS = {'internal_test_vet': INT_TEST_VET, 'ext_test_all': P['ext_test']}
            for s in SRC: TESTS[f'{s}|test'] = P['ext_test'][st_ == s]
        else:
            u = pname.replace('unseen_', ''); TESTS = {f'{u}|test (unseen)': P['ext_test'][st_ == u]}
        VS_ = {v: view_score(k, tset, v) for v in VIEW_PATHS}
        for pipe, (views, rule) in PIPES.items():
            S, L = combine([VS_[v] for v in views], rule)
            for a in sorted(set(ALPHAS + (PACK_ALPHAS if k == 0 and pname == 'MAIN' else []))):
                lam = crc_threshold_groups(S[pos[cs]], GRP[cs], a)
                if k == 0 and pname == 'MAIN': LAMS0[(pipe, a)] = float(lam)
                if a not in ALPHAS: continue
                d = decide(S, lam, L, CLASSES)
                for tname, tp in TESTS.items():
                    if len(tp): ROWS.append({'split': k, 'protocol': pname, 'pipeline': pipe, 'alpha': a, 'valid': bool(np.isfinite(lam)),
                                             'test': tname, **safety_report(Y_NAME[tp], d[pos[tp]], GROUPS[tp])})
SF = pd.DataFrame(ROWS); SF.to_csv(f'{OUT}/safety_per_split.csv', index=False)
save_to_hf('safety per split'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 7: Mean +- SD over 5 splits + the app mode (rule fixed in the header). Recall = 1 - miss_rate.

# %% 7. Results
MET = ['miss_rate', 'healthy_cleared', 'refer_rate', 'sick_right_disease']
G = SF.assign(held=lambda d: (d.miss_rate <= d.alpha).astype(int)).groupby(['protocol', 'pipeline', 'test', 'alpha'])
SUM = G[MET].agg(['mean', 'std']); SUM.columns = [f'{a}_{b}' for a, b in SUM.columns]
SUM['held'] = G.held.sum(); SUM = SUM.reset_index(); SUM.to_csv(f'{OUT}/summary_over_splits.csv', index=False)
def pm(d, c): return d[f'{c}_mean'].map('{:.3f}'.format) + ' +- ' + d[f'{c}_std'].map('{:.3f}'.format)
for a in ALPHAS:
    d = SUM[(SUM.protocol == 'MAIN') & (SUM.alpha == a) & SUM.test.isin(['internal_test_vet', 'ext_test_all'])].copy()
    t = d[['pipeline', 'test']].copy()
    for c in MET: t[c] = pm(d, c)
    t['held'] = d.held.astype(str) + f'/{K}'
    print(f'\n=== MAIN, target miss {a}, mean +- SD over {K} splits ===\n', t.to_string(index=False))
    u = SUM[SUM.protocol.str.startswith('unseen_') & (SUM.alpha == a)].copy()
    t = u[['pipeline', 'test']].copy(); t['miss_rate'] = pm(u, 'miss_rate'); t['held'] = u.held.astype(str) + f'/{K}'
    print(f'\n=== one source UNSEEN, target miss {a} ===\n', t.to_string(index=False))
a = A_MAIN
R = pd.DataFrame(index=list(PIPES))
def col(proto, test, c): return SUM[(SUM.protocol == proto) & (SUM.test == test) & (SUM.alpha == a)].set_index('pipeline')[c]
R['int_miss'] = col('MAIN', 'internal_test_vet', 'miss_rate_mean'); R['int_held'] = col('MAIN', 'internal_test_vet', 'held')
R['ext_miss'] = col('MAIN', 'ext_test_all', 'miss_rate_mean'); R['ext_held'] = col('MAIN', 'ext_test_all', 'held')
R['ext_cleared'] = col('MAIN', 'ext_test_all', 'healthy_cleared_mean')
R['unseen_miss'] = SUM[SUM.protocol.str.startswith('unseen_') & (SUM.alpha == a)].groupby('pipeline').miss_rate_mean.mean()
R['views'] = [len(PIPES[p][0]) for p in R.index]
R.to_csv(f'{OUT}/pipelines_at_3pct.csv'); print('\n', R.round(3).to_string())
ok = R[(R.int_miss <= a) & (R.ext_miss <= a) & (R.int_held >= 4) & (R.ext_held >= 4) & (R.ext_cleared >= 0.25) & R.index.str.startswith('phone')]
APP_MODE = None
if len(ok):
    near = ok[ok.unseen_miss <= ok.unseen_miss.min() + 0.01].sort_values('views'); APP_MODE = near.index[0]
print('\nAPP MODE (rule fixed in the header):', APP_MODE)
save_to_hf('results over splits'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 8: Pack v2: SSDLite ONNX (exported in a separate process with a time limit) + classifier ONNX + thresholds per mode

# %% 8. Export + pack
import onnxruntime as ort
from smartvet.device.export import _sub, run_onnx
from smartvet.model.data import transforms
def log(*x): print(f'[{elapsed()}]', *x, flush=True)
_DET = '''
import sys, torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights as W
out = sys.argv[1]
m = ssdlite320_mobilenet_v3_large(weights=W.COCO_V1).eval()
class D(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        o = s.m([x[0]])[0]; return o['boxes'], o['scores'], o['labels']
x = torch.rand(1, 3, 320, 320)
kw = dict(opset_version=17, input_names=['image'], output_names=['boxes', 'scores', 'labels'],
          dynamic_axes={'boxes': {0: 'n'}, 'scores': {0: 'n'}, 'labels': {0: 'n'}})
try: torch.onnx.export(D(m), (x,), out, dynamo=False, **kw)
except TypeError: torch.onnx.export(D(m), (x,), out, **kw)
'''
DET = f'{PACK}/ssdlite_fp32.onnx'
ok, msg = _sub(_DET, [DET], 900); ok = ok and os.path.exists(DET)
log('SSDLite ONNX export:', 'ok' if ok else f'FAILED {msg}')
CFG = json.load(open(hf_file('nb07c_E/app/config.json')))
CLS = {}
for n in ENC:
    CLS[n] = f'{PACK}/{n}_fp32.onnx'; shutil.copy(hf_file(f'nb07c_E/app/{n}_fp32.onnx'), CLS[n])
MODE_PIPE = {'single': 'phone 1 view (SSDLite crop, no OCR)', 'mv3_mean': 'phone 3 views mean', 'mv3_max': 'phone 3 views max'}
MEMBERS = [{'encoder': n, 'seed': s, **PRM[(0, 'int+ext', n, s)]} for n in ENC for s in SEEDS]
old = {(m['encoder'], m['seed']): m for m in CFG['members']}
log('member constants vs 07c-D (max abs diff):', max(abs(m[c] - old[(m['encoder'], m['seed'])][c]) for m in MEMBERS for c in ['T', 'a_med', 'a_s', 'b_med', 'b_s']))
# 48 check photos (split 0 test, 24 internal vet + 24 external), stored after step 1 (long side <= 1024) as lossless PNG
rng = np.random.default_rng(0)
CK = np.r_[rng.choice(INT_TEST_VET, 24, replace=False), rng.choice(POSK[0]['ext_test'], 24, replace=False)]
ARR = [phone_load(p, PHONE['max_side']) for p in ALL.path_orig.values[CK]]
for i, a_ in enumerate(ARR): Image.fromarray(a_).save(f'{PACK}/check_images/{i:03d}.png')
ARR = [np.array(Image.open(f'{PACK}/check_images/{i:03d}.png').convert('RGB')) for i in range(len(CK))]
tf = transforms(SIZE)
def onnx_pipeline(arrs):
    """What the phone must reproduce: ONNX detector -> box -> 3 views -> ONNX classifier -> score per mode."""
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    det = ort.InferenceSession(DET, so, providers=['CPUExecutionProvider'])
    boxes, X = [], []
    for a_ in arrs:
        h, w = a_.shape[:2]; bx, sc, lb = det.run(None, {'image': det_input(a_, PHONE['det_px'])})
        b = phone_box(bx, sc, lb, SSD_IDS, w, h, PHONE['det_px'], PHONE['det_score']); boxes.append(b)
        X += [tf(Image.fromarray(v)).numpy() for v in phone_views(a_, b, PHONE['zoom'])]
    X = np.stack(X).astype(np.float32); outs = {}
    for n in ENC:
        o, err = run_onnx(CLS[n], X, timeout=1800); assert o is not None, err; outs[n] = o
    Ss, Ls = [], []
    for m in MEMBERS:
        l, g = outs[m['encoder']]; j = CFG['member_output_index'][f"{m['encoder']}_s{m['seed']}"]
        a = (logit_sick(l[:, j], H, m['T']) - m['a_med']) / m['a_s']
        Ss.append(np.maximum(a, (g[:, j] - m['b_med']) / m['b_s'])); Ls.append(l[:, j] / m['T'])
    S = np.mean(Ss, 0).reshape(len(arrs), 3); L = np.mean(Ls, 0).reshape(len(arrs), 3, -1)
    sc = [(S[:, v], L[:, v]) for v in range(3)]
    res = {'single': combine(sc[:1], 'one'), 'mv3_mean': combine(sc, 'mean'), 'mv3_max': combine(sc, 'max')}
    return boxes, res
EXPECTED, CHECK = {}, {}
if ok:
    boxes, res = onnx_pipeline(ARR)
    # same photos through the PyTorch pipeline of cell 5 (tokens) -> agreement
    tb = []
    for a_ in ARR:
        h, w = a_.shape[:2]
        with torch.no_grad(): d = SSD([torch.from_numpy(det_input(a_, PHONE['det_px'])[0]).to(dev)])[0]
        tb.append(phone_box(d['boxes'].cpu().numpy(), d['scores'].cpu().numpy(), d['labels'].cpu().numpy(), SSD_IDS, w, h,
                            PHONE['det_px'], PHONE['det_score']))
    same_box = np.mean([(x is None and y is None) or (x is not None and y is not None and max(abs(np.subtract(x, y))) <= 2) for x, y in zip(boxes, tb)])
    q = pos[CK]
    for mode, pipe in MODE_PIPE.items():
        views, rule = PIPES[pipe]; St_, Lt_ = combine([view_score(0, 'int+ext', v) for v in views], rule)
        lam = LAMS0[(pipe, A_MAIN)]; S_, L_ = res[mode]
        d_onnx, d_torch = decide(S_, lam, L_, CLASSES), decide(St_[q], lam, Lt_[q], CLASSES)
        CHECK[mode] = {'same_decision_onnx_vs_pytorch': float((d_onnx == d_torch).mean()), 'max_score_diff': float(np.abs(S_ - St_[q]).max())}
        EXPECTED[mode] = {'score': S_.round(5).tolist(), 'decision': d_onnx.tolist()}
    CHECK['same_crop_box_onnx_vs_pytorch'] = float(same_box)
    EXPECTED['box'] = [list(map(int, b)) if b else None for b in boxes]
    log('python check (ONNX pipeline vs PyTorch pipeline on the 48 check photos):', json.dumps(CHECK))
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    dsess = ort.InferenceSession(DET, so, providers=['CPUExecutionProvider']); xx = det_input(ARR[0])
    for _ in range(3): dsess.run(None, {'image': xx})
    t0 = time.time()
    for _ in range(20): dsess.run(None, {'image': xx})
    CHECK['ssdlite_kaggle_cpu_ms'] = (time.time() - t0) / 20 * 1000
PCFG = {k: CFG[k] for k in ['classes', 'healthy_index', 'input_px', 'mean', 'std', 'member_output_index']}
PCFG.update({'members': MEMBERS, 'phone': PHONE, 'detector': {'file': 'ssdlite_fp32.onnx', 'coco_label_ids': SSD_IDS,
             'input': '1x3x320x320 float32 RGB in [0,1], plain bilinear resize of the whole photo (no aspect keeping)',
             'outputs': 'boxes (n,4) x0,y0,x1,y1 in 320 px, scores (n), labels (n) int64'} if ok else None,
             'classifier': {n: os.path.basename(CLS[n]) for n in ENC},
             'classifier_input': 'view -> resize short side to input_px (PIL bilinear) -> centre crop -> /255 -> (x-mean)/std, CHW',
             'modes': {m: {'pipeline': p, 'views': ['crop', 'whole', 'zoom'][:len(PIPES[p][0])], 'combine': PIPES[p][1],
                           'thresholds': {str(a): LAMS0[(p, a)] for a in PACK_ALPHAS}} for m, p in MODE_PIPE.items()},
             'app_mode': {v: k for k, v in MODE_PIPE.items()}.get(APP_MODE, 'single'), 'operating_point': A_MAIN,
             'decision': 'Healthy if score <= threshold; else top disease, or refer if averaged logits/T still say Healthy',
             'python_check': CHECK, 'split_fingerprints': FP, 'no_ocr': 'text masking is only for public training data'})
json.dump(PCFG, open(f'{PACK}/config.json', 'w'), indent=1, default=float)
json.dump(EXPECTED, open(f'{PACK}/expected.json', 'w'))
shutil.copy(f'{PACK}/config.json', f'{OUT}/phone_pack_v2_config.json')
ZIP = f'{OUT}/phone_pack_v2.zip'
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(glob.glob(f'{PACK}/**/*', recursive=True)):
        if os.path.isfile(f): z.write(f, os.path.relpath(f, PACK))
log('pack:', round(os.path.getsize(ZIP) / 2**20, 1), 'MB')
for attempt in range(3):
    try:
        api.upload_file(path_or_fileobj=ZIP, path_in_repo=f'{HF_DIR}/phone_pack_v2.zip', repo_id=HF_OUT, repo_type='model'); break
    except Exception as e:
        print('HF upload failed, retrying:', e); time.sleep(30)
save_to_hf('nb07c_H final', ignore=('phone_pack_v2/*', 'phone_pack_v2.zip'))
print('ALL DONE in', elapsed(), '| APP MODE:', APP_MODE, '| python check:', json.dumps(CHECK))
