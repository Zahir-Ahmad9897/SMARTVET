# %% [markdown]
# # Notebook 07c-G: how should the PHONE clean a farmer's photo? (+ several views per photo)
# **Settings:** GPU T4, Internet ON, Kaggle Secret `HF_TOKEN`, same data input as 07c-D. Run with **Save Version -> Save & Run All (Commit)**. Results: HF `smartvet-sg-results/nb07c_G`.
#
# **Why:** the model only saw photos cleaned by EasyOCR (text masked) + Faster R-CNN (crop to the cow). These are heavy for a phone. If the phone cleans differently, decisions (and misses) can change. Target from the user: **miss < 3%, up to 15 s per photo offline**.
#
# **What is compared (frozen model, same heads, split 0 of 07c-D):**
# - Crop: **A** Faster R-CNN (as in training), **B** SSDLite-MobileNetV3 (small), **C** no crop; each **with / without text mask**.
# - Several views per photo (spend the 15 s): current photo + whole photo (MV2), + centre zoom (MV3), + 4 corner tiles (MV7); combined by **max** (sick if any view looks sick) or **mean**.
# - Each pipeline gets its **own threshold** (calibrated on its own calibration photos, never test). Also "drop-in": the shipped threshold used unchanged.
# - Protocols: MAIN (all sources seen) and **unseen source** (one source left out of training and calibration) = the 13% miss problem.
#
# **Choice rule (fixed before results):** at target 3%: MAIN internal and external miss <= 3%, external healthy cleared >= 25%, estimated phone time <= 15 s. Among those: lowest mean unseen-source miss; within 1 point -> fewer seconds.
# **Honest limits:** one split only (pilot) -> the chosen pipeline must be confirmed over the 5 splits before any claim. Photo gate (retake) is OFF here so only the cleaning/views differ. Phone seconds are ESTIMATES: model time per view is MEASURED on the Redmi (0.98 s); cleaning steps = Kaggle CPU x measured phone/Kaggle ratio (5.7).
#
# **Time:** about 1-1.5 hours on GPU T4 (estimate).

# %% [markdown]
# ## Cell 1: Setup

# %% 1. Setup
import os, sys, json, subprocess, time, glob, hashlib
subprocess.run('pip install -q timm imagehash easyocr', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], check=True)
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
subprocess.run(f'cd {ROOT} && python -m pytest -q tests', shell=True)
OUT = '/kaggle/working/results07c_G'; HF_DIR = 'nb07c_G'
os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 43, 44]
ALPHAS = [0.03, 0.05]
A_MAIN = 0.03
NONCATTLE_P = 0.7
DUP_THR = 0.93
SIZE = 384
W_SIGN = 3.0
ENC = ['mnv4_m', 'mnv4_h_distill']               # frozen chosen pair (07c-C/D)
PHONE_MODEL_S = 0.978                            # MEASURED on Redmi 12C: one photo view, fp32 + XNNPACK (both encoders, 6 heads)
PHONE_PER_KAGGLE = 978 / 172                     # measured ratio phone / Kaggle CPU for the same ONNX model (07c-F) -> used ONLY to estimate cleaning steps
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
def hf_file(path): return hf_hub_download(HF_OUT, path, token=os.environ['HF_TOKEN'])
T0 = time.time()
def elapsed(): return f'{(time.time() - T0) / 60:.1f} min'

# %% [markdown]
# ## Cell 2: Data, labels and split 0 exactly as 07c-D (fingerprints must match)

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
for s in ['ext_fit', 'ext_cal', 'ext_test']: FP[f'split_0:{s}'] = fingerprint(ext.id[ext.split_0 == s])
FPD = json.load(open(hf_file('nb07c_D/split_fingerprints.json')))
bad = {k: (v, FPD.get(k)) for k, v in FP.items() if FPD.get(k) != v}
assert not bad, f'photos differ from 07c-D: {bad}'
print('fingerprints match 07c-D (same photos):', FP)
# labels (vet diagnosis = truth for the internal test set), as 07c-D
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
# ## Cell 3: Standard cleaning (= training pipeline), non-cattle check, duplicate removal for split 0 (as 07c-D)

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
s0 = ALL.split.values.astype(object).copy(); s0[ALL.is_ext.values] = ALL.split_0.values[ALL.is_ext.values]
P = {n: np.where(s0 == n)[0] for n in POOLS + ['test', 'ext_test']}
for n in POOLS: P[n] = P[n][~NC[P[n]]]
rk = pd.Series(s0).map(RANK).values; alive = np.zeros(N, bool)
for n in P: alive[P[n]] = True
rem = np.zeros(N, bool)
for r in [0, 1, 2]:
    c = np.where((rk == r) & alive)[0]; hi = np.where((rk > r) & alive)[0]
    if len(c) and len(hi): rem[c] = (SIMn[np.ix_(c, hi)] >= DUP_THR).any(1)
for n in POOLS: P[n] = P[n][~rem[P[n]]]
del SIMn
print('split 0 pools:', {n: len(v) for n, v in P.items()}, '| elapsed', elapsed())

# %% [markdown]
# ## Cell 4: Encoders, tokens of the standard images, heads (main + one-source-unseen training sets)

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
src_fit = ALL.source.astype(str).values[P['ext_fit']]
TSETS = {'int+ext': np.r_[P['train'], P['ext_fit']]}
for s in SRC: TSETS[f'int+ext_without_{s}'] = np.r_[P['train'], P['ext_fit'][src_fit != s]]
def make_fn(n):
    c, t = TOK[n].size(-1), TOK[n].size(2)
    return lambda: TokenSignModel(c, t, len(SN), MASK)
MODELS, PRED_STD = {}, {}
for n in ENC:
    X = TOK[n].to(dev)
    for tset in tqdm(TSETS, desc=f'heads {n}'):
        for seed in SEEDS:
            m, info = train_heads(make_fn(n), X, yt, St, TSETS[tset], P['val_fit'], H, w_sign=W_SIGN, seed=seed)
            PRED_STD[(tset, n, seed)] = predict_heads(m, X, np.arange(N)); MODELS[(tset, n, seed)] = m.cpu()
    del X; torch.cuda.empty_cache()
print('heads trained:', len(MODELS), '| elapsed', elapsed())

# %% [markdown]
# ## Cell 5: Phone cleaning versions (A/B/C x text mask) + extra views, only for calibration and test photos

# %% 5. Variants
from smartvet.data.clean import clean_variants, extra_views
EV = np.unique(np.r_[P['val_cal'], P['ext_cal'], INT_TEST_VET, P['ext_test']])
VAR = clean_variants(ALL.path_orig.values[EV], '/kaggle/working/variants')
VIEW_PATHS = {f'{c}_{t}': VAR[f'path_{c}_{t}'].values for c in 'ABC' for t in ['mask', 'nomask']}
VIEW_PATHS['A_mask'] = ALL.path.values[EV]                  # = clean_all output (the training pipeline itself)
ev_extra = [extra_views(p, f'/kaggle/working/variants/{i:05d}_X') for i, p in enumerate(ALL.path.values[EV])]
for j, name in enumerate(['zoom', 'tile_tl', 'tile_tr', 'tile_bl', 'tile_br']): VIEW_PATHS[name] = np.array([e[j] for e in ev_extra])
print('photos:', len(EV), '| cropped A/B (mask):', VAR.A_mask_cropped.mean().round(3), VAR.B_mask_cropped.mean().round(3),
      '| elapsed', elapsed())
TOKV = {n: {} for n in ENC}
for n in ENC:
    for v, paths in VIEW_PATHS.items():
        TOKV[n][v] = extract_tokens(ENCODER_OBJ[n], paths, SIZE, desc=f'{n} {v}')
    ENCODER_OBJ[n].cpu()
torch.cuda.empty_cache()
PREDV = {}
for (tset, n, seed), m in MODELS.items():
    m.to(dev)
    for v in VIEW_PATHS:
        PREDV[(tset, n, seed, v)] = predict_heads(m, TOKV[n][v].to(dev), np.arange(len(EV)))
    m.cpu()
print('variant predictions done | elapsed', elapsed())

# %% [markdown]
# ## Cell 6: Scores, thresholds per pipeline, safety on test (per protocol)

# %% 6. Safety
from smartvet.eval.safety import logit_sick, fit_temperature, RobustZ, crc_threshold_groups, decide, safety_report
def member_params(run, fit):
    T = fit_temperature(run['logits'][fit], y_all[fit]); hp = fit[y_all[fit] == H]
    za, zb = RobustZ(logit_sick(run['logits'][hp], H, T)), RobustZ(run['gate'][hp])
    return {'T': float(T), 'a_med': float(za.med), 'a_s': float(za.s), 'b_med': float(zb.med), 'b_s': float(zb.s)}
PRM = {k: member_params(r, P['val_fit']) for k, r in PRED_STD.items()}    # frozen per head (standard val_fit photos)
pos = np.full(N, -1); pos[EV] = np.arange(len(EV))
def view_score(tset, v):
    """Ensemble score + logits/T on the EV photos for one view (mean over 6 heads, as the app)."""
    Ss, Ls = [], []
    for n in ENC:
        for seed in SEEDS:
            r, p = PREDV[(tset, n, seed, v)], PRM[(tset, n, seed)]
            a = (logit_sick(r['logits'], H, p['T']) - p['a_med']) / p['a_s']
            Ss.append(np.maximum(a, (r['gate'] - p['b_med']) / p['b_s'])); Ls.append(r['logits'] / p['T'])
    return np.mean(Ss, 0), np.mean(Ls, 0)
PIPES = {'A: Faster R-CNN crop + text mask (current)': (['A_mask'], 'one'),
         'A: Faster R-CNN crop, no text mask': (['A_nomask'], 'one'),
         'B: SSDLite crop + text mask': (['B_mask'], 'one'),
         'B: SSDLite crop, no text mask': (['B_nomask'], 'one'),
         'C: no crop + text mask': (['C_mask'], 'one'),
         'C: no crop, no text mask': (['C_nomask'], 'one')}
MV = {'MV2': ['A_mask', 'C_mask'], 'MV3': ['A_mask', 'C_mask', 'zoom'],
      'MV7': ['A_mask', 'C_mask', 'zoom', 'tile_tl', 'tile_tr', 'tile_bl', 'tile_br']}
for k, v in MV.items():
    for rule in ['max', 'mean']: PIPES[f'{k} {rule} (current + {len(v) - 1} more views)'] = (v, rule)
def pipe_score(tset, views, rule):
    sc = [view_score(tset, v) for v in views]
    S = np.stack([a for a, _ in sc]); L = np.stack([b for _, b in sc])
    if rule == 'one': return S[0], L[0]
    if rule == 'mean': return S.mean(0), L.mean(0)
    j = S.argmax(0); return S.max(0), L[j, np.arange(S.shape[1])]
src_cal = ALL.source.astype(str).values[P['ext_cal']]
PROTO = {'MAIN': ('int+ext', SRC)}
for s in SRC: PROTO[f'unseen_{s}'] = (f'int+ext_without_{s}', [x for x in SRC if x != s])
ROWS = []
for pname, (tset, srcs) in PROTO.items():
    cal = np.r_[P['val_cal'], P['ext_cal'][np.isin(src_cal, srcs)]].astype(int)
    cs = cal[sick_all[cal]]
    if pname == 'MAIN':
        TESTS = {'internal_test_vet': INT_TEST_VET, 'ext_test_all': P['ext_test']}
        for s in SRC: TESTS[f'{s}|test'] = P['ext_test'][ALL.source.astype(str).values[P['ext_test']] == s]
    else:
        u = pname.replace('unseen_', ''); TESTS = {f'{u}|test (unseen)': P['ext_test'][ALL.source.astype(str).values[P['ext_test']] == u]}
    S0, L0 = pipe_score(tset, ['A_mask'], 'one')
    for pipe, (views, rule) in PIPES.items():
        S, L = pipe_score(tset, views, rule)
        for a in ALPHAS:
            lam_own = crc_threshold_groups(S[pos[cs]], GRP[cs], a)
            lam_cur = crc_threshold_groups(S0[pos[cs]], GRP[cs], a)
            d_cur = decide(S0, lam_cur, L0, CLASSES)
            for mode, lam in [('own threshold', lam_own), ('drop-in (current threshold)', lam_cur)]:
                if mode.startswith('drop') and (rule != 'one' or pname != 'MAIN'): continue
                d = decide(S, lam, L, CLASSES)
                for tname, tp in TESTS.items():
                    if not len(tp): continue
                    q = pos[tp]
                    ROWS.append({'protocol': pname, 'pipeline': pipe, 'views': len(views), 'alpha': a, 'threshold': mode,
                                 'valid': bool(np.isfinite(lam)), 'test': tname, 'same_decision_as_current': float((d[q] == d_cur[q]).mean()),
                                 **safety_report(Y_NAME[tp], d[q], GROUPS[tp])})
SF = pd.DataFrame(ROWS); SF.to_csv(f'{OUT}/safety_variants_split0.csv', index=False)
save_to_hf('safety per pipeline'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 7: Seconds per photo: phone model time (measured) + cleaning steps (Kaggle CPU measured x phone/Kaggle ratio = ESTIMATE)

# %% 7. Time
import cv2, easyocr
from PIL import Image
from smartvet.data.clean import _detector, _ssdlite
from smartvet.model.data import transforms
torch.set_num_threads(4)
cpu = torch.device('cpu')
smp = ALL.path_orig.values[EV[:12]]
def tm(f, reps):
    f(); t0 = time.time()
    for _ in range(reps): f()
    return (time.time() - t0) / reps
ims = []
for p in smp:
    im = Image.open(p).convert('RGB'); s = min(1.0, 1024 / max(im.size))
    ims.append(np.array(im.resize((round(im.size[0] * s), round(im.size[1] * s))) if s < 1 else im))
rdr = easyocr.Reader(['en'], gpu=False, verbose=False)
fr, _ = _detector(); fr.to(cpu); sd, _ = _ssdlite(); sd.to(cpu)
def per_photo(f): return float(np.mean([tm(lambda a=a: f(a), 1) for a in ims[:6]]))
with torch.no_grad():
    SEC = {'ocr_text_mask': per_photo(lambda a: rdr.readtext(a[:, :, ::-1].copy(), canvas_size=1280)),
           'crop_A_frcnn': per_photo(lambda a: fr([torch.from_numpy(a).permute(2, 0, 1).float().div(255)])),
           'crop_B_ssdlite': per_photo(lambda a: sd([torch.from_numpy(a).permute(2, 0, 1).float().div(255)]))}
    x = transforms(SIZE)(Image.fromarray(ims[0])).unsqueeze(0)
    for n in ENC: ENCODER_OBJ[n].to(cpu).eval()
    SEC['model_one_view_torch'] = tm(lambda: [ENCODER_OBJ[n](torch.cat([x, torch.flip(x, dims=[3])])) for n in ENC], 5)   # reference only
SIZE_MB = {'crop_A_frcnn': sum(p.numel() for p in fr.parameters()) * 4 / 2**20,
           'crop_B_ssdlite': sum(p.numel() for p in sd.parameters()) * 4 / 2**20}
print('Kaggle CPU seconds per photo (measured, 4 threads):', {k: round(v, 3) for k, v in SEC.items()})
print('detector size MB (fp32):', {k: round(v, 1) for k, v in SIZE_MB.items()}, '| EasyOCR models are about 90 MB on disk (not measured here)')
def clean_s(pipe):                                  # Kaggle CPU seconds of the cleaning steps
    crop = pipe.split(':')[0] if ':' in pipe else 'A'
    s = {'A': SEC['crop_A_frcnn'], 'B': SEC['crop_B_ssdlite'], 'C': 0}[crop[0]]
    return s + (0 if 'no text mask' in pipe else SEC['ocr_text_mask'])
TIME = pd.DataFrame([{'pipeline': p, 'views': len(PIPES[p][0]), 'kaggle_cpu_clean_s': clean_s(p),
                      'phone_s_ESTIMATE': PHONE_MODEL_S * len(PIPES[p][0]) + clean_s(p) * PHONE_PER_KAGGLE} for p in PIPES])
print('phone estimate = measured model time per view x views + Kaggle cleaning time x', round(PHONE_PER_KAGGLE, 2))
TIME.to_csv(f'{OUT}/time_per_pipeline.csv', index=False)
print(TIME.round(2).to_string(index=False))

# %% [markdown]
# ## Cell 8: Results + pilot choice (rule fixed in the header). Recall = 1 - miss_rate.

# %% 8. Results
own = SF[SF.threshold == 'own threshold']
def g(proto, test, a, col):
    d = own[(own.protocol == proto) & (own.test == test) & (own.alpha == a)].set_index('pipeline')[col]; return d
R = pd.DataFrame(index=list(PIPES))
for a in ALPHAS:
    R[f'int_miss@{a}'] = g('MAIN', 'internal_test_vet', a, 'miss_rate')
    R[f'ext_miss@{a}'] = g('MAIN', 'ext_test_all', a, 'miss_rate')
    R[f'ext_miss_hi@{a}'] = g('MAIN', 'ext_test_all', a, 'miss_hi')
    R[f'ext_cleared@{a}'] = g('MAIN', 'ext_test_all', a, 'healthy_cleared')
    R[f'ext_refer@{a}'] = g('MAIN', 'ext_test_all', a, 'refer_rate')
    un = own[own.protocol.str.startswith('unseen_') & (own.alpha == a)]
    R[f'unseen_miss_mean@{a}'] = un.groupby('pipeline').miss_rate.mean()
    for s in SRC: R[f'unseen_{s}@{a}'] = un[un.protocol == f'unseen_{s}'].set_index('pipeline').miss_rate
R['same_as_current_ext'] = g('MAIN', 'ext_test_all', A_MAIN, 'same_decision_as_current')
R['phone_s_ESTIMATE'] = TIME.set_index('pipeline').phone_s_ESTIMATE
R.to_csv(f'{OUT}/summary_pipelines.csv')
a = A_MAIN
print(f'=== target miss {a}, own threshold per pipeline, split 0 (pilot) ===')
print(R[[f'int_miss@{a}', f'ext_miss@{a}', f'ext_miss_hi@{a}', f'ext_cleared@{a}', f'ext_refer@{a}', f'unseen_miss_mean@{a}']
        + [f'unseen_{s}@{a}' for s in SRC] + ['same_as_current_ext', 'phone_s_ESTIMATE']].round(3).to_string())
dr = SF[(SF.threshold != 'own threshold') & (SF.alpha == a) & (SF.test.isin(['internal_test_vet', 'ext_test_all']))]
print('\n=== drop-in: current threshold used with another cleaning (what happens if the phone cleans differently) ===')
print(dr.pivot_table(index='pipeline', columns='test', values=['miss_rate', 'same_decision_as_current']).round(3).to_string())
ok = R[(R[f'int_miss@{a}'] <= a) & (R[f'ext_miss@{a}'] <= a) & (R[f'ext_cleared@{a}'] >= 0.25) & (R.phone_s_ESTIMATE <= 15)]
if len(ok):
    best = ok[f'unseen_miss_mean@{a}'].min()
    near = ok[ok[f'unseen_miss_mean@{a}'] <= best + 0.01].sort_values('phone_s_ESTIMATE')
    CHOICE = near.index[0]
else:
    CHOICE = None
print('\nPILOT CHOICE (one split; confirm over 5 splits before any claim):', CHOICE)
if CHOICE: print(R.loc[CHOICE].round(3).to_string())
json.dump({'pilot_choice': CHOICE, 'rule': 'MAIN int+ext miss <= 3%, ext cleared >= 25%, phone estimate <= 15 s; then lowest mean unseen miss (+1 pt -> faster)',
           'kaggle_cpu_seconds': SEC, 'phone_per_kaggle_ratio': PHONE_PER_KAGGLE, 'detector_MB': SIZE_MB,
           'fingerprints': FP, 'n_photos_eval': int(len(EV))}, open(f'{OUT}/choice.json', 'w'), indent=1, default=float)
save_to_hf('nb07c_G final')
print('ALL DONE in', elapsed(), ':', sorted(os.listdir(OUT)))
