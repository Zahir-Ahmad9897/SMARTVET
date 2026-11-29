# %% [markdown]
# # Notebook 07c-C: final encoder (leak-free data, one stronger candidate, photo tips, app package)
# **Settings:** GPU T4, Internet ON, Kaggle Secret `HF_TOKEN`. No extra input needed (vet labels are read from the 07c-B results on HF). Run with **Save Version -> Save & Run All (Commit)**; every cell saves to Hugging Face (`smartvet-sg-results/nb07c_C`).
#
# **Scope:** FMD, LSD, Healthy only.
#
# **What changed after 07c-B**
# 1. **Rotation-aware duplicate removal:** rotated / mirrored / re-cropped copies of a test or calibration image are removed from training (DINOv2-B embeddings at 12 rotations + mirror). Test sets stay fixed (vet labels intact).
# 2. **Non-cattle removal only when sure** (CLIP P(not cattle) > 0.7, was 0.5).
# 3. **One stronger small candidate:** MobileNetV4-Hybrid-M (11.1M) distilled from DINOv2-B, and partial fine-tuning (last 25% of weights) of the distilled MobileNetV4-M. A candidate replaces the 07c-B ensemble only if it clears **5+ points** more healthy dev images at the same miss target.
# 4. **Headline target miss = 5%** (fixed before seeing results). DINOv2 is no longer trained as a candidate (it only serves as the distillation teacher and the duplicate finder).
# 5. **Photo tips:** move closer, rotated photo, and which body part to photograph next (a body photo cannot rule out FMD).
# 6. **App package:** ONNX models (fp32 + INT8) with flip-TTA inside, thresholds, score constants, cattle bank, region head, tip texts; ONNX decisions checked against the notebook.
#
# **Honesty:** vet labels are anchored (the vet saw the AI answer); signs are silver; the miss-rate promise holds only for photo sources like the calibration photos; Kaggle CPU speed is not a phone result. All choices use dev images only, never a test image.
#
# **Time:** about 1.5 hours (estimate: cleaning ~15 min, hybrid distillation ~20 min, fine-tuning ~20 min).

# %% [markdown]
# ## Cell 1: Setup

# %% 1. Setup
import os, sys, json, subprocess, time, glob, re
subprocess.run('pip install -q timm imagehash easyocr onnx onnxruntime onnxscript', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], check=True)
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
subprocess.run(f'cd {ROOT} && python -m pytest -q tests', shell=True)
OUT = '/kaggle/working/results07c_C'; APP = f'{OUT}/app'
os.makedirs(APP, exist_ok=True); os.makedirs(f'{OUT}/heads', exist_ok=True)
SEEDS = [42, 43, 44]
ALPHAS = [0.03, 0.05, 0.075, 0.10, 0.15, 0.20]   # 0.01 / 0.02 are impossible with this many calibration images (07c-B)
A_MAIN = 0.05                                     # headline target miss rate, fixed before any result
NONCATTLE_P = 0.7
DUP_SIM = [0.90, 0.93, 0.95, 0.97]                # first value that removes <= 15% of training is used
GAIN = 0.05                                       # a candidate must clear this much more healthy dev images
SIZE = 384
W_SIGN = 3.0
DISTILL_EPOCHS = 25
FT_EPOCHS = 10

from huggingface_hub import HfApi, hf_hub_download
api = HfApi(token=os.environ['HF_TOKEN'])
HF_OUT = 'zahir9897/smartvet-sg-results'
def save_to_hf(msg):
    for attempt in range(3):
        try:
            api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo='nb07c_C', commit_message=msg)
            print('saved to HF:', msg); return
        except Exception as e:
            print('HF upload failed, retrying:', e); time.sleep(30)
T0 = time.time()
def elapsed(): return f'{(time.time() - T0) / 60:.1f} min'

# %% [markdown]
# ## Cell 2: Internal data (same splits as 07c-A/B)

# %% 2. Internal data
import pandas as pd, numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from smartvet.config import load_pack, CLASSES
from smartvet.data.load import load_internal
pack = load_pack('cattle')
df = load_internal()
sp = pd.read_csv(hf_hub_download('zahir9897/smartvet-cnn-baselines', 'results/splits.csv', token=os.environ['HF_TOKEN']))
sp = sp[['id', 'split_clean', 'region', 'view', 'group_id']].rename(columns={'split_clean': 'split'})
df = df.drop(columns=['region']).merge(sp, on='id', how='inner').reset_index(drop=True)
df['dup_group'] = 'g' + df.group_id.astype(str)
va = df[df.split == 'val']
_, cal = next(StratifiedGroupKFold(2, shuffle=True, random_state=0).split(va, va.disease, va.dup_group))
df.loc[va.index, 'split'] = 'val_fit'
df.loc[va.index[cal], 'split'] = 'val_cal'
assert df.groupby('dup_group').split.nunique().max() == 1, 'duplicate group crosses splits'
print(df.groupby(['split', 'disease']).size().unstack())

# %% [markdown]
# ## Cell 3: External data, split by duplicate groups: 1/4 training (ext_fit), 1/4 threshold (ext_cal), 1/2 test (ext_test)

# %% 3. External data
from smartvet.data.external import load_external
from smartvet.data.dedup import find_groups
ext = load_external({})
both = find_groups(pd.concat([df.assign(split_orig=df.split), ext.assign(split_orig='external')], ignore_index=True))
seen = set(both[both.split_orig != 'external'].dup_group)
ext = both[(both.split_orig == 'external') & ~both.dup_group.isin(seen)].reset_index(drop=True)
ext['split'] = 'ext_test'
folds = list(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(
    ext, ext.source.astype(str) + '|' + ext.disease.astype(str), ext.dup_group))
ext.loc[folds[0][1], 'split'] = 'ext_fit'
ext.loc[folds[1][1], 'split'] = 'ext_cal'
assert ext.groupby('dup_group').split.nunique().max() == 1, 'external duplicate group crosses splits'
print(ext.groupby(['source', 'split', 'disease']).size().unstack(fill_value=0))

# %% [markdown]
# ## Cell 4: Labels. Vet diagnosis = truth for the internal test set (read from the 07c-B results on HF)

# %% 4. Labels
import torch
from smartvet.data.signs import silver_signs, sign_names
from smartvet.model.signs import evidence_mask
from smartvet.data.clean import region_group
SN = sign_names(pack)
ALL = pd.concat([df, ext], ignore_index=True)
ALL['is_ext'] = ALL.split.str.startswith('ext')
ALL['grp'] = np.where(ALL.is_ext, 'ext:' + ALL.source.astype(str), 'internal')
SRC = sorted(ALL.loc[ALL.is_ext, 'source'].astype(str).unique())
H = CLASSES.index('Healthy')
try:
    vb = pd.read_csv(hf_hub_download(HF_OUT, 'nb07c_B/chosen_decisions.csv', token=os.environ['HF_TOKEN']))
    vb = vb[vb.split == 'test']; vb.index = vb.id.astype(str)
    VS, VDX = vb.vet_status, vb.label.where(vb.vet_status == 'confirmed', '')
    print('vet labels: from nb07c_B/chosen_decisions.csv')
except Exception as e:                            # fallback: a FILLED vet sheet attached as Kaggle input
    print('07c-B results not readable (', type(e).__name__, ') -> looking for a filled vet sheet on Kaggle input')
    cand = [p for p in sorted(glob.glob('/kaggle/input/**/*.csv', recursive=True))
            if 'vet_action' in pd.read_csv(p, nrows=1).columns]
    assert cand, 'no vet labels: run 07c-B first, or attach the filled vet_sheet.csv (with vet_action column)'
    vet = pd.read_csv(cand[0]).fillna(''); vet.index = vet.image.astype(str).str.replace(r'\.jpg$', '', regex=True)
    dx = vet.vet_diagnosis.astype(str).str.strip()
    VS = pd.Series(np.where(vet.vet_action.astype(str).str.strip().eq('rejected') | dx.eq(''), 'rejected',
                            np.where(dx.isin(CLASSES), 'confirmed', 'unclear')), index=vet.index)
    VDX = dx.where(VS == 'confirmed', '')
it = (ALL.split == 'test').values
ids = ALL.id.astype(str)
ALL['vet_status'] = 'none'
ALL.loc[it, 'vet_status'] = ids[it].map(VS).fillna('not_reviewed').values
vdx = ids.map(VDX).fillna('').values
ALL['label'] = np.where(it & (ALL.vet_status == 'confirmed').values, vdx, ALL.disease)
print('vet status (internal test):', ALL.vet_status[it].value_counts().to_dict())
reg_txt = ALL['region'].fillna('') if 'region' in ALL else pd.Series('', index=ALL.index)
ALL['region_true'] = [region_group(i if e else r) for i, r, e in zip(ALL.id.astype(str), reg_txt, ALL.is_ext)]
print('body part (from region text / file path):', ALL.groupby('grp').region_true.value_counts().unstack(fill_value=0).to_dict('index'))

y_all = ALL.label.map({c: i for i, c in enumerate(CLASSES)}).values
assert not pd.isna(y_all).any(), 'unknown label'
y_all = y_all.astype(int)
S_all = silver_signs(ALL, pack)
S_all[ALL.is_ext.values] = -100
MASK = evidence_mask(pack, CLASSES)
POS = {s: np.where(ALL.split == s)[0] for s in ['train', 'val_fit', 'val_cal', 'test', 'ext_fit', 'ext_cal', 'ext_test']}
TESTS = {'internal_test_vet': np.where(it & (ALL.vet_status == 'confirmed').values)[0], 'ext_test_all': POS['ext_test']}
for s in SRC:
    TESTS[f'{s}|test_half'] = POS['ext_test'][ALL.source.values[POS['ext_test']] == s]
VETSETS = {k: np.where(it & (ALL.vet_status == k).values)[0] for k in ['confirmed', 'unclear', 'rejected']}
Y_NAME, GROUPS, GRP = ALL.label.values, ALL.dup_group.values, ALL.grp.values
sick_all = y_all != H
POOLS = ['train', 'val_fit', 'val_cal', 'ext_fit', 'ext_cal']
print({k: len(v) for k, v in TESTS.items()}, '| vet sets:', {k: len(v) for k, v in VETSETS.items()})
dev = 'cuda'
yt, St = torch.as_tensor(y_all, device=dev), torch.as_tensor(S_all, device=dev)

# %% [markdown]
# ## Cell 4b: Cattle-only input + non-cattle removal (only when CLIP is sure: P > 0.7)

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
flag = (ALL.p_noncattle > NONCATTLE_P).values
DROP_NC = flag & ALL.split.isin(POOLS).values
if flag[POS['train']].mean() > 0.10:
    print('WARNING: >10% of train flagged -> check unreliable, nothing removed'); DROP_NC[:] = False
for s in POOLS: POS[s] = POS[s][~DROP_NC[POS[s]]]
print('non-cattle removed from training/calibration:', int(DROP_NC.sum()), '|',
      pd.crosstab(ALL.split[DROP_NC], ALL.label[DROP_NC]).to_dict() if DROP_NC.any() else '')
print('photo-quality fields: black corners >= 2:', int((ALL.black_corners >= 2).sum()),
      '| animal box found:', int(ALL.animal_box.sum()), 'of', len(ALL))

def contact_sheet(paths, titles, out, cols=8, cell=160):
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * cell, max(1, rows) * (cell + 14)), 'white'); d = ImageDraw.Draw(sheet)
    for i, (p, t) in enumerate(zip(paths, titles)):
        im = Image.open(p).convert('RGB'); im.thumbnail((cell, cell))
        x, y = (i % cols) * cell, (i // cols) * (cell + 14)
        sheet.paste(im, (x, y)); d.text((x + 2, y + cell), t, fill='black')
    sheet.save(out, quality=90); return sheet
nc = ALL[DROP_NC].sort_values('p_noncattle', ascending=False).head(32)
if len(nc): contact_sheet(nc.path_orig.values, [f'{l} {p:.2f}' for l, p in zip(nc.label, nc.p_noncattle)], f'{OUT}/noncattle_removed.jpg')
print('elapsed', elapsed())

# %% [markdown]
# ## Cell 4c: Rotation-aware duplicate removal (test sets fixed; copies are removed from the lower-priority split)
# Priority: test > calibration (val_cal, ext_cal) > val_fit > training. An image is removed if it looks like a (rotated / mirrored / re-cropped) copy of an image in a higher-priority split. **Look at `duplicates_removed.jpg`**: pairs side by side; if they are NOT copies, tell me.

# %% 4c. Duplicates
from smartvet.model.feats import TokenEncoder, extract_tokens, distill, rotation_embeddings, finetune
teacher = TokenEncoder('dinov2_b', size=252)
EMB = rotation_embeddings(teacher, ALL.path.values, size=252)
E = EMB.to(dev).float(); E0 = E[:, 0]; N = len(E)
SIM = torch.empty(N, N)
for i in range(0, N, 256):
    SIM[i:i + 256] = torch.einsum('avd,nd->avn', E[i:i + 256], E0).amax(1).cpu()
SIM = torch.maximum(SIM, SIM.T); SIM.fill_diagonal_(-1); SIMn = SIM.numpy()
del E, E0, EMB; torch.cuda.empty_cache()
RANK = {'train': 0, 'ext_fit': 0, 'val_fit': 1, 'val_cal': 2, 'ext_cal': 2, 'test': 3, 'ext_test': 3}
rk = ALL.split.map(RANK).values
alive = np.zeros(N, bool)
for s in POOLS + ['test', 'ext_test']: alive[POS[s]] = True
tst = np.where(rk == 3)[0]; pool = np.where((rk < 3) & alive)[0]
nn = SIMn[np.ix_(tst, pool)].max(1)
print('share of TEST images with a training/calibration look-alike above similarity t (before removal):')
for t in [0.85, 0.90, 0.93, 0.95, 0.97]:
    print(f'  t={t}: internal test {np.mean(nn[ALL.split.values[tst] == "test"] >= t):.3f} | '
          f'external test {np.mean(nn[ALL.split.values[tst] == "ext_test"] >= t):.3f}')
def removal(thr):
    rem = np.zeros(N, bool)
    for r in [0, 1, 2]:
        c = np.where((rk == r) & alive)[0]; hi = np.where((rk > r) & alive)[0]
        if len(c) and len(hi): rem[c] = (SIMn[np.ix_(c, hi)] >= thr).any(1)
    return rem
for thr in DUP_SIM:
    DUP = removal(thr)
    if DUP[POS['train']].mean() <= 0.15: break
    print(f'  threshold {thr} would remove {DUP[POS["train"]].mean():.1%} of training -> trying a stricter one')
DUP_THR = thr
print(f'duplicate threshold {DUP_THR}: removed', pd.crosstab(ALL.split[DUP], ALL.label[DUP]).to_dict() if DUP.any() else 'none')
# pairs for the visual check: removed images closest to the threshold, and the closest NOT removed
pairs = []
for i in np.where(DUP)[0]:
    hi = np.where((rk > rk[i]) & alive)[0]; j = hi[SIMn[i, hi].argmax()]; pairs.append((SIMn[i, j], i, j))
pairs = sorted(pairs)[:16]
near = sorted([(nn[k], tst[k], pool[SIMn[tst[k], pool].argmax()]) for k in range(len(tst)) if nn[k] < DUP_THR],
              reverse=True)[:8]
lab_conflict = int(sum(ALL.label.values[i] != ALL.label.values[j] for _, i, j in pairs))
pp, tt = [], []
for s_, i, j in pairs + near:
    pp += [ALL.path.values[i], ALL.path.values[j]]
    tt += [f'{ALL.split.values[i]} {ALL.label.values[i]} {s_:.2f}', f'{ALL.split.values[j]} {ALL.label.values[j]}']
if pp: display(contact_sheet(pp, tt, f'{OUT}/duplicates_removed.jpg'))
print('first 16 pairs = removed (closest to threshold); last 8 pairs = most similar NOT removed | label conflicts in shown removed pairs:', lab_conflict)
for s in POOLS: POS[s] = POS[s][~DUP[POS[s]]]
ALL['dup_removed'] = DUP
print('after cleaning:', {s: len(POS[s]) for s in POOLS})
del SIM, SIMn
save_to_hf('clean + duplicates'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 5: Encoders: distilled MobileNetV4-M (from 07c-A) and the new candidate MobileNetV4-Hybrid-M distilled from DINOv2-B

# %% 5. Encoders
STU_STATE = torch.load(hf_hub_download(HF_OUT, 'nb07c_A_clean/student_mnv4_m_distill.pt', token=os.environ['HF_TOKEN']),
                       map_location='cpu')
student = TokenEncoder('mnv4_m', proj_dim=teacher.dim); student.load_state_dict(STU_STATE)
hyb = TokenEncoder('mnv4_h', proj_dim=teacher.dim)
try:
    hyb.load_state_dict(torch.load(hf_hub_download(HF_OUT, 'nb07c_C/student_mnv4_h_distill.pt',
                                                   token=os.environ['HF_TOKEN']), map_location='cpu'))
    print('hybrid student loaded from HF (no retraining)')
except Exception as e:
    print('distilling hybrid student:', type(e).__name__)
    hyb, hist = distill(hyb, teacher, ALL.path.values[POS['train']], size_s=SIZE, size_t=252, epochs=DISTILL_EPOCHS)
    torch.save(hyb.state_dict(), f'{OUT}/student_mnv4_h_distill.pt')
    json.dump({'loss_per_epoch': hist, 'images': int(len(POS['train']))}, open(f'{OUT}/distill_hybrid_log.json', 'w'))
    save_to_hf('hybrid student')
teacher.cpu(); del teacher; torch.cuda.empty_cache()
print('elapsed', elapsed())

# %% [markdown]
# ## Cell 6: Cache tokens (original + flipped view)

# %% 6. Tokens
from tqdm.auto import tqdm
ENC = ['mnv4_m', 'mnv4_m_distill', 'mnv4_h_distill']
ENCODER_OBJ = {'mnv4_m': TokenEncoder('mnv4_m'), 'mnv4_m_distill': student, 'mnv4_h_distill': hyb}
TOK = {}
for name in ENC:
    TOK[name] = extract_tokens(ENCODER_OBJ[name], ALL.path.values, SIZE, desc=f'tokens {name}')
    ENCODER_OBJ[name].cpu(); print(name, tuple(TOK[name].shape), '| elapsed', elapsed())
torch.cuda.empty_cache()
PARAMS_M = {n: round(sum(p.numel() for p in ENCODER_OBJ[n].parameters()) / 1e6, 2) for n in ENC}
print('encoder params (M):', PARAMS_M)

# %% [markdown]
# ## Cell 7: "Take a new photo" gate + body-part head (for the photo tips). Same gate for every candidate (plain MobileNetV4-M tokens)

# %% 7. Gate + body part
from smartvet.model.heads import patch_bank, normality_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
X = TOK['mnv4_m'].to(dev)
CATTLE_BANK = patch_bank(X[POS['train']], n_keep=5000)                     # shipped with the app (small)
cattle = normality_score(X, CATTLE_BANK, reduce='mean')
T_CATTLE = float(np.quantile(cattle[POS['val_fit']], 0.98))
BLUR_MIN = float(np.quantile(ALL.blur.values[POS['train']], 0.02))
GATE = gate_rules(ALL, blur_min=BLUR_MIN)
GATE[(GATE == '') & (cattle > T_CATTLE)] = 'does not look like cattle'
FEAT = X.float().mean((1, 2)).cpu().numpy(); del X; torch.cuda.empty_cache()
rtr = np.r_[POS['train'], POS['ext_fit']]; rtr = rtr[ALL.region_true.values[rtr] != '']
REG_SC = StandardScaler().fit(FEAT[rtr])
REG_LR = LogisticRegression(max_iter=3000, C=0.5, class_weight='balanced').fit(REG_SC.transform(FEAT[rtr]), ALL.region_true.values[rtr])
ALL['region_pred'] = REG_LR.predict(REG_SC.transform(FEAT))
for t in ['internal_test_vet', 'ext_test_all']:
    p = TESTS[t]; p = p[ALL.region_true.values[p] != '']
    print(f'body-part accuracy {t}: {np.mean(ALL.region_pred.values[p] == ALL.region_true.values[p]):.3f} (n={len(p)})')
    print(pd.crosstab(ALL.region_true.values[p], ALL.region_pred.values[p]))
GV = [{'set': k, 'n': len(p), 'retake_rate': float((GATE[p] != '').mean()) if len(p) else np.nan,
       **pd.Series(GATE[p]).replace('', 'accepted').value_counts().to_dict()}
      for k, p in {**{'vet_' + a: b for a, b in VETSETS.items()}, 'ext_test_all': POS['ext_test']}.items()]
GVT = pd.DataFrame(GV).fillna(0); GVT.to_csv(f'{OUT}/gate_vs_vet.csv', index=False)
print(GVT.round(3).to_string(index=False))

# %% [markdown]
# ## Cell 8: Heads on frozen tokens (3 encoders x training sets x 3 seeds)

# %% 8. Heads
from smartvet.model.heads import TokenSignModel, train_heads, predict_heads
from smartvet.eval.stats import macro_f1
def make_fn(name):
    c, t = (TOK[name].size(-1), TOK[name].size(2)) if name in TOK else (768, 36)
    return lambda: TokenSignModel(c, t, len(SN), MASK)
src_fit = ALL.source.astype(str).values[POS['ext_fit']]
TRAINSETS = {'int+ext': np.r_[POS['train'], POS['ext_fit']]}
for s in SRC: TRAINSETS[f'int+ext_without_{s}'] = np.r_[POS['train'], POS['ext_fit'][src_fit != s]]
print({k: len(v) for k, v in TRAINSETS.items()})
RUN, LOG, HEAD_STATE = {}, [], {}
for name, tset, seed in tqdm([(n, t, s) for n in ENC for t in TRAINSETS for s in SEEDS], desc='head runs'):
    X = TOK[name].to(dev)
    m, info = train_heads(make_fn(name), X, yt, St, TRAINSETS[tset], POS['val_fit'], H, w_sign=W_SIGN, seed=seed)
    RUN[(tset, name, seed)] = predict_heads(m, X, np.arange(len(ALL)))
    if tset == 'int+ext':
        HEAD_STATE[(name, seed)] = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        torch.save(HEAD_STATE[(name, seed)], f'{OUT}/heads/head_{name}_s{seed}.pt')
    LOG.append({'encoder': name, 'trainset': tset, 'seed': seed, **info}); del X
print(pd.DataFrame(LOG).groupby(['encoder', 'trainset']).val_f1.agg(['mean', 'std']).round(4).to_string())
print('elapsed', elapsed())

# %% [markdown]
# ## Cell 8b: Partial fine-tuning of the distilled MobileNetV4-M (last 25% of weights + head, image augmentation), 3 seeds

# %% 8b. Fine-tune
FT_ENC, FT_HEAD = {}, {}
for seed in SEEDS:
    enc = TokenEncoder('mnv4_m', proj_dim=768); enc.load_state_dict(STU_STATE)
    enc, head, info = finetune(enc, make_fn('mnv4_m_distill')(), ALL.path.values, y_all, S_all, TRAINSETS['int+ext'],
                               POS['val_fit'], H, size=SIZE, epochs=FT_EPOCHS, w_sign=W_SIGN, seed=seed)
    tok = extract_tokens(enc, ALL.path.values, SIZE, desc=f'tokens fine-tuned s{seed}').to(dev)
    RUN[('int+ext', 'mnv4_m_distill_ft', seed)] = predict_heads(head, tok, np.arange(len(ALL)))
    FT_ENC[seed], FT_HEAD[seed] = enc.cpu(), head.cpu()
    LOG.append({'encoder': 'mnv4_m_distill_ft', 'trainset': 'int+ext', 'seed': seed, **info})
    del tok; torch.cuda.empty_cache(); print('elapsed', elapsed())
PARAMS_M['mnv4_m_distill_ft'] = round(3 * PARAMS_M['mnv4_m_distill'], 2)     # one fine-tuned encoder per seed
pd.DataFrame(LOG).to_csv(f'{OUT}/train_log.csv', index=False)
save_to_hf('heads + fine-tuning')

# %% [markdown]
# ## Cell 9: Safety evaluation + choice on DEV images only
# Score = max of the two checks (A signs, B gate), robust-scaled on healthy val_fit images, averaged over ensemble members. Threshold per source (the miss target must hold inside every calibration source). Protocol 3 = main; protocol 4 = one source fully unseen (frozen encoders only).

# %% 9. Safety
from smartvet.eval.safety import (logit_sick, fit_temperature, RobustZ, crc_threshold, crc_threshold_groups, decide,
                                  safety_report)
FIT = POS['val_fit']
def member_params(run):
    T = fit_temperature(run['logits'][FIT], y_all[FIT]); hp = FIT[y_all[FIT] == H]
    za, zb = RobustZ(logit_sick(run['logits'][hp], H, T)), RobustZ(run['gate'][hp])
    return {'T': float(T), 'a_med': float(za.med), 'a_s': float(za.s), 'b_med': float(zb.med), 'b_s': float(zb.s)}
def member_score(logits, gate, p):
    a = (logit_sick(logits, H, p['T']) - p['a_med']) / p['a_s']
    return np.maximum(a, (gate - p['b_med']) / p['b_s']), logits / p['T']
def ensemble(runs):
    ms = [member_score(r['logits'], r['gate'], member_params(r)) for r in runs]
    return np.mean([a for a, _ in ms], 0), np.mean([b for _, b in ms], 0)
def threshold(S, cal_pos, a, mode='per_source'):
    cs = cal_pos[sick_all[cal_pos]]
    return crc_threshold_groups(S[cs], GRP[cs], a) if mode == 'per_source' else crc_threshold(S[cs], a)
def decisions(S, L, lam):
    dec = decide(S, lam, L, CLASSES); dec[GATE != ''] = 'retake'; return dec
def evaluate(S, L, cal_pos, tags, tests):
    cs, ch = cal_pos[sick_all[cal_pos]], cal_pos[~sick_all[cal_pos]]
    rows = []
    for mode in ['per_source', 'pooled']:
        for a in ALPHAS:
            lam = threshold(S, cal_pos, a, mode); dec = decisions(S, L, lam)
            base = {**tags, 'cal': mode, 'alpha': a, 'valid': bool(np.isfinite(lam)), 'n_cal_sick': len(cs),
                    'n_cal_sick_smallest_source': int(pd.Series(GRP[cs]).value_counts().min()) if len(cs) else 0,
                    'dev_healthy_cleared': float((dec[ch] == 'Healthy').mean()) if len(ch) else np.nan}
            for tname, tp in tests.items():
                if len(tp): rows.append({**base, 'test': tname, 'plain_macro_f1': macro_f1(y_all[tp], L[tp].argmax(1)),
                                         **safety_report(Y_NAME[tp], dec[tp], GROUPS[tp])})
    return rows
ENS = {'mnv4_m+mnv4_m_distill': ['mnv4_m', 'mnv4_m_distill'],                 # 07c-B choice = baseline
       'mnv4_m+mnv4_h_distill': ['mnv4_m', 'mnv4_h_distill'],
       'mnv4_m+mnv4_m_distill+mnv4_h_distill': ['mnv4_m', 'mnv4_m_distill', 'mnv4_h_distill'],
       'mnv4_m+mnv4_m_distill_ft': ['mnv4_m', 'mnv4_m_distill_ft']}
BASE = 'mnv4_m+mnv4_m_distill'
CONFIGS = [dict(label=n, names=[n], kind='single_encoder') for n in ENC + ['mnv4_m_distill_ft']]
CONFIGS += [dict(label=k, names=v, kind='ensemble') for k, v in ENS.items()]
CFG = {c['label']: c for c in CONFIGS}
src_cal = ALL.source.astype(str).values[POS['ext_cal']]
MAIN = '3_train+calibrate_on_external'
PROTO = {MAIN: ('int+ext', SRC)}
for s in SRC: PROTO[f'4_unseen_source_{s}'] = (f'int+ext_without_{s}', [x for x in SRC if x != s])
def scores_for(pname, c):
    tset, srcs = PROTO[pname]
    keys = [(tset, n, s) for n in c['names'] for s in SEEDS]
    if any(k not in RUN for k in keys): return None
    cal = np.r_[POS['val_cal'], POS['ext_cal'][np.isin(src_cal, srcs)]].astype(int)
    S, L = ensemble([RUN[k] for k in keys]); return S, L, cal
ROWS = []
for pname in PROTO:
    for c in CONFIGS:
        r = scores_for(pname, c)
        if r is None: continue
        ROWS += evaluate(r[0], r[1], r[2], {'protocol': pname, 'config': c['label'], 'kind': c['kind'],
                                            'params_M': sum(PARAMS_M[n] for n in c['names'])}, TESTS)
SF = pd.DataFrame(ROWS); SF.to_csv(f'{OUT}/safety_all.csv', index=False)
sel = SF[(SF.protocol == MAIN) & (SF.cal == 'per_source') & (SF.alpha == A_MAIN) & (SF.test == 'ext_test_all')][
    ['config', 'kind', 'params_M', 'dev_healthy_cleared', 'valid']].sort_values('dev_healthy_cleared', ascending=False)
base_dev = float(sel[sel.config == BASE].dev_healthy_cleared.iloc[0])
better = sel[(sel.kind == 'ensemble') & sel.valid & (sel.dev_healthy_cleared - base_dev > GAIN)]
CHOSEN = better.config.iloc[0] if len(better) else BASE
print(f'DEV choice table (no test image), target miss {A_MAIN}, baseline {BASE} = {base_dev:.3f}, needed gain > {GAIN}:')
print(sel.round(3).to_string(index=False))
print('CHOSEN:', CHOSEN, '(baseline kept)' if CHOSEN == BASE else '(candidate beat the baseline)')
save_to_hf('safety evaluation'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 10: Results on the TEST halves + photo tips
# Recall = 1 - miss_rate (sick cows NOT called Healthy). Read it with refer, retake and healthy cleared.

# %% 10. Results
show = ['miss_rate', 'miss_lo', 'miss_hi', 'refer_rate', 'retake_rate', 'healthy_cleared', 'sick_right_disease',
        'plain_macro_f1', 'valid']
ps = SF.cal == 'per_source'
for a in [A_MAIN, 0.03]:
    print(f'\n=== {CHOSEN} | target miss {a} | per-source threshold ===')
    print(SF[ps & (SF.alpha == a) & (SF.config == CHOSEN)].set_index(['protocol', 'test'])[show].round(3).to_string())
print(f'\n=== all configs, main protocol, target {A_MAIN} (test halves) ===')
print(SF[ps & (SF.alpha == A_MAIN) & (SF.protocol == MAIN) & SF.test.isin(['internal_test_vet', 'ext_test_all'])]
      .set_index(['config', 'test'])[['params_M'] + show[:-2]].round(3).to_string())
CUR = SF[ps & (SF.config == CHOSEN) & (SF.protocol == MAIN) & SF.test.isin(['internal_test_vet', 'ext_test_all'])]
CUR[['test', 'alpha', 'valid'] + show[:-2]].to_csv(f'{OUT}/tradeoff_curve.csv', index=False)
print('\n=== trade-off curve (chosen) ===')
print(CUR.set_index(['test', 'alpha'])[['miss_rate', 'refer_rate', 'retake_rate', 'healthy_cleared', 'valid']].round(3).to_string())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4.5))
for (t, d), col in zip(CUR[CUR.valid].groupby('test'), ['black', 'darkorange']):
    ax.plot(d.miss_rate * 100, d.healthy_cleared * 100, marker='o', color=col, label=t)
    for _, r in d.iterrows(): ax.annotate(f'{r.alpha:g}', (r.miss_rate * 100, r.healthy_cleared * 100), fontsize=7,
                                          xytext=(3, 3), textcoords='offset points')
ax.set_xlabel('sick cows called Healthy (%)'); ax.set_ylabel('healthy cows cleared (%)')
ax.set_title(f'Trade-off, {CHOSEN} (labels = target miss rate)', fontsize=9); ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(f'{OUT}/tradeoff_curve.png', dpi=150); display(fig); plt.close(fig)

S, L, cal = scores_for(MAIN, CFG[CHOSEN])
LAM = {a: float(threshold(S, cal, a)) for a in ALPHAS}
dec = decisions(S, L, LAM[A_MAIN])
TIPS = photo_tips(ALL, ALL.region_pred.values, dec)
reasons = np.where(GATE != '', GATE, '')
TT = []
for k, p in {**{'vet_' + a: b for a, b in VETSETS.items()}, 'ext_test_all': POS['ext_test']}.items():
    keys = pd.Series([x for t in TIPS[p] for x in t.split('|') if x]).value_counts().to_dict()
    TT.append({'set': k, 'n': len(p), **pd.Series(dec[p]).value_counts().to_dict(), **{'tip:' + a: b for a, b in keys.items()}})
TTB = pd.DataFrame(TT).fillna(0); TTB.to_csv(f'{OUT}/decisions_and_tips.csv', index=False)
print('\n=== decisions + photo tips of the chosen system (counts) ===\n', TTB.to_string(index=False))
tp = np.r_[TESTS['internal_test_vet'], TESTS['ext_test_all']]
miss = tp[(dec[tp] == 'Healthy') & sick_all[tp]]
print('\nmissed sick cows (test halves):', len(miss), '| disease x body part shown:')
if len(miss): print(pd.crosstab(Y_NAME[miss], ALL.region_pred.values[miss]))
pd.DataFrame({'id': ALL.id, 'split': ALL.split, 'source': ALL.source, 'label': ALL.label, 'vet_status': ALL.vet_status,
              'sick_score': S, 'decision': dec, 'retake_reason': reasons, 'tips': TIPS,
              'region_pred': ALL.region_pred}).to_csv(f'{OUT}/chosen_decisions.csv', index=False)
save_to_hf('main results'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 11: App package (ONNX fp32 + INT8 with flip-TTA inside, thresholds, score constants, tips) + check that ONNX gives the same decisions
# Kaggle CPU latency is a reference only, NOT a phone measurement. The app must also run the same cleaning (text masking + animal crop); EasyOCR and Faster R-CNN are not phone models, so the phone version of that step is still to be built and tested.

# %% 11. App package
from smartvet.model.data import transforms
from smartvet.device.export import quantise_int8, cpu_latency
class AppModel(torch.nn.Module):
    """image (B,3,S,S), ImageNet-normalised -> class_logits (B,H,3), gate (B,H), tokens (B,2,36,C); flip-TTA inside."""
    def __init__(self, enc, heads): super().__init__(); self.enc, self.heads = enc, torch.nn.ModuleList(heads)
    def forward(self, x):
        t = torch.stack([self.enc(x), self.enc(torch.flip(x, dims=[3]))], 1)
        L, G = [], []
        for h in self.heads:
            o0, o1 = h(t[:, 0]), h(t[:, 1])
            L.append((o0['class_logits'] + o1['class_logits']) / 2); G.append((o0['gate_logit'] + o1['gate_logit']) / 2)
        return torch.stack(L, 1), torch.stack(G, 1), t
def export(model, path):
    kw = dict(opset_version=17, input_names=['image'], output_names=['class_logits', 'gate', 'tokens'],
              dynamic_axes={k: {0: 'b'} for k in ['image', 'class_logits', 'gate', 'tokens']})
    x = torch.randn(1, 3, SIZE, SIZE)
    try: torch.onnx.export(model, x, path, dynamo=False, **kw)
    except TypeError: torch.onnx.export(model, x, path, **kw)
    return path
PARTS = []                                            # (file key, encoder, heads, member keys)
for n in CFG[CHOSEN]['names']:
    if n == 'mnv4_m_distill_ft':
        for s in SEEDS: PARTS.append((f'{n}_s{s}', FT_ENC[s], [FT_HEAD[s]], [(n, s)]))
    else:
        hs = []
        for s in SEEDS:
            h = make_fn(n)(); h.load_state_dict(HEAD_STATE[(n, s)]); hs.append(h)
        PARTS.append((n, ENCODER_OBJ[n], hs, [(n, s) for s in SEEDS]))
RUNNER = ("import sys, numpy as np, onnxruntime as ort\n"
          "s = ort.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider']); x = np.load(sys.argv[2]); o = [[], []]\n"
          "for i in range(0, len(x), 8):\n    r = s.run(['class_logits', 'gate'], {'image': x[i:i + 8]}); o[0].append(r[0]); o[1].append(r[1])\n"
          "np.savez(sys.argv[3], L=np.concatenate(o[0]), G=np.concatenate(o[1]))\n")
def onnx_outputs(path, timeout=900):
    try:
        r = subprocess.run([sys.executable, '-c', RUNNER, path, '/tmp/xb.npy', '/tmp/ob.npz'], capture_output=True,
                           text=True, timeout=timeout)
        if r.returncode: return None, r.stderr[-300:]
        z = np.load('/tmp/ob.npz'); return (z['L'], z['G']), ''
    except subprocess.TimeoutExpired:
        return None, f'timed out after {timeout}s'
rng = np.random.default_rng(0)
AG = np.r_[rng.choice(TESTS['internal_test_vet'], 48, replace=False), rng.choice(POS['ext_test'], 48, replace=False)]
tf = transforms(SIZE)
np.save('/tmp/xb.npy', torch.stack([tf(Image.open(p).convert('RGB')) for p in ALL.path.values[AG]]).numpy())
dec_nb = decide(S[AG], LAM[A_MAIN], L[AG], CLASSES)
MEMBERS, HW, OUTS = [], {}, {'fp32': {}, 'int8': {}}
for key, enc, hs, mk in PARTS:
    for h_i, (n, s) in enumerate(mk):
        MEMBERS.append({'file': key, 'head_index': h_i, 'encoder': n, 'seed': s, **member_params(RUN[('int+ext', n, s)])})
    try:
        fp = export(AppModel(enc.float().cpu().eval(), [h.cpu().eval() for h in hs]).eval(), f'{APP}/{key}_fp32.onnx')
        q8 = quantise_int8(fp, f'{APP}/{key}_int8.onnx')
        HW[key] = {'params_M': round(sum(p.numel() for p in enc.parameters()) / 1e6, 2), 'heads': len(hs),
                   'onnx_fp32_MB': round(os.path.getsize(fp) / 2 ** 20, 1), 'onnx_int8_MB': round(os.path.getsize(q8) / 2 ** 20, 1),
                   'kaggle_cpu_fp32': cpu_latency(fp, size=SIZE, timeout=240), 'kaggle_cpu_int8': cpu_latency(q8, size=SIZE, timeout=240)}
        for kind, path in [('fp32', fp), ('int8', q8)]:
            OUTS[kind][key], err = onnx_outputs(path)
            if err: HW[key][f'{kind}_run_error'] = err
    except Exception as e:
        HW[key] = {'error': f'{type(e).__name__}: {str(e)[:300]}'}
    print(key, {k: v for k, v in HW[key].items() if not k.startswith('kaggle')}, '| elapsed', elapsed())
AGREE = {}
for kind in ['fp32', 'int8']:
    if any(OUTS[kind].get(m['file']) is None for m in MEMBERS): AGREE[kind] = 'could not run'; continue
    ms = [member_score(OUTS[kind][m['file']][0][:, m['head_index']], OUTS[kind][m['file']][1][:, m['head_index']], m)
          for m in MEMBERS]
    So, Lo = np.mean([a for a, _ in ms], 0), np.mean([b for _, b in ms], 0)
    AGREE[kind] = {'n_images': len(AG), 'same_decision': float((decide(So, LAM[A_MAIN], Lo, CLASSES) == dec_nb).mean()),
                   'max_score_diff': float(np.abs(So - S[AG]).max())}
print('ONNX vs notebook decisions:', AGREE)
np.save(f'{APP}/cattle_bank_fp16.npy', CATTLE_BANK.cpu().numpy().astype(np.float16))
APPCFG = {
    'classes': CLASSES, 'healthy_index': H, 'input_px': SIZE, 'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225],
    'preprocess': 'clean (mask text, crop to animal) -> resize short side to input_px -> centre crop -> normalise',
    'files': {k: {'fp32': f'{k}_fp32.onnx', 'int8': f'{k}_int8.onnx'} for k, _, _, _ in PARTS},
    'members': MEMBERS,
    'score': 'per member: max((logit_sick(class_logits, T) - a_med) / a_s, (gate - b_med) / b_s); final = mean over members',
    'logit_sick': 'logsumexp(logits_disease / T) - logits_healthy / T',
    'decision': 'Healthy if score <= threshold; else top disease, or refer if the averaged logits/T still say Healthy',
    'thresholds_per_source': {str(a): LAM[a] for a in ALPHAS}, 'headline_target_miss': A_MAIN,
    'gate': {'blur_min_laplacian_var_512px': BLUR_MIN, 'dark_below': 25, 'bright_above': 230, 'min_short_side_px': 150,
             'max_text_share': 0.30, 'cattle_bank': 'cattle_bank_fp16.npy (mnv4_m tokens)', 'cattle_max_mean_distance': T_CATTLE},
    'region_head': {'input': 'mean of mnv4_m tokens over both views and 36 positions', 'classes': list(REG_LR.classes_),
                    'scaler_mean': REG_SC.mean_.tolist(), 'scaler_scale': REG_SC.scale_.tolist(),
                    'coef': REG_LR.coef_.tolist(), 'intercept': REG_LR.intercept_.tolist()},
    'tips': TIP_TEXT, 'tip_rules': {'move_closer': 'animal box < 15% of photo or < 250 px', 'rotated': '>= 2 black corners',
                                    'region_*': 'added when the answer is Healthy or refer'},
    'onnx_check': AGREE, 'chosen_config': CHOSEN}
json.dump(APPCFG, open(f'{APP}/config.json', 'w'), indent=1, default=float)
json.dump(HW, open(f'{OUT}/hardware_reference.json', 'w'), indent=1, default=str)
print(json.dumps(HW, indent=1, default=str)[:3000])
save_to_hf('app package'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 12: Final summary

# %% 12. Summary
best = SF[ps & (SF.alpha == A_MAIN) & (SF.config == CHOSEN) & (SF.protocol == MAIN)].set_index('test')[show[:-1]].round(4)
json.dump({'chosen_config': CHOSEN, 'baseline': BASE, 'gain_needed': GAIN, 'target_miss': A_MAIN,
           'threshold': 'per_source', 'chosen_on': 'dev images only (val_cal + ext_cal), never a test image',
           'duplicate_threshold': DUP_THR, 'duplicates_removed': int(DUP.sum()), 'noncattle_removed': int(DROP_NC.sum()),
           'params_M': PARAMS_M, 'onnx_check': AGREE,
           'main_results': json.loads(best.to_json(orient='index'))}, open(f'{OUT}/choice.json', 'w'), indent=1, default=float)
print(f'=== FINAL: {CHOSEN} | target miss {A_MAIN} | recall = 1 - miss_rate ===\n', best.to_string())
save_to_hf('nb07c_C final')
print('ALL DONE in', elapsed(), ':', sorted(os.listdir(OUT)))
