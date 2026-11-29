# %% [markdown]
# # Notebook 07c-B: best honest trade-off (vet labels, shift-aware calibration, ensembles)
# **Settings:** GPU T4, Internet ON, Kaggle Secret `HF_TOKEN`. **Add Input:** your dataset with `vet_sheet.csv` (any name). Run with **Save & Run All (Commit)**; every cell saves to Hugging Face (`smartvet-sg-results/nb07c_B`).
#
# **Goal:** the best honest pair *(sick cows called Healthy, healthy cows cleared)*, on photos the model has never seen.
#
# **What changed after 07c-A**
# 1. **Vet labels** are the truth for the internal test set (199 confirmed). The 6 rejected and 19 unsure/other images are used to check the "take a new photo" gate.
# 2. **Non-cattle images** (medicine packets, book pages) are found with an offline CLIP check and removed from training and calibration. A contact sheet is saved so you can look at them.
# 3. **External data is split by duplicate groups:** 1/4 joins training, 1/4 sets the threshold, 1/2 is the test half. No test-half image is used for anything else.
# 4. **Threshold per photo source:** the miss-rate target must hold inside every known source, not only on average.
# 5. **Ensembles:** 3 seeds per encoder, and plain + distilled MobileNetV4 together.
# 6. Checks **A (signs) + B (gate)** only. Normality (C) and MoE are dropped (07c-A showed no gain).
# 7. **Unseen-source test:** train and calibrate without one source, test on it.
# 8. **Leave-one-disease-out** fixed: targets with too few calibration images are skipped, n is printed.
#
# **Honesty:** vet labels are anchored (the vet saw the AI answer). Signs are still silver. The miss-rate promise holds only for photos like the calibration photos; the unseen-source rows show what happens otherwise. Choices use dev images only (val + external calibration quarter), never a test image.
#
# **Time:** about 25-35 minutes (estimate; the distilled student is loaded from HF, not retrained).

# %% [markdown]
# ## Cell 1: Setup

# %% 1. Setup
import os, sys, json, subprocess, time, glob
subprocess.run('pip install -q timm imagehash easyocr', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], check=True)
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
subprocess.run(f'cd {ROOT} && python -m pytest -q tests', shell=True)
OUT = '/kaggle/working/results07c_B'
os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 43, 44]
ALPHAS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]   # target miss rates (the trade-off curve)
A_MAIN = 0.03                                                 # headline target, fixed before seeing any result
ENC = {'mnv4_m': 384, 'mnv4_m_distill': 384, 'dinov2_s': 252, 'dinov2_b': 252}
W_SIGN = {'mnv4_m': 3.0, 'mnv4_m_distill': 3.0, 'dinov2_s': 3.0, 'dinov2_b': 1.0}   # best on val_fit in 07c-A
PHONE = ['mnv4_m', 'mnv4_m_distill']                          # encoders small enough for the phone target

from huggingface_hub import HfApi, hf_hub_download
api = HfApi(token=os.environ['HF_TOKEN'])
HF_OUT = 'zahir9897/smartvet-sg-results'
def save_to_hf(msg):
    for attempt in range(3):
        try:
            api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo='nb07c_B', commit_message=msg)
            print('saved to HF:', msg); return
        except Exception as e:
            print('HF upload failed, retrying:', e); time.sleep(30)
T0 = time.time()
def elapsed(): return f'{(time.time() - T0) / 60:.1f} min'

# %% [markdown]
# ## Cell 2: Internal data (same splits as 07c-A: val_fit for early stopping and scaling, val_cal for the threshold)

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
# ## Cell 4: Labels. Vet diagnosis = truth for the internal test set
# Only the vet DIAGNOSIS is used. The vet sheet's sign and quality columns were prefilled by the review tool, so they are not gold.

# %% 4. Labels + vet sheet
import torch
from smartvet.data.signs import silver_signs, sign_names
from smartvet.model.signs import evidence_mask
SN = sign_names(pack)
ALL = pd.concat([df, ext], ignore_index=True)
ALL['is_ext'] = ALL.split.str.startswith('ext')
ALL['grp'] = np.where(ALL.is_ext, 'ext:' + ALL.source.astype(str), 'internal')
SRC = sorted(ALL.loc[ALL.is_ext, 'source'].astype(str).unique())
H = CLASSES.index('Healthy')

cand = ['/kaggle/input/datasets/zahirahmad1111/vet-sheet/vet_sheet.csv'] + sorted(glob.glob('/kaggle/input/**/vet_sheet.csv', recursive=True))
cand = [p for p in dict.fromkeys(cand) if os.path.exists(p) and   # only the FILLED sheet (blank vet_pack copy has no vet_action)
        {'vet_action', 'vet_diagnosis'} <= set(pd.read_csv(p, nrows=1).columns)]
if not cand:
    try: cand = [hf_hub_download(HF_OUT, 'vet/vet_sheet.csv', token=os.environ['HF_TOKEN'])]
    except Exception: pass
assert cand, 'vet_sheet.csv not found. Kaggle: Add Input -> Upload -> choose vet_sheet.csv, then run again.'
vet = pd.read_csv(cand[0]).fillna('')
vet['id'] = vet.image.astype(str).str.replace(r'\.jpg$', '', regex=True)
vet = vet.drop_duplicates('id').set_index('id')
dx = vet.vet_diagnosis.astype(str).str.strip()
vet['status'] = np.where(vet.vet_action.astype(str).str.strip().eq('rejected') | dx.eq(''), 'rejected',
                         np.where(dx.isin(CLASSES), 'confirmed', 'unclear'))
it = (ALL.split == 'test').values
ids = ALL.id.astype(str)
ALL['vet_status'], ALL['vet_dx'] = 'none', ''
ALL.loc[it, 'vet_status'] = ids[it].map(vet.status).fillna('not_reviewed').values
ALL.loc[it, 'vet_dx'] = ids[it].map(dx).fillna('').values
ALL['label'] = np.where(ALL.vet_status == 'confirmed', ALL.vet_dx, ALL.disease)      # vet truth where confirmed
print('vet sheet:', cand[0], '| rows', len(vet))
print('internal test, dataset label (rows) vs vet (columns):')
print(pd.crosstab(ALL.disease[it], np.where(ALL.vet_status[it] == 'confirmed', ALL.vet_dx[it], ALL.vet_status[it])))

y_all = ALL.label.map({c: i for i, c in enumerate(CLASSES)}).values
S_all = silver_signs(ALL, pack)
S_all[ALL.is_ext.values] = -100                      # external images have no sign text -> sign loss skips them
MASK = evidence_mask(pack, CLASSES)
POS = {s: np.where(ALL.split == s)[0] for s in ['train', 'val_fit', 'val_cal', 'test', 'ext_fit', 'ext_cal', 'ext_test']}
TESTS = {'internal_test_vet': np.where(it & (ALL.vet_status == 'confirmed').values)[0], 'ext_test_all': POS['ext_test']}
for s in SRC:
    TESTS[f'{s}|test_half'] = POS['ext_test'][ALL.source.values[POS['ext_test']] == s]
VETSETS = {k: np.where(it & (ALL.vet_status == k).values)[0] for k in ['confirmed', 'unclear', 'rejected']}
Y_NAME, GROUPS, GRP = ALL.label.values, ALL.dup_group.values, ALL.grp.values
sick_all = y_all != H
print({k: len(v) for k, v in TESTS.items()}, '| vet sets:', {k: len(v) for k, v in VETSETS.items()})
dev = 'cuda'
yt, St = torch.as_tensor(y_all, device=dev), torch.as_tensor(S_all, device=dev)

# %% [markdown]
# ## Cell 4b: Cattle-only input (same cleaning as 07c-A) + find non-cattle images
# The CLIP check is an **offline cleaning tool**, not part of the phone model. Images with P(not cattle) > 0.5 are removed from training and calibration (never from a test set). **Look at `noncattle_suspects.jpg`**: if real cattle photos are in it, tell me.

# %% 4b. Clean images + non-cattle check
from PIL import Image, ImageDraw
from IPython.display import display
from smartvet.data.clean import clean_all, gate_rules, noncattle_prob
META = clean_all(ALL.path.values, '/kaggle/working/images_clean')
ALL['path_orig'] = ALL.path.values
for c in META.columns: ALL[c] = META[c].values
ALL['path'] = ALL.path_clean
try:
    ALL['p_noncattle'] = noncattle_prob(ALL.path_orig.values)
except Exception as e:
    print('non-cattle check FAILED, nothing is removed:', type(e).__name__, str(e)[:200]); ALL['p_noncattle'] = 0.0
flag = (ALL.p_noncattle > 0.5).values
POOLS = ['train', 'val_fit', 'val_cal', 'ext_fit', 'ext_cal']
share = float(flag[POS['train']].mean())
DROP = flag & ALL.split.isin(POOLS).values
if share > 0.10:
    print(f'WARNING: {share:.1%} of train flagged -> the check looks unreliable, nothing is removed'); DROP[:] = False
print('flagged as non-cattle (count) by split and label:')
print(pd.crosstab(ALL.split[flag], ALL.label[flag]) if flag.any() else 'none')
print('internal test, vet status vs flagged:'); print(pd.crosstab(ALL.vet_status[it], flag[it]))
for s in POOLS: POS[s] = POS[s][~DROP[POS[s]]]
print('removed from training/calibration:', int(DROP.sum()), '| train now', len(POS['train']))

def contact_sheet(paths, titles, out, cols=8, cell=160):
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * cell, max(1, rows) * (cell + 14)), 'white'); d = ImageDraw.Draw(sheet)
    for i, (p, t) in enumerate(zip(paths, titles)):
        im = Image.open(p).convert('RGB'); im.thumbnail((cell, cell))
        x, y = (i % cols) * cell, (i // cols) * (cell + 14)
        sheet.paste(im, (x, y)); d.text((x + 2, y + cell), t, fill='black')
    sheet.save(out, quality=90); return sheet
sus = ALL[ALL.split.isin(POOLS)].sort_values('p_noncattle', ascending=False).head(64)
sus[['id', 'split', 'source', 'label', 'p_noncattle']].to_csv(f'{OUT}/noncattle_suspects.csv', index=False)
display(contact_sheet(sus.path_orig.values, [f'{l} {p:.2f}' for l, p in zip(sus.label, sus.p_noncattle)],
                      f'{OUT}/noncattle_suspects.jpg'))
ALL[['id', 'split', 'source', 'disease', 'label', 'vet_status', 'p_noncattle', 'has_text', 'text_frac', 'animal_box',
     'cropped', 'blur', 'brightness', 'short_side']].to_csv(f'{OUT}/image_meta.csv', index=False)
print('elapsed', elapsed())
save_to_hf('clean images + non-cattle check')

# %% [markdown]
# ## Cell 5: Distilled student (loaded from 07c-A on HF; distilled again only if missing)

# %% 5. Student
from smartvet.model.feats import TokenEncoder, extract_tokens, distill
teacher = TokenEncoder('dinov2_b', size=ENC['dinov2_b'])
student = TokenEncoder('mnv4_m', proj_dim=teacher.dim)
try:
    student.load_state_dict(torch.load(hf_hub_download(HF_OUT, 'nb07c_A_clean/student_mnv4_m_distill.pt',
                                                       token=os.environ['HF_TOKEN']), map_location='cpu'))
    print('student loaded from HF (no retraining)')
except Exception as e:
    print('no saved student, distilling (about 25 min):', type(e).__name__)
    student, hist = distill(student, teacher, ALL.path.values[POS['train']], size_s=ENC['mnv4_m_distill'],
                            size_t=ENC['dinov2_b'], epochs=30)
    torch.save(student.state_dict(), f'{OUT}/student_mnv4_m_distill.pt')

# %% [markdown]
# ## Cell 6: Cache tokens for every encoder (original + flipped view)

# %% 6. Tokens
from tqdm.auto import tqdm
ENCODER_OBJ = {'mnv4_m': TokenEncoder('mnv4_m'), 'mnv4_m_distill': student,
               'dinov2_s': TokenEncoder('dinov2_s', size=ENC['dinov2_s']), 'dinov2_b': teacher}
TOK = {}
for name, size in ENC.items():
    TOK[name] = extract_tokens(ENCODER_OBJ[name], ALL.path.values, size, desc=f'tokens {name}')
    ENCODER_OBJ[name].cpu()
    print(name, tuple(TOK[name].shape), '| elapsed', elapsed())
torch.cuda.empty_cache()

# %% [markdown]
# ## Cell 7: "Take a new photo" gate, checked against the vet's rejected and unsure images
# Good gate = high retake rate on **rejected** and **unclear**, low on **confirmed**. The gate thresholds were NOT tuned on these images.

# %% 7. Retake gate
from smartvet.model.heads import patch_bank, normality_score
GATE, GV = {}, []
blur_min = float(np.quantile(ALL.blur.values[POS['train']], 0.02))
for name in ENC:
    X = TOK[name].to(dev)
    cattle = normality_score(X, patch_bank(X[POS['train']], n_keep=20000), reduce='mean')
    why = gate_rules(ALL, blur_min=blur_min)
    why[(why == '') & (cattle > float(np.quantile(cattle[POS['val_fit']], 0.98)))] = 'does not look like cattle'
    GATE[name] = why
    for k, p in {**{'vet_' + a: b for a, b in VETSETS.items()}, 'ext_test_all': POS['ext_test']}.items():
        GV.append({'encoder': name, 'set': k, 'n': len(p), 'retake_rate': float((why[p] != '').mean()) if len(p) else np.nan,
                   **pd.Series(why[p]).replace('', 'accepted').value_counts().to_dict()})
    del X; torch.cuda.empty_cache()
GVT = pd.DataFrame(GV).fillna(0); GVT.to_csv(f'{OUT}/gate_vs_vet.csv', index=False)
print(GVT.round(3).to_string(index=False))

# %% [markdown]
# ## Cell 8: Train heads. Training sets: internal only / internal + external quarter / the same without one source

# %% 8. Train heads
from smartvet.model.heads import TokenSignModel, train_heads, predict_heads
from smartvet.eval.stats import macro_f1
def make_fn(name):
    return lambda: TokenSignModel(TOK[name].size(-1), TOK[name].size(2), len(SN), MASK)
src_fit = ALL.source.astype(str).values[POS['ext_fit']]
TRAINSETS = {'int': POS['train'], 'int+ext': np.r_[POS['train'], POS['ext_fit']]}
for s in SRC: TRAINSETS[f'int+ext_without_{s}'] = np.r_[POS['train'], POS['ext_fit'][src_fit != s]]
print({k: len(v) for k, v in TRAINSETS.items()})
RUN, LOG = {}, []
jobs = [(n, t, s) for n in ENC for t in TRAINSETS for s in SEEDS]
for name, tset, seed in tqdm(jobs, desc='head runs'):
    X = TOK[name].to(dev)
    m, info = train_heads(make_fn(name), X, yt, St, TRAINSETS[tset], POS['val_fit'], H, w_sign=W_SIGN[name], seed=seed)
    RUN[(tset, name, seed)] = predict_heads(m, X, np.arange(len(ALL)))
    if tset == 'int+ext': torch.save(m.state_dict(), f'{OUT}/head_{name}_s{seed}.pt')
    LOG.append({'encoder': name, 'trainset': tset, 'seed': seed, **info})
    del X
pd.DataFrame(LOG).to_csv(f'{OUT}/train_log.csv', index=False)
print(pd.DataFrame(LOG).groupby(['encoder', 'trainset']).val_f1.agg(['mean', 'std']).round(4).to_string())
save_to_hf('heads trained'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 9: Safety evaluation
# - Sickness score = max of the two checks (A signs, B gate), each scaled against healthy val_fit images. Ensembles average (or take the max of) the members' scores.
# - **Healthy only if the score is below the threshold.** `per_source` = the miss-rate target must hold inside every calibration source; `pooled` = on average.
# - Protocols: **1** internal only (as 07c-A), **2** threshold also uses external, **3** training and threshold use external (main), **4** one source fully unseen.

# %% 9. Safety
from smartvet.eval.safety import (logit_sick, fit_temperature, combine, crc_threshold, crc_threshold_groups, decide,
                                  safety_report)
def member(run, fit_pos):
    T = fit_temperature(run['logits'][fit_pos], y_all[fit_pos])
    ref = np.zeros(len(ALL), bool); ref[fit_pos[y_all[fit_pos] == H]] = True
    return combine({'A': logit_sick(run['logits'], H, T), 'B': run['gate']}, ref, ['A', 'B']), run['logits'] / T
def ensemble(runs, how, fit_pos):
    ms = [member(r, fit_pos) for r in runs]
    S = np.stack([a for a, _ in ms])
    return (S.max(0) if how == 'max' else S.mean(0)), np.mean([b for _, b in ms], 0)
def gate_of(names):
    g = np.full(len(ALL), '', dtype=object)
    for n in names:
        new = (g == '') & (GATE[n] != ''); g[new] = GATE[n][new]
    return g
def threshold(S, cal_pos, a, mode):
    cs = cal_pos[sick_all[cal_pos]]
    return crc_threshold_groups(S[cs], GRP[cs], a) if mode == 'per_source' else crc_threshold(S[cs], a)
def decisions(S, L, gate, lam):
    dec = decide(S, lam, L, CLASSES); dec[gate != ''] = 'retake'; return dec
def evaluate(S, L, gate, cal_pos, tags, tests):
    cs, ch = cal_pos[sick_all[cal_pos]], cal_pos[~sick_all[cal_pos]]
    nmin = int(pd.Series(GRP[cs]).value_counts().min()) if len(cs) else 0
    rows = []
    for mode in ['per_source', 'pooled']:
        for a in ALPHAS:
            lam = threshold(S, cal_pos, a, mode); dec = decisions(S, L, gate, lam)
            base = {**tags, 'cal': mode, 'alpha': a, 'valid': bool(np.isfinite(lam)), 'n_cal_sick': len(cs),
                    'n_cal_sick_smallest_source': nmin,
                    'dev_healthy_cleared': float((dec[ch] == 'Healthy').mean()) if len(ch) else np.nan}
            for tname, tp in tests.items():
                if len(tp) == 0: continue
                rows.append({**base, 'test': tname, 'plain_macro_f1': macro_f1(y_all[tp], L[tp].argmax(1)),
                             **safety_report(Y_NAME[tp], dec[tp], GROUPS[tp])})
    return rows

CONFIGS = [dict(label=f'{n}|seed{s}', names=[n], seeds=[s], how='mean', kind='single') for n in ENC for s in SEEDS]
CONFIGS += [dict(label=f'{n}|3seeds_{h}', names=[n], seeds=SEEDS, how=h, kind='ensemble') for n in ENC for h in ['mean', 'max']]
CONFIGS += [dict(label='+'.join(PHONE) + f'|6heads_{h}', names=PHONE, seeds=SEEDS, how=h, kind='ensemble') for h in ['mean', 'max']]
CFG = {c['label']: c for c in CONFIGS}
src_cal = ALL.source.astype(str).values[POS['ext_cal']]
PROTO = {'1_internal_only': ('int', []), '2_calibrate_on_external': ('int', SRC),
         '3_train+calibrate_on_external': ('int+ext', SRC)}
for s in SRC: PROTO[f'4_unseen_source_{s}'] = (f'int+ext_without_{s}', [x for x in SRC if x != s])
MAIN = '3_train+calibrate_on_external'
def scores_for(pname, c):
    tset, srcs = PROTO[pname]
    cal = np.r_[POS['val_cal'], POS['ext_cal'][np.isin(src_cal, srcs)]].astype(int)
    S, L = ensemble([RUN[(tset, n, s)] for n in c['names'] for s in c['seeds']], c['how'], POS['val_fit'])
    return S, L, gate_of(c['names']), cal
ROWS = []
for pname in tqdm(PROTO, desc='protocols'):
    for c in CONFIGS:
        S, L, g, cal = scores_for(pname, c)
        ROWS += evaluate(S, L, g, cal, {'protocol': pname, 'config': c['label'], 'kind': c['kind'],
                                        'encoders': '+'.join(c['names'])}, TESTS)
SF = pd.DataFrame(ROWS); SF.to_csv(f'{OUT}/safety_all.csv', index=False)

# choice on DEV only: most healthy dev images cleared at the fixed target, main protocol, per-source threshold
sel = SF[(SF.protocol == MAIN) & (SF.cal == 'per_source') & (SF.alpha == A_MAIN) & (SF.kind == 'ensemble')
         & (SF.test == 'ext_test_all')][['config', 'encoders', 'dev_healthy_cleared', 'valid']]
sel = sel.sort_values('dev_healthy_cleared', ascending=False).reset_index(drop=True)
sel['phone_size'] = sel.encoders.apply(lambda e: set(e.split('+')) <= set(PHONE))
print('DEV choice table (no test image used), target miss', A_MAIN, ':\n', sel.round(3).to_string(index=False))
CHOSEN = sel[sel.phone_size].config.iloc[0]
BEST_ANY = sel.config.iloc[0]
print('chosen (phone-size):', CHOSEN, '| best of all sizes:', BEST_ANY)
save_to_hf('safety evaluation'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 10: Main results on the TEST halves (vet labels for internal)
# Read **miss_rate** (sick called Healthy) together with **refer_rate**, **retake_rate** and **healthy_cleared**. `valid = False` means the calibration set was too small for the target, so nothing was cleared.

# %% 10. Results
show = ['miss_rate', 'miss_lo', 'miss_hi', 'refer_rate', 'retake_rate', 'healthy_cleared', 'sick_right_disease',
        'plain_macro_f1', 'valid']
at = (SF.cal == 'per_source') & (SF.alpha == A_MAIN)
for lab in dict.fromkeys([CHOSEN, BEST_ANY]):
    print(f'\n=== {lab} | target miss {A_MAIN} | per-source threshold ===')
    print(SF[at & (SF.config == lab)].set_index(['protocol', 'test'])[show].round(3).to_string())
SF[at & SF.config.isin([CHOSEN, BEST_ANY])].to_csv(f'{OUT}/main_table.csv', index=False)

print('\n=== all ensembles, main protocol, ext_test_all + internal_test_vet ===')
print(SF[at & (SF.protocol == MAIN) & (SF.kind == 'ensemble') & SF.test.isin(['ext_test_all', 'internal_test_vet'])]
      .set_index(['config', 'test'])[show[:-2]].round(3).to_string())

print('\n=== seed spread (single heads, main protocol): mean and std over 3 seeds ===')
print(SF[at & (SF.protocol == MAIN) & (SF.kind == 'single')].groupby(['encoders', 'test'])[
    ['miss_rate', 'refer_rate', 'healthy_cleared']].agg(['mean', 'std']).round(3).to_string())

print('\n=== per-source vs pooled threshold (chosen config, main protocol) ===')
print(SF[(SF.config == CHOSEN) & (SF.protocol == MAIN) & (SF.alpha == A_MAIN)].set_index(['cal', 'test'])[show[:-2]].round(3).to_string())

# trade-off curve of the chosen config
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
CUR = SF[(SF.config == CHOSEN) & (SF.protocol == MAIN) & (SF.cal == 'per_source')
         & SF.test.isin(['internal_test_vet', 'ext_test_all'])]
CUR[['test', 'alpha', 'valid'] + show[:-2]].to_csv(f'{OUT}/tradeoff_curve.csv', index=False)
print('\n=== trade-off curve (chosen config) ===')
print(CUR.set_index(['test', 'alpha'])[['miss_rate', 'refer_rate', 'healthy_cleared', 'valid']].round(3).to_string())
fig, ax = plt.subplots(figsize=(6, 4.5))
for (t, d), col in zip(CUR[CUR.valid].groupby('test'), ['black', 'darkorange']):
    ax.plot(d.miss_rate * 100, d.healthy_cleared * 100, marker='o', color=col, label=t)
    for _, r in d.iterrows(): ax.annotate(f'{r.alpha:g}', (r.miss_rate * 100, r.healthy_cleared * 100), fontsize=7,
                                          xytext=(3, 3), textcoords='offset points')
ax.set_xlabel('sick cows called Healthy (%)'); ax.set_ylabel('healthy cows cleared (%)')
ax.set_title(f'Trade-off, {CHOSEN} (labels = target miss rate)', fontsize=9); ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(f'{OUT}/tradeoff_curve.png', dpi=150); display(fig); plt.close(fig)

# what the chosen system says about the vet's unclear and rejected photos (Healthy here would be the bad answer)
S, L, g, cal = scores_for(MAIN, CFG[CHOSEN])
dec = decisions(S, L, g, threshold(S, cal, A_MAIN, 'per_source'))
VD = pd.DataFrame([{'vet_set': k, 'n': len(p), **pd.Series(dec[p]).value_counts().to_dict()} for k, p in VETSETS.items()]).fillna(0)
VD.to_csv(f'{OUT}/vet_unclear_decisions.csv', index=False)
print('\n=== decisions of the chosen system on the vet sets ===\n', VD.to_string(index=False))
pd.DataFrame({'id': ALL.id, 'split': ALL.split, 'source': ALL.source, 'label': ALL.label, 'vet_status': ALL.vet_status,
              'sick_score': S, 'decision': dec, 'retake_reason': g}).to_csv(f'{OUT}/chosen_decisions.csv', index=False)
save_to_hf('main results'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 11: Leave-one-disease-out (chosen config). Train and calibrate without disease D; what happens to unseen D?
# Rows with `valid = False` are dropped (too few calibration images for that target); n is printed.

# %% 11. Leave-one-disease-out
c = CFG[CHOSEN]; LODO = []
for D in [x for x in CLASSES if x != 'Healthy']:
    d = CLASSES.index(D)
    keep = lambda p, d=d: p[y_all[p] != d]
    runs = []
    for n in c['names']:
        X = TOK[n].to(dev)
        for s in c['seeds']:
            m, _ = train_heads(make_fn(n), X, yt, St, keep(TRAINSETS['int+ext']), keep(POS['val_fit']), H,
                               w_sign=W_SIGN[n], seed=s)
            runs.append(predict_heads(m, X, np.arange(len(ALL))))
        del X
    tests_d = {}
    for t in ['internal_test_vet', 'ext_test_all']:
        tests_d[f'{t}|unseen_{D}'] = TESTS[t][y_all[TESTS[t]] == d]
        tests_d[f'{t}|healthy'] = TESTS[t][y_all[TESTS[t]] == H]
    S, L = ensemble(runs, c['how'], keep(POS['val_fit']))
    LODO += evaluate(S, L, gate_of(c['names']), keep(np.r_[POS['val_cal'], POS['ext_cal']].astype(int)),
                     {'hidden': D, 'model': 'without_' + D}, tests_d)
    S2, L2, g2, cal2 = scores_for(MAIN, c)
    LODO += evaluate(S2, L2, g2, cal2, {'hidden': D, 'model': 'with_' + D}, tests_d)
LD = pd.DataFrame(LODO); LD.to_csv(f'{OUT}/leave_one_disease_out.csv', index=False)
ok = LD[(LD.cal == 'per_source') & LD.alpha.isin([A_MAIN, 0.05])]
print('skipped (too few calibration images):', ok[~ok.valid][['hidden', 'model', 'alpha', 'n_cal_sick_smallest_source']]
      .drop_duplicates().to_dict('records'))
lcols = [x for x in ['miss_rate', 'sick_referred', 'sick_right_disease', 'sick_wrong_disease', 'healthy_cleared',
                     'n_cal_sick_smallest_source'] if x in ok]
print(ok[ok.valid].set_index(['hidden', 'model', 'alpha', 'test'])[lcols].round(3).to_string())
torch.cuda.empty_cache()
save_to_hf('leave one disease out')

# %% [markdown]
# ## Cell 12: Final summary

# %% 12. Summary
best = SF[at & (SF.config == CHOSEN) & (SF.protocol == MAIN)].set_index('test')[show[:-1]].round(4)
json.dump({'chosen_config': CHOSEN, 'best_of_all_sizes': BEST_ANY, 'target_miss': A_MAIN, 'threshold': 'per_source',
           'chosen_on': 'dev images only (val_cal + ext_cal), never a test image',
           'removed_noncattle_images': int(DROP.sum()), 'sign_weights': W_SIGN,
           'main_protocol_results': json.loads(best.to_json(orient='index'))}, open(f'{OUT}/choice.json', 'w'), indent=1)
print('=== FINAL:', CHOSEN, '| target miss', A_MAIN, '===\n', best.to_string())
save_to_hf('nb07c_B final')
print('ALL DONE in', elapsed(), ':', sorted(os.listdir(OUT)))
