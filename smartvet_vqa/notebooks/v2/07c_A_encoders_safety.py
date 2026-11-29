# %% [markdown]
# # Notebook 07c-A: encoder choice + recall-first safety (before vet labels)
# **Settings:** GPU T4, Internet ON, Kaggle Secret `HF_TOKEN`. Run with **Save & Run All (Commit)**; every cell saves to Hugging Face (`smartvet-sg-results/nb07c_A_clean`).
#
# **Goal:** a sick cow must almost never be called Healthy. Primary metric = **miss rate** (sick called Healthy), always shown with the **refer rate**.
#
# **What this notebook does**
# 1. Four encoders, same heads: MobileNetV4-M, MobileNetV4-M **distilled** from DINOv2-B, DINOv2-S, DINOv2-B (frozen, tokens cached once, flip view = augmentation + TTA).
# 2. Three independent checks: **A** signs -> v3 PriorHead, **B** direct sick/healthy gate, **C** healthy-only normality (patch memory bank).
# 3. "Healthy" only when A, B and C all look healthy; threshold from **conformal risk control** on a held-out calibration half of val.
# 4. Ablations: A / B / C / A+B / A+B+C, sign-loss weight 1 vs 3, region-expert heads (MoE) vs shared heads.
# 5. **Leave-one-disease-out:** hide FMD (then LSD) from training; how often is the unseen disease called Healthy?
# 6. Size + Kaggle-CPU latency reference for each encoder (not a phone result).
#
# **Cattle-only input (new):** before any image reaches a model, overlaid text/watermarks are found by OCR and inpainted, and whole-animal photos are cropped to the animal box. The same steps must run in the app. Photos that are blurry, too dark/bright, too small, mostly text, or do not look like cattle get **"take a new photo"** instead of a diagnosis. A shortcut test checks whether the model was reading logos/text.
#
# **Honesty:** labels are folder/teacher-text labels (UNVERIFIED, silver signs). These numbers are for development; the final paper numbers come after the vet labels (07c-B). Test and external sets are never used for any choice.
#
# **Time:** about 1.5-2 hours (text masking adds ~15-20 min).

# %% [markdown]
# ## Cell 1: Setup

# %% 1. Setup
import os, sys, json, subprocess, time
subprocess.run('pip install -q timm imagehash onnx onnxruntime onnxscript easyocr', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], check=True)
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
subprocess.run(f'cd {ROOT} && python -m pytest -q tests', shell=True)
OUT = '/kaggle/working/results07c_A_clean'
os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 43, 44]
W_SIGNS = [1.0, 3.0]
ALPHAS = [0.02, 0.05]                 # target miss rate for conformal risk control
ENC = {                               # name: input size (patch grid divisible by 6)
    'mnv4_m': 384, 'mnv4_m_distill': 384, 'dinov2_s': 252, 'dinov2_b': 252}
DISTILL_EPOCHS = 30

from huggingface_hub import HfApi, hf_hub_download
api = HfApi(token=os.environ['HF_TOKEN'])
HF_OUT = 'zahir9897/smartvet-sg-results'
api.create_repo(HF_OUT, repo_type='model', private=True, exist_ok=True)
def save_to_hf(msg):
    for attempt in range(3):
        try:
            api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo='nb07c_A_clean',
                              ignore_patterns=['*.onnx'], commit_message=msg)
            print('saved to HF:', msg); return
        except Exception as e:
            print('HF upload failed, retrying:', e); time.sleep(30)
T0 = time.time()
def elapsed(): return f'{(time.time() - T0) / 60:.1f} min'

# %% [markdown]
# ## Cell 2: Internal data. Validation is split into val_fit (early stopping, score scaling, all choices) and val_cal (conformal threshold only)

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
print('images:', len(df))
print(df.groupby(['split', 'disease']).size().unstack())

# %% [markdown]
# ## Cell 3: Outside test sets (same cleaning as Notebooks 07/07b)

# %% 3. External data
from smartvet.data.external import load_external
from smartvet.data.dedup import find_groups
ext = load_external({})
both = find_groups(pd.concat([df.assign(split_orig=df.split), ext.assign(split_orig='external')], ignore_index=True))
seen = set(both[both.split_orig != 'external'].dup_group)
ext = both[(both.split_orig == 'external') & ~both.dup_group.isin(seen)].reset_index(drop=True)
ext['split'] = 'external'
print(ext.groupby(['source', 'disease']).size().unstack(fill_value=0))

# %% [markdown]
# ## Cell 4: One table for all images + labels (silver signs, view = router target for the MoE test)

# %% 4. Labels
import torch
from smartvet.data.signs import silver_signs, sign_names
from smartvet.model.signs import evidence_mask
SN = sign_names(pack)
ALL = pd.concat([df, ext], ignore_index=True)
ALL['view'] = ALL['view'].fillna('unknown') if 'view' in ALL else 'unknown'
H = CLASSES.index('Healthy')
y_all = ALL.disease.map({c: i for i, c in enumerate(CLASSES)}).values
S_all = silver_signs(ALL, pack)
views = sorted(ALL.loc[ALL.split == 'train', 'view'].unique())
route_all = np.array([views.index(v) if (s != 'external' and v in views) else -1 for v, s in zip(ALL.view, ALL.split)])
MASK = evidence_mask(pack, CLASSES)
POS = {s: np.where(ALL.split == s)[0] for s in ['train', 'val_fit', 'val_cal', 'test']}
TESTS = {'internal_test': POS['test'], 'external_all': np.where(ALL.split == 'external')[0]}
for s in ext.source.unique():
    TESTS[s] = np.where((ALL.split == 'external') & (ALL.source == s))[0]
print({k: len(v) for k, v in TESTS.items()}, '| views for router:', views)
VET = '/kaggle/input/smartvet-vet-sheet/vet_sheet.csv'
print('vet sheet attached:', os.path.exists(VET), '-> Part A ignores it on purpose (vet images are internal TEST images; 07c-B uses them)')
dev = 'cuda'
yt, St, Rt = (torch.as_tensor(a, device=dev) for a in (y_all, S_all, route_all))

# %% [markdown]
# ## Cell 4b: Cattle-only input. OCR text/watermarks -> inpainted, whole-animal photos -> cropped to the animal. All later cells use the CLEAN images
# The tables show how often text and disease words (fmd, lumpy, ...) appear per class: if they differ by class, text was a label shortcut.

# %% 4b. Clean images
from smartvet.data.clean import clean_all, gate_rules
META = clean_all(ALL.path.values, '/kaggle/working/images_clean')
ALL['path_orig'] = ALL.path.values
for c in META.columns: ALL[c] = META[c].values
ALL['path'] = ALL.path_clean
ALL['grp'] = np.where(ALL.split == 'external', 'ext:' + ALL.source.astype(str), 'internal')
ALL[['id', 'split', 'source', 'disease', 'path_orig', 'ocr_text', 'has_text', 'text_frac', 'disease_word',
     'animal_box', 'cropped', 'blur', 'brightness', 'short_side']].to_csv(f'{OUT}/clean_meta.csv', index=False)
print(ALL.groupby(['grp', 'disease'])[['has_text', 'disease_word', 'animal_box', 'cropped']].mean().round(3).to_string())
print('elapsed', elapsed())
save_to_hf('clean images metadata')

# %% [markdown]
# ## Cell 5: Distil DINOv2-B into MobileNetV4-M (unlabelled internal TRAIN images only; resumes from HF if done before)

# %% 5. Distillation
from smartvet.model.feats import TokenEncoder, extract_tokens, distill
teacher = TokenEncoder('dinov2_b', size=ENC['dinov2_b'])
student = TokenEncoder('mnv4_m', proj_dim=teacher.dim)
SP = f'{OUT}/student_mnv4_m_distill.pt'
try:
    student.load_state_dict(torch.load(hf_hub_download(HF_OUT, 'nb07c_A_clean/student_mnv4_m_distill.pt',
                                                       token=os.environ['HF_TOKEN']), map_location='cpu'))
    torch.save(student.state_dict(), SP); print('student loaded from HF (no retraining)')
except Exception as e:
    print('no saved student, distilling:', type(e).__name__)
    student, hist = distill(student, teacher, ALL.path.values[POS['train']], size_s=ENC['mnv4_m_distill'],
                            size_t=ENC['dinov2_b'], epochs=DISTILL_EPOCHS)
    torch.save(student.state_dict(), SP)
    json.dump({'loss_per_epoch': hist, 'images': int(len(POS['train']))}, open(f'{OUT}/distill_log.json', 'w'))
    save_to_hf('distilled student')
print('elapsed', elapsed())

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
# ## Cell 7: Check C = healthy-only normality (memory bank from healthy TRAIN images; no disease labels used)

# %% 7. Normality
from smartvet.model.heads import patch_bank, normality_score
from smartvet.eval.abstain import ood_auroc
NORM, BANK_MB, GATE = {}, {}, {}
for name in ENC:
    X = TOK[name].to(dev)
    bank = patch_bank(X[POS['train'][y_all[POS['train']] == H]])
    NORM[name] = normality_score(X, bank)
    BANK_MB[name] = round(bank.numel() * 2 / 2 ** 20, 1)
    print(name, '| bank', BANK_MB[name], 'MB | OOD AUROC internal_test vs external (normality):',
          round(ood_auroc(-NORM[name][TESTS['internal_test']], -NORM[name][TESTS['external_all']]), 3))
    # "take a new photo" gate: quality rules + "does it look like cattle at all" (all-cattle train bank, mean over patches)
    cattle = normality_score(X, patch_bank(X[POS['train']], n_keep=20000), reduce='mean')
    t_cattle = float(np.quantile(cattle[POS['val_fit']], 0.98))          # <= 2% of val_fit photos rejected
    why = gate_rules(ALL, blur_min=float(np.quantile(ALL.blur.values[POS['train']], 0.02)))
    why[(why == '') & (cattle > t_cattle)] = 'does not look like cattle'
    GATE[name] = why
    del X, bank; torch.cuda.empty_cache()
    print('  retake reasons:', {t: pd.Series(why[p]).replace('', 'accepted').value_counts().to_dict()
                                for t, p in [('internal_test', TESTS['internal_test']), ('external_all', TESTS['external_all'])]})

# %% [markdown]
# ## Cell 8: Train heads (signs + PriorHead + gate) for every encoder x sign weight x seed

# %% 8. Train heads
from smartvet.model.heads import TokenSignModel, train_heads, predict_heads
from smartvet.eval.stats import macro_f1, bootstrap_ci
def make_fn(name, n_experts=1):
    return lambda: TokenSignModel(TOK[name].size(-1), TOK[name].size(2), len(SN), MASK, n_experts=n_experts)
RUN, LOG = {}, []
jobs = [(n, w, s) for n in ENC for w in W_SIGNS for s in SEEDS]
for name, w, seed in tqdm(jobs, desc='head runs'):
    X = TOK[name].to(dev)
    m, info = train_heads(make_fn(name), X, yt, St, POS['train'], POS['val_fit'], H, w_sign=w, seed=seed, log=print)
    RUN[(name, w, seed, 'shared')] = predict_heads(m, X, np.arange(len(ALL)))
    torch.save(m.state_dict(), f'{OUT}/head_{name}_w{int(w)}_s{seed}.pt')
    LOG.append({'encoder': name, 'w_sign': w, 'seed': seed, **info})
    del X
pd.DataFrame(LOG).to_csv(f'{OUT}/train_log.csv', index=False)
save_to_hf('heads trained')
print('elapsed', elapsed())

# %% [markdown]
# ## Cell 9: Safety evaluation. Healthy only if the chosen checks all look healthy; threshold = conformal risk control on val_cal

# %% 9. Safety
from smartvet.eval.safety import (logit_sick, fit_temperature, combine, crc_threshold, decide, safety_report,
                                  false_alarm_at_recall)
from sklearn.metrics import roc_auc_score
VARIANTS = {'A_signs': 'A', 'B_gate': 'B', 'C_normality': 'C', 'A+B': 'AB', 'A+B+C': 'ABC'}
sick_all = y_all != H
def scores_of(run, name, fit_pos):
    T = fit_temperature(run['logits'][fit_pos], y_all[fit_pos])
    return T, {'A': logit_sick(run['logits'], H, T), 'B': run['gate'], 'C': NORM[name]}
def evaluate(run, name, tags, fit_pos=None, cal_pos=None, tests=None):
    fit_pos = POS['val_fit'] if fit_pos is None else fit_pos
    cal_pos = POS['val_cal'] if cal_pos is None else cal_pos
    T, sc = scores_of(run, name, fit_pos)
    ref = np.zeros(len(ALL), bool); ref[fit_pos[y_all[fit_pos] == H]] = True
    rows = []
    for vname, keys in VARIANTS.items():
        Sc = combine(sc, ref, list(keys))
        sel = {'val_fit_false_alarm_at_r98': false_alarm_at_recall(Sc[fit_pos], sick_all[fit_pos], 0.98),
               'val_fit_auroc': float(roc_auc_score(sick_all[fit_pos], Sc[fit_pos]))}
        cs = cal_pos[sick_all[cal_pos]]
        for a in ALPHAS:
            lam = crc_threshold(Sc[cs], a)
            dec = decide(Sc, lam, run['logits'], CLASSES)
            dec[GATE[name] != ''] = 'retake'
            for tname, tp in (tests or TESTS).items():
                r = safety_report(ALL.disease.values[tp], dec[tp], ALL.dup_group.values[tp])
                rows.append({**tags, 'variant': vname, 'alpha': a, 'n_cal_sick': len(cs), 'T': T, 'test': tname,
                             'plain_acc': float((run['logits'][tp].argmax(1) == y_all[tp]).mean()),
                             'plain_macro_f1': macro_f1(y_all[tp], run['logits'][tp].argmax(1)), **sel, **r})
    return rows
SAFE = []
for (name, w, seed, kind), run in tqdm(RUN.items(), desc='safety eval'):
    SAFE += evaluate(run, name, {'encoder': name, 'w_sign': w, 'seed': seed, 'heads': kind})
SF = pd.DataFrame(SAFE)
SF.to_csv(f'{OUT}/safety_all.csv', index=False)
# choices use val_fit only: best sign weight per encoder, then best encoder (lowest false alarm at 98% recall, A+B+C)
V = SF[(SF.variant == 'A+B+C') & (SF.alpha == ALPHAS[0]) & (SF.test == 'internal_test')]
sel = V.groupby(['encoder', 'w_sign']).agg(fa=('val_fit_false_alarm_at_r98', 'mean'), auc=('val_fit_auroc', 'mean')).reset_index()
best_w = sel.sort_values(['fa', 'auc'], ascending=[True, False]).groupby('encoder').head(1).set_index('encoder')
BEST = best_w.sort_values(['fa', 'auc'], ascending=[True, False]).index[0]
W_BEST = best_w.loc[BEST, 'w_sign']
print('val_fit choice table:\n', sel.round(4)); print('chosen encoder:', BEST, '| sign weight:', W_BEST)
KEEP = SF.merge(best_w.reset_index()[['encoder', 'w_sign']], on=['encoder', 'w_sign'])
cols = ['miss_rate', 'miss_lo', 'miss_hi', 'miss_rate_accepted_photos', 'refer_rate', 'retake_rate',
        'healthy_cleared', 'sick_right_disease', 'plain_macro_f1']
summary = KEEP.groupby(['encoder', 'variant', 'alpha', 'test'])[cols].mean().round(3)
summary.to_csv(f'{OUT}/safety_summary.csv')
print(summary.xs('A+B+C', level='variant').to_string())
json.dump({'best_encoder': BEST, 'best_w_sign': float(W_BEST), 'chosen_on': 'val_fit only',
           'bank_mb': BANK_MB}, open(f'{OUT}/choice.json', 'w'), indent=1)
save_to_hf('safety evaluation')

# %% [markdown]
# ## Cell 9b: Shortcut test. Was the model reading logos/text? (chosen encoder)
# - **orig-trained** heads (original images with text) vs **clean-trained** heads (Cell 8), tested on original, clean and TEXT-ONLY images (everything but the text greyed).
# - Text-only accuracy clearly above the majority-class rate = text carries the label. A big drop from original to clean for the orig-trained model = it relied on text.
# - Metadata baseline: logistic regression on (has text, text share, disease word) alone.

# %% 9b. Shortcut test
from sklearn.linear_model import LogisticRegression
enc = ENCODER_OBJ[BEST]
X_orig = extract_tokens(enc, ALL.path_orig.values, ENC[BEST], desc='tokens original').to(dev)
tpos = np.where(ALL.has_text.values == 1)[0]
X_txt = torch.zeros_like(X_orig)
X_txt[tpos] = extract_tokens(enc, ALL.path_text_only.values[tpos], ENC[BEST], desc='tokens text-only').to(dev)
enc.cpu(); X_clean = TOK[BEST].to(dev)
m_orig, _ = train_heads(make_fn(BEST), X_orig, yt, St, POS['train'], POS['val_fit'], H, w_sign=W_BEST, seed=42, log=print)
m_clean, _ = train_heads(make_fn(BEST), X_clean, yt, St, POS['train'], POS['val_fit'], H, w_sign=W_BEST, seed=42, log=print)
SC = []
for tname, tp in [('internal_test', TESTS['internal_test']), ('external_all', TESTS['external_all'])]:
    tt = np.intersect1d(tp, tpos)
    for mname, mm in [('trained_on_original', m_orig), ('trained_on_clean', m_clean)]:
        for iname, XX, pp in [('original', X_orig, tp), ('clean', X_clean, tp),
                              ('original_text_subset', X_orig, tt), ('text_only', X_txt, tt)]:
            if len(pp) == 0: continue
            pr = predict_heads(mm, XX, pp)['logits'].argmax(1)
            SC.append({'test': tname, 'model': mname, 'input': iname, 'n': len(pp), 'acc': float((pr == y_all[pp]).mean()),
                       'majority_rate': float(pd.Series(y_all[pp]).value_counts(normalize=True).iloc[0])})
    feats = ['has_text', 'text_frac', 'disease_word']
    lr_ = LogisticRegression(max_iter=1000).fit(ALL[feats].values[POS['train']], y_all[POS['train']])
    SC.append({'test': tname, 'model': 'metadata_only_logreg', 'input': 'has_text+text_frac+disease_word', 'n': len(tp),
               'acc': float((lr_.predict(ALL[feats].values[tp]) == y_all[tp]).mean()),
               'majority_rate': float(pd.Series(y_all[tp]).value_counts(normalize=True).iloc[0])})
SCUT = pd.DataFrame(SC); SCUT.to_csv(f'{OUT}/shortcut_test.csv', index=False)
print(SCUT.round(3).to_string(index=False))
del X_orig, X_txt, X_clean; torch.cuda.empty_cache()
save_to_hf('shortcut test')

# %% [markdown]
# ## Cell 10: Region-expert heads (MoE, soft routing by photo view) vs shared heads, on the chosen encoder

# %% 10. MoE
X = TOK[BEST].to(dev)
MOE = []
for seed in tqdm(SEEDS, desc='MoE runs'):
    m, info = train_heads(make_fn(BEST, n_experts=len(views)), X, yt, St, POS['train'], POS['val_fit'], H,
                          route=Rt, w_sign=W_BEST, seed=seed, log=print)
    run = predict_heads(m, X, np.arange(len(ALL)))
    MOE += evaluate(run, BEST, {'encoder': BEST, 'w_sign': W_BEST, 'seed': seed, 'heads': f'moe_{len(views)}'})
MO = pd.concat([KEEP[KEEP.encoder == BEST], pd.DataFrame(MOE)])
MO.to_csv(f'{OUT}/moe_vs_shared.csv', index=False)
print(MO[(MO.variant == 'A+B+C') & (MO.alpha == ALPHAS[0])].groupby(['heads', 'test'])[cols + ['val_fit_false_alarm_at_r98']].mean().round(3).to_string())
save_to_hf('moe comparison')

# %% [markdown]
# ## Cell 11: Leave-one-disease-out. Train without disease D; is the unseen D called Healthy, referred, or called the other disease?

# %% 11. Leave-one-disease-out
LODO = []
for D in [c for c in CLASSES if c != 'Healthy']:
    d = CLASSES.index(D)
    keep = lambda p: p[y_all[p] != d]
    tests_d = {f'{t}_unseen_{D}': p[y_all[p] == d] for t, p in [('internal_test', TESTS['internal_test']),
                                                               ('external_all', TESTS['external_all'])]}
    tests_d.update({f'{t}_healthy': p[y_all[p] == H] for t, p in [('internal_test', TESTS['internal_test']),
                                                                 ('external_all', TESTS['external_all'])]})
    for seed in tqdm(SEEDS, desc=f'hide {D}'):
        m, info = train_heads(make_fn(BEST), X, yt, St, keep(POS['train']), keep(POS['val_fit']), H,
                              w_sign=W_BEST, seed=seed, log=print)
        run = predict_heads(m, X, np.arange(len(ALL)))
        LODO += evaluate(run, BEST, {'hidden': D, 'seed': seed, 'model': 'without_' + D},
                         fit_pos=keep(POS['val_fit']), cal_pos=keep(POS['val_cal']), tests=tests_d)
        full = RUN[(BEST, W_BEST, seed, 'shared')]      # same heads trained WITH D = "after adding D back"
        LODO += evaluate(full, BEST, {'hidden': D, 'seed': seed, 'model': 'with_' + D}, tests=tests_d)
LD = pd.DataFrame(LODO)
LD.to_csv(f'{OUT}/leave_one_disease_out.csv', index=False)
print(LD[LD.alpha == ALPHAS[0]].groupby(['hidden', 'model', 'variant', 'test'])[
    ['miss_rate', 'sick_referred', 'sick_wrong_disease', 'healthy_cleared']].mean().round(3).to_string())
del X; torch.cuda.empty_cache()
save_to_hf('leave one disease out')

# %% [markdown]
# ## Cell 12: Size + latency reference (ONNX, Kaggle CPU, 3-minute limit each). NOT a phone measurement

# %% 12. Size and latency
from smartvet.device.export import export_onnx, quantise_int8, cpu_latency
class Deployed(torch.nn.Module):
    def __init__(self, enc, head): super().__init__(); self.enc, self.head = enc, head
    def forward(self, x): return self.head(self.enc(x))
HW = {}
for name, size in ENC.items():
    w = best_w.loc[name, 'w_sign']
    try:
        head = make_fn(name)(); head.load_state_dict(torch.load(f'{OUT}/head_{name}_w{int(w)}_s42.pt', map_location='cpu'))
        dm = Deployed(ENCODER_OBJ[name].float().cpu().eval(), head.eval())
        fp = export_onnx(dm, f'{OUT}/{name}_fp32.onnx', size=size)
        q8 = quantise_int8(fp, f'{OUT}/{name}_int8.onnx')
        HW[name] = {'input_px': size, 'params_M': round(sum(p.numel() for p in dm.parameters()) / 1e6, 2),
                    'onnx_fp32_MB': round(os.path.getsize(fp) / 2 ** 20, 1), 'onnx_int8_MB': round(os.path.getsize(q8) / 2 ** 20, 1),
                    'normality_bank_MB_fp16': BANK_MB[name],
                    'kaggle_cpu_fp32': cpu_latency(fp, size=size, timeout=180), 'kaggle_cpu_int8': cpu_latency(q8, size=size, timeout=180)}
    except Exception as e:
        HW[name] = {'error': str(e)[:300]}
    print(name, HW[name])
json.dump(HW, open(f'{OUT}/hardware_reference.json', 'w'), indent=1, default=str)
save_to_hf('hardware reference')

# %% [markdown]
# ## Cell 13: Final summary (download `results07c_A` or read it on HF)

# %% 13. Summary
main = KEEP[(KEEP.variant == 'A+B+C') & (KEEP.alpha == ALPHAS[0])]
tab = main.groupby(['encoder', 'test'])[['miss_rate', 'refer_rate', 'healthy_cleared', 'sick_right_disease']].agg(['mean', 'std']).round(3)
tab.to_csv(f'{OUT}/final_table.csv')
print('=== A+B+C, alpha', ALPHAS[0], '(mean, std over 3 seeds) ===\n', tab.to_string())
print('\n=== ablation on chosen encoder', BEST, '(internal_test / external_all) ===')
print(KEEP[(KEEP.encoder == BEST) & KEEP.test.isin(['internal_test', 'external_all'])]
      .groupby(['variant', 'alpha', 'test'])[['miss_rate', 'refer_rate', 'healthy_cleared']].mean().round(3).to_string())
save_to_hf('nb07c_A final')
print('ALL DONE in', elapsed(), ':', sorted(os.listdir(OUT)))
