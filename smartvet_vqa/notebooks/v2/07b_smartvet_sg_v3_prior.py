# %% [markdown]
# # Notebook 07b: SmartVet-SG v3 (clinically constrained sign head)
# **Settings:** GPU T4, Internet ON, Kaggle Secret `HF_TOKEN`.
# **Best way to run:** Save Version -> **Save & Run All (Commit)**. It runs with the tab closed, stops by itself, and every cell saves to Hugging Face (`smartvet-sg-results/nb07b`).
#
# **Why this notebook:** in Notebook 07, v2 was best on outside data, but its sign-to-disease weights made no medical sense (nodules pointed to Healthy).
# **What changes (v3):**
# 1. Each sign can only push towards the diseases it belongs to (from `configs/cattle/signs.json` -> `evidence`). Nodules: LSD up, Healthy down. Vesicles: FMD up, Healthy down. Forbidden links are exactly 0.
# 2. Sign loss weight 3 (was 1), so the signs must match their labels.
# 3. CNN and v2 are **not retrained**: their Notebook 07 weights are loaded from Hugging Face for paired tests.
# 4. Abstention + ONNX export are saved this time.
#
# **Time:** about 35-45 minutes (3 training runs x ~9 min + tests).

# %% [markdown]
# ## Cell 1: Setup

# %% 1. Setup
import os, sys, json, subprocess, time
subprocess.run('pip install -q timm imagehash onnx onnxruntime onnxscript', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], check=True)
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
subprocess.run(f'cd {ROOT} && python -m pytest -q tests', shell=True)
OUT = '/kaggle/working/results07b'
os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 43, 44]
W_SIGN = 3.0
ABLATION = False   # True = also train v2 with W_SIGN=3 (+27 min) to separate the two changes

from huggingface_hub import HfApi, hf_hub_download
api = HfApi(token=os.environ['HF_TOKEN'])
HF_OUT = 'zahir9897/smartvet-sg-results'
api.create_repo(HF_OUT, repo_type='model', private=True, exist_ok=True)
def save_to_hf(msg):
    for attempt in range(3):
        try:
            api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo='nb07b',
                              ignore_patterns=['vet_pack/*'], commit_message=msg)
            print('saved to HF:', msg); return
        except Exception as e:
            print('HF upload failed, retrying:', e); time.sleep(30)

# %% [markdown]
# ## Cell 2: Internal data (Notebook 01 clean split)

# %% 2. Internal data
import pandas as pd, numpy as np
from smartvet.config import load_pack, CLASSES
from smartvet.data.load import load_internal
pack = load_pack('cattle')
df = load_internal()
sp = pd.read_csv(hf_hub_download('zahir9897/smartvet-cnn-baselines', 'results/splits.csv', token=os.environ['HF_TOKEN']))
sp = sp[['id', 'split_clean', 'region', 'view', 'group_id']].rename(columns={'split_clean': 'split'})
df = df.drop(columns=['region']).merge(sp, on='id', how='inner')
df['dup_group'] = 'g' + df.group_id.astype(str)
print('images:', len(df))
print(df.groupby(['split', 'disease']).size().unstack())

# %% [markdown]
# ## Cell 3: Outside test sets (same cleaning as Notebook 07)

# %% 3. External data
from smartvet.data.external import load_external
from smartvet.data.dedup import find_groups
ext = load_external({})
both = find_groups(pd.concat([df.assign(split_orig=df.split), ext.assign(split_orig='external')], ignore_index=True))
seen = set(both[both.split_orig != 'external'].dup_group)
ext = both[(both.split_orig == 'external') & ~both.dup_group.isin(seen)].reset_index(drop=True)
print(ext.groupby(['source', 'disease']).size().unstack(fill_value=0))
tests = {'internal_test': df[df.split == 'test']}
for s in ext.source.unique():
    tests[s] = ext[ext.source == s]
tests['external_all'] = ext
print({k: len(v) for k, v in tests.items()})

# %% [markdown]
# ## Cell 4: Sign labels + allowed sign-to-disease links

# %% 4. Sign labels
import torch
from smartvet.data.signs import silver_signs, sign_names
from smartvet.model.signs import evidence_mask
SN = sign_names(pack)
Y_all = silver_signs(df, pack)
VET = '/kaggle/input/smartvet-vet-sheet/vet_sheet.csv'
if os.path.exists(VET):
    from smartvet.review.vet_sheet import read_sheet
    sh, Yv = read_sheet(VET, SN)
    pos = {k: i for i, k in enumerate(df.id)}
    for rid, yv in zip(sh.id, Yv):
        if rid in pos:
            Y_all[pos[rid]] = np.where(yv >= 0, yv, Y_all[pos[rid]])
    print('vet rows applied:', len(sh))
idx = {s: np.where(df.split == s)[0] for s in ['train', 'val', 'test']}
MASK = evidence_mask(pack, CLASSES)
print('allowed links (+1 supports, -1 against):')
print(pd.DataFrame(MASK.numpy().T, index=SN, columns=CLASSES).astype(int))

# %% [markdown]
# ## Cell 5: Load CNN and v2 from Notebook 07 (no retraining) and predict

# %% 5. Load Notebook 07 models
from tqdm.auto import tqdm
from smartvet.model.signs import SignModel, CNNBaseline
from smartvet.model.train import fit, predict
from smartvet.eval.stats import bootstrap_ci
MAKE = {
    'cnn_baseline':       lambda: CNNBaseline(3, 'mnv4_m'),
    'sg_v2_present_only': lambda: SignModel(len(SN), 3, 'mnv4_m', cls_input='present'),
    'sg_v3_prior':        lambda: SignModel(len(SN), 3, 'mnv4_m', cls_input='prior', sign_mask=MASK),
}
dev = 'cuda'
results, preds, first = [], {}, {}
def evaluate(name, seed, m):
    for tname, te in tests.items():
        r = predict(m, te, CLASSES)
        f, lo, hi = bootstrap_ci(r['y'], r['pred'], te.dup_group.values)
        preds[(name, seed, tname)] = r
        results.append({'model': name, 'seed': seed, 'test': tname, 'n': len(te),
                        'acc': r['acc'], 'macro_f1': f, 'f1_lo': lo, 'f1_hi': hi})
    if seed == SEEDS[0]:
        first[name] = m
for name in ['cnn_baseline', 'sg_v2_present_only']:
    for seed in tqdm(SEEDS, desc=f'load {name}'):
        p = hf_hub_download(HF_OUT, f'nb07/{name}_s{seed}.pt', token=os.environ['HF_TOKEN'])
        m = MAKE[name](); m.load_state_dict(torch.load(p, map_location='cpu')); m.to(dev).eval()
        evaluate(name, seed, m)
print(pd.DataFrame(results).groupby(['model', 'test']).acc.mean().unstack().round(3))

# %% [markdown]
# ## Cell 6: Train v3 (3 seeds, about 27 minutes)

# %% 6. Train v3
tr, va = df.iloc[idx['train']], df.iloc[idx['val']]
RUNS = [('sg_v3_prior', s) for s in SEEDS]
if ABLATION:
    RUNS += [('sg_v2_wsign3', s) for s in SEEDS]
    MAKE['sg_v2_wsign3'] = MAKE['sg_v2_present_only']
t0 = time.time()
for i, (name, seed) in enumerate(tqdm(RUNS, desc='ALL RUNS')):
    print(f'\n>>> run {i + 1}/{len(RUNS)}: {name} seed {seed} | elapsed {(time.time() - t0) / 60:.1f} min')
    m = fit(MAKE[name](), tr, va, CLASSES, Y_all[idx['train']], Y_all[idx['val']],
            epochs=15, lr=3e-4, seed=seed, w_sign=W_SIGN)
    torch.save(m.state_dict(), f'{OUT}/{name}_s{seed}.pt')
    evaluate(name, seed, m)
    pd.DataFrame(results).to_csv(f'{OUT}/main_results.csv', index=False)
    save_to_hf(f'{name} seed {seed}')
R = pd.DataFrame(results)
print(R.groupby(['model', 'test'])[['acc', 'macro_f1']].agg(['mean', 'std']).round(3))

# %% [markdown]
# ## Cell 7: Significance (McNemar, Holm): v3 vs CNN and v3 vs v2, every seed

# %% 7. McNemar
from smartvet.eval.stats import mcnemar_exact, holm
sig = []
for seed in SEEDS:
    for ref in ['cnn_baseline', 'sg_v2_present_only']:
        pv, rows = {}, []
        for tname in tests:
            a, b = preds[(ref, seed, tname)], preds[('sg_v3_prior', seed, tname)]
            res = mcnemar_exact(a['y'], a['pred'], b['pred'])
            pv[tname] = res['p']
            rows.append({'seed': seed, 'ref': ref, 'test': tname, 'ref_only_correct': res['a_only'],
                         'v3_only_correct': res['b_only'], 'p_raw': res['p']})
        ph = holm(pv)
        for r in rows: r['p_holm'] = ph[r['test']]
        sig += rows
S = pd.DataFrame(sig)
S.to_csv(f'{OUT}/mcnemar.csv', index=False)
print(S.round(4).to_string(index=False))
save_to_hf('mcnemar')

# %% [markdown]
# ## Cell 8: Grounding. Success = nodules -> LSD, vesicles/erosions -> FMD, normal -> Healthy

# %% 8. Grounding
from smartvet.eval.grounding import image_controls, sign_intervention_v2, sign_metrics, sign_to_class_weights
te = tests['internal_test']
G = {}
for name in ['sg_v2_present_only', 'sg_v3_prior']:
    m = first[name]
    r = preds[(name, 42, 'internal_test')]
    G[name] = {'image_controls': image_controls(m, te, CLASSES, Y_all[idx['test']]),
               'sign_intervention': sign_intervention_v2(m, CLASSES, SN),
               'sign_accuracy': sign_metrics(r['signs'], Y_all[idx['test']], SN)}
    print(f'\n=== {name}: one sign ON -> class probabilities')
    print(pd.DataFrame(G[name]['sign_intervention']).T)
W = sign_to_class_weights(first['sg_v3_prior'], SN, CLASSES)
W.to_csv(f'{OUT}/sg_v3_sign_weights.csv')
print('\n=== v3 sign-to-disease weights\n', W)
top = {n: max(v, key=v.get) for n, v in G['sg_v3_prior']['sign_intervention'].items()}
print('\nTop class when each sign is ON:', top)
json.dump(G, open(f'{OUT}/grounding.json', 'w'), indent=1, default=float)
save_to_hf('grounding')

# %% [markdown]
# ## Cell 9: Abstention for all 3 models (thresholds fit on validation only)

# %% 9. Abstention
from smartvet.eval.abstain import msp, energy, fit_threshold, ood_auroc
from smartvet.eval.stats import risk_coverage
AB = {}
for name in ['cnn_baseline', 'sg_v2_present_only', 'sg_v3_prior']:
    rv = predict(first[name], va, CLASSES)
    cv, okv = msp(rv['logits']), rv['pred'] == rv['y']
    ab = {'t_answer': float(fit_threshold(cv, okv, 0.05))}
    for tname in tests:
        rr = preds[(name, 42, tname)]
        c, ok = msp(rr['logits']), rr['pred'] == rr['y']
        cov, risk, aurc = risk_coverage(ok, c)
        ans = c >= ab['t_answer']
        ab[tname] = {'aurc': round(float(aurc), 4), 'coverage': round(float(ans.mean()), 3),
                     'risk_when_answering': round(float(1 - ok[ans].mean()), 4) if ans.any() else None}
    ab['energy_auroc_internal_vs_external'] = float(ood_auroc(-energy(preds[(name, 42, 'internal_test')]['logits']),
                                                              -energy(preds[(name, 42, 'external_all')]['logits'])))
    AB[name] = ab
json.dump(AB, open(f'{OUT}/abstention.json', 'w'), indent=1)
print(json.dumps(AB, indent=1))
save_to_hf('abstention')

# %% [markdown]
# ## Cell 10: Export v3 to ONNX FP32 + INT8 (3-minute limit per test; Kaggle CPU = reference only, not a device result)

# %% 10. Export
try:
    from smartvet.device.export import export_onnx, quantise_int8, cpu_latency, onnx_agreement
    from smartvet.model.data import ImgDS, transforms
    M = first['sg_v3_prior']
    fp = export_onnx(M, f'{OUT}/sg_v3_fp32.onnx')
    q8 = quantise_int8(fp, f'{OUT}/sg_v3_int8.onnx')
    ds = ImgDS(te, CLASSES, tf=transforms(320))
    xb = torch.stack([ds[i][0] for i in range(16)])
    devr = {'fp32': cpu_latency(fp, timeout=180), 'int8': cpu_latency(q8, timeout=180),
            'int8_agreement_with_torch_16imgs': onnx_agreement(M, q8, xb, timeout=180)}
except Exception as e:
    devr = {'error': str(e)}
json.dump(devr, open(f'{OUT}/device_cpu_reference.json', 'w'), indent=1, default=str)
print(json.dumps(devr, indent=1, default=str))
save_to_hf('export')

# %% [markdown]
# ## Cell 11: Vet pack + final save (download `results07b/vet_pack.zip` for the vet)

# %% 11. Vet pack + final save
from smartvet.review.vet_sheet import build_sheet
build_sheet(df[df.split == 'test'], SN, f'{OUT}/vet_pack', n=400)
subprocess.run(f'cd {OUT} && zip -qr vet_pack.zip vet_pack', shell=True)
save_to_hf('nb07b final: all files')
print('ALL DONE:', sorted(os.listdir(OUT)))

# %% [markdown]
# ## Cell 12: AI suggestions for the vet review tool (`tools/vet_review.html`)
# The vet sees the v3 suggestion for each photo and clicks Accept or corrects it.

# %% 12. AI suggestions
from scipy.special import softmax
te = tests['internal_test']
r = preds[('sg_v3_prior', 42, 'internal_test')]
STATE = np.array(['absent', 'present', 'na'])
sug = pd.DataFrame({'image': te.id.astype(str).values + '.jpg', 'dataset_label': te.disease.values,
                    'ai_diagnosis': np.array(CLASSES)[r['pred']],
                    'ai_confidence': softmax(r['logits'], 1).max(1).round(3)})
for j, s in enumerate(SN):
    sug['ai_' + s] = STATE[r['signs'][:, j].argmax(1)]
sheet_ids = set(pd.read_csv(f'{OUT}/vet_pack/vet_sheet.csv').image)
sug = sug[sug.image.isin(sheet_ids)]
sug.to_csv(f'{OUT}/vet_pack/ai_suggestions.csv', index=False)
subprocess.run(f'cd {OUT} && rm -f vet_pack.zip && zip -qr vet_pack.zip vet_pack', shell=True)
save_to_hf('vet pack with AI suggestions')
print('suggestions for', len(sug), 'images -> download results07b/vet_pack.zip')
