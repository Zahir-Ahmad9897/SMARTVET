# %% [markdown]
# # Notebook 07: SmartVet-SG v2 (view-leak fixed)
# **Settings:** GPU T4, Internet ON, Kaggle Secret `HF_TOKEN`.
# **What changed from Notebook 06:**
# 1. The disease head now reads **only P(present)** for each sign, through a linear layer. The "not assessable" pattern, which carries the photo view, can no longer reach the decision.
# 2. Outside labels come from the **nearest folder name** (fixes the Mendeley normal-skin bug).
# 3. Significance tests use the corrected labels, for all 3 seeds.
# 4. The speed test has a time limit, so it cannot freeze.
# 5. Per-view accuracy is grouped into 5 broad views.
# 6. Results upload to Hugging Face automatically after each step.

# %% [markdown]
# ## Cell 1: Setup

# %% 1. Setup
import os, sys, json, subprocess
subprocess.run('pip install -q timm imagehash onnx onnxruntime onnxscript', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], check=True)
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
subprocess.run(f'cd {ROOT} && python -m pytest -q tests', shell=True)
OUT = '/kaggle/working/results07'
os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 43, 44]

from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
HF_OUT = 'zahir9897/smartvet-sg-results'
api.create_repo(HF_OUT, repo_type='model', private=True, exist_ok=True)
def save_to_hf(msg, patterns=None):
    """Upload results so nothing is lost if the session stops."""
    try:
        api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo='nb07',
                          allow_patterns=patterns, ignore_patterns=['vet_pack/*', '*.onnx'], commit_message=msg)
        print('saved to HF:', msg)
    except Exception as e:
        print('HF upload failed (results still on disk):', e)

# %% [markdown]
# ## Cell 2: Internal data with the Notebook 01 clean split

# %% 2. Internal data
import pandas as pd, numpy as np
from huggingface_hub import hf_hub_download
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
# ## Cell 3: Outside test sets (corrected labels, corrupt files and overlap removed)

# %% 3. External data
from smartvet.data.external import load_external
from smartvet.data.dedup import find_groups
ext = load_external({})
both = find_groups(pd.concat([df.assign(split_orig=df.split), ext.assign(split_orig='external')], ignore_index=True))
seen = set(both[both.split_orig != 'external'].dup_group)
n0 = len(ext)
ext = both[(both.split_orig == 'external') & ~both.dup_group.isin(seen)].reset_index(drop=True)
print('outside images:', n0, '| overlapping with internal (removed):', n0 - len(ext))
print(ext.groupby(['source', 'disease']).size().unstack(fill_value=0))
ext.to_csv(f'{OUT}/external.csv', index=False)
tests = {'internal_test': df[df.split == 'test']}
for s in ext.source.unique():
    tests[s] = ext[ext.source == s]
tests['external_all'] = ext

# %% [markdown]
# ## Cell 4: Sign labels (silver from text; vet labels override if attached)

# %% 4. Sign labels
from smartvet.data.signs import silver_signs, sign_names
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
print('sign label source:', 'vet + silver' if os.path.exists(VET) else 'silver only')

# %% [markdown]
# ## Cell 5: Train 3 models x 3 seeds (about 50 minutes)
# - `cnn_baseline`: fine-tuned MobileNetV4-M
# - `sg_v1_present_absent`: Notebook 06 design (view can leak), kept as an ablation
# - `sg_v2_present_only`: the fixed design

# %% 5. Training
import torch
from smartvet.model.signs import SignModel, CNNBaseline
from smartvet.model.train import fit, predict
from smartvet.eval.stats import bootstrap_ci
tr, va = df.iloc[idx['train']], df.iloc[idx['val']]
MODELS = {
    'cnn_baseline':         lambda: CNNBaseline(3, 'mnv4_m'),
    'sg_v1_present_absent': lambda: SignModel(len(SN), 3, 'mnv4_m', cls_input='present_absent'),
    'sg_v2_present_only':   lambda: SignModel(len(SN), 3, 'mnv4_m', cls_input='present'),
}
import time
from tqdm.auto import tqdm
results, preds, first = [], {}, {}
overall = tqdm(total=len(SEEDS) * len(MODELS), desc='ALL RUNS')
t_start = time.time()
for seed in SEEDS:
    for name, make in MODELS.items():
        print(f'\n>>> run {overall.n + 1}/{overall.total}: {name} seed {seed} | elapsed {(time.time() - t_start) / 60:.1f} min')
        if name == 'cnn_baseline':
            m = fit(make(), tr, va, CLASSES, epochs=15, lr=1e-4, seed=seed)
        else:
            m = fit(make(), tr, va, CLASSES, Y_all[idx['train']], Y_all[idx['val']], epochs=15, lr=3e-4, seed=seed)
        torch.save(m.state_dict(), f'{OUT}/{name}_s{seed}.pt')
        for tname, te in tests.items():
            r = predict(m, te, CLASSES)
            f, lo, hi = bootstrap_ci(r['y'], r['pred'], te.dup_group.values)
            preds[(name, seed, tname)] = r
            results.append({'model': name, 'seed': seed, 'test': tname, 'n': len(te),
                            'acc': r['acc'], 'macro_f1': f, 'f1_lo': lo, 'f1_hi': hi})
        if seed == SEEDS[0]:
            first[name] = m
        overall.update(1)
    pd.DataFrame(results).to_csv(f'{OUT}/main_results.csv', index=False)
    save_to_hf(f'results after seed {seed}', ['*.csv', '*.json', '*.pt'])
R = pd.DataFrame(results)
print(R.groupby(['model', 'test'])[['acc', 'macro_f1']].agg(['mean', 'std']).round(4))

# %% [markdown]
# ## Cell 6: Significance tests (McNemar, Holm-corrected), every seed, corrected labels

# %% 6. McNemar
from smartvet.eval.stats import mcnemar_exact, holm
sig = []
for seed in SEEDS:
    for other in ['sg_v1_present_absent', 'sg_v2_present_only']:
        pv = {}
        for tname in tests:
            a, b = preds[('cnn_baseline', seed, tname)], preds[(other, seed, tname)]
            res = mcnemar_exact(a['y'], a['pred'], b['pred'])
            pv[tname] = res['p']
            sig.append({'seed': seed, 'vs': other, 'test': tname, 'cnn_only_correct': res['a_only'],
                        'sg_only_correct': res['b_only'], 'p_raw': res['p']})
        for tname, p in holm(pv).items():
            sig[-len(tests) + list(tests).index(tname)]['p_holm'] = p
S = pd.DataFrame(sig)
S.to_csv(f'{OUT}/mcnemar.csv', index=False)
print(S.round(4).to_string(index=False))

# %% [markdown]
# ## Cell 7: Confusion matrices on the outside sets (seed 42)

# %% 7. Confusion matrices
from sklearn.metrics import confusion_matrix
cms = {}
for name in MODELS:
    for tname in [t for t in tests if t != 'internal_test']:
        r = preds[(name, 42, tname)]
        cm = pd.DataFrame(confusion_matrix(r['y'], r['pred'], labels=[0, 1, 2]),
                          index=[f'true_{c}' for c in CLASSES], columns=[f'pred_{c}' for c in CLASSES])
        cms[f'{name}|{tname}'] = cm.values.tolist()
        print(f'\n{name} | {tname}\n{cm}')
json.dump(cms, open(f'{OUT}/confusion_matrices.json', 'w'), indent=1)

# %% [markdown]
# ## Cell 8: Accuracy per broad view (5 groups instead of 61 regions)

# %% 8. Per-view accuracy
te = tests['internal_test']
rows = []
for name in MODELS:
    r = preds[(name, 42, 'internal_test')]
    g = pd.DataFrame({'view': te.view.fillna('other/unknown').values, 'ok': r['pred'] == r['y']}).groupby('view').ok
    for v, s in g:
        rows.append({'model': name, 'view': v, 'n': len(s), 'acc': round(s.mean(), 3)})
V = pd.DataFrame(rows).pivot(index='view', columns='model', values='acc')
V['n'] = pd.DataFrame(rows).groupby('view').n.first()
V.to_csv(f'{OUT}/per_view_accuracy.csv')
print(V)

# %% [markdown]
# ## Cell 9: Grounding (image controls, sign intervention, sign-to-disease weights, sign accuracy)
# For v2, switching ONE sign on should move the prediction to the matching disease (e.g. skin_nodules -> LSD, mouth_vesicles -> FMD).

# %% 9. Grounding
from smartvet.eval.grounding import image_controls, sign_intervention_v2, sign_metrics, sign_to_class_weights
G = {}
for name in ['sg_v1_present_absent', 'sg_v2_present_only']:
    m = first[name]
    r = preds[(name, 42, 'internal_test')]
    G[name] = {'image_controls': image_controls(m, te, CLASSES, Y_all[idx['test']]),
               'sign_intervention': sign_intervention_v2(m, CLASSES, SN),
               'sign_accuracy': sign_metrics(r['signs'], Y_all[idx['test']], SN)}
    print(f'\n=== {name}: one sign ON -> class probabilities')
    print(pd.DataFrame(G[name]['sign_intervention']).T)
W = sign_to_class_weights(first['sg_v2_present_only'], SN, CLASSES)
W.to_csv(f'{OUT}/sg_v2_sign_weights.csv')
print('\n=== sg_v2 sign-to-disease weights (positive = evidence for that disease)\n', W)
json.dump(G, open(f'{OUT}/grounding.json', 'w'), indent=1, default=float)
save_to_hf('grounding', ['*.csv', '*.json'])

# %% [markdown]
# ## Cell 10: Abstention (thresholds fit on validation only)

# %% 10. Abstention
from smartvet.eval.abstain import msp, energy, fit_threshold, ood_auroc
from smartvet.eval.stats import risk_coverage
AB = {}
for name in MODELS:
    rv = predict(first[name], va, CLASSES)
    cv, okv = msp(rv['logits']), rv['pred'] == rv['y']
    ab = {'t_answer': fit_threshold(cv, okv, 0.05)}
    for tname in tests:
        rr = preds[(name, 42, tname)]
        c, ok = msp(rr['logits']), rr['pred'] == rr['y']
        cov, risk, aurc = risk_coverage(ok, c)
        ans = c >= ab['t_answer']
        ab[tname] = {'aurc': round(aurc, 4), 'coverage': round(float(ans.mean()), 3),
                     'risk_when_answering': round(float(1 - ok[ans].mean()), 4) if ans.any() else None}
    ab['energy_auroc_internal_vs_external'] = ood_auroc(-energy(preds[(name, 42, 'internal_test')]['logits']),
                                                        -energy(preds[(name, 42, 'external_all')]['logits']))
    AB[name] = ab
json.dump(AB, open(f'{OUT}/abstention.json', 'w'), indent=1)
print(json.dumps(AB, indent=1))

# %% [markdown]
# ## Cell 11: Export ONNX FP32 + INT8 (speed test has a 3-minute limit; Kaggle CPU = reference only)

# %% 11. Export
from smartvet.device.export import export_onnx, quantise_int8, cpu_latency, onnx_agreement
from smartvet.model.data import ImgDS, transforms
M = first['sg_v2_present_only']
fp = export_onnx(M, f'{OUT}/sg_v2_fp32.onnx')
q8 = quantise_int8(fp, f'{OUT}/sg_v2_int8.onnx')
ds = ImgDS(te, CLASSES, tf=transforms(320))
xb = torch.stack([ds[i][0] for i in range(16)])
dev = {'fp32': cpu_latency(fp, timeout=180), 'int8': cpu_latency(q8, timeout=180),
       'int8_agreement_with_torch_16imgs': onnx_agreement(M, q8, xb, timeout=180)}
json.dump(dev, open(f'{OUT}/device_cpu_reference.json', 'w'), indent=1)
print(json.dumps(dev, indent=1))

# %% [markdown]
# ## Cell 12: Vet pack (400 test images + sheet) and final upload
# Download `results07/vet_pack.zip` from the Output panel and give it to the vet.

# %% 12. Vet pack + final save
from smartvet.review.vet_sheet import build_sheet
build_sheet(df[df.split == 'test'], SN, f'{OUT}/vet_pack', n=400)
subprocess.run(f'cd {OUT} && zip -qr vet_pack.zip vet_pack', shell=True)
save_to_hf('final results', ['*.csv', '*.json', '*.pt', 'vet_pack.zip'])
print('done:', sorted(os.listdir(OUT)))
