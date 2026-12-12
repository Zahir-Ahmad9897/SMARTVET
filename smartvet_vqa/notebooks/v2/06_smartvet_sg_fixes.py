# %% [markdown]
# # SmartVet-SG: data fixes, shortcut controls, sign-grounded model, grounding, abstention, export
# Run on Kaggle with GPU T4 + Internet ON. Add Kaggle Secret `HF_TOKEN`.
# Every number this notebook prints is an EXPERIMENTAL RESULT of this run; sign labels are SILVER unless a vet sheet is attached.

# %% Setup
import os, sys, json, subprocess
subprocess.run('pip install -q timm imagehash onnx onnxruntime', shell=True)
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
os.environ['HF_TOKEN'] = secrets.get_secret('HF_TOKEN')
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)   # always fetch the latest code
if not os.path.exists('/kaggle/working/SMARTVET'):
    try:
        gh = secrets.get_secret('GITHUB_TOKEN')   # needed only while the repo is private
        url = f'https://{gh}@github.com/Zahir-Ahmad9897/SMARTVET'
    except Exception:
        url = 'https://github.com/Zahir-Ahmad9897/SMARTVET'
    r = subprocess.run(['git', 'clone', '--depth', '1', url, '/kaggle/working/SMARTVET'], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('git clone failed: make the repo public OR add Kaggle secret GITHUB_TOKEN')
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
subprocess.run(f'cd {ROOT} && python -m pytest -q tests', shell=True)
OUT = '/kaggle/working/results'
os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 43, 44]

# %% 1. Load internal data + near-duplicate groups (fix: leakage)
import pandas as pd, numpy as np
from smartvet.config import load_pack, CLASSES
from smartvet.data.load import load_internal
from smartvet.data.dedup import find_groups, leak_report
from smartvet.data.split import group_split
pack = load_pack('cattle')
df = load_internal()
# Reuse the clean group-aware split from Notebook 01 (already on HF) so results match Table A/B.
from huggingface_hub import hf_hub_download
sp = pd.read_csv(hf_hub_download('zahir9897/smartvet-cnn-baselines', 'results/splits.csv', token=os.environ['HF_TOKEN']))
sp = sp[['id', 'split_clean', 'region', 'view', 'group_id']].rename(columns={'split_clean': 'split'})
df = df.drop(columns=['region']).merge(sp, on='id', how='inner')
df['dup_group'] = 'g' + df.group_id.astype(str)
print('images matched to Notebook 01 split:', len(df))
df.to_csv(f'{OUT}/split_v2.csv', index=False)
print(df.groupby(['split', 'disease']).size().unstack())

# %% 2. External test set (fix: no independent test). Labels from folder names = UNVERIFIED.
from smartvet.data.external import load_external
EXTRA = {}   # e.g. {'kaggle_attached': '/kaggle/input/<attached-dataset>'} if a download fails
ext = load_external(EXTRA)
if len(ext):
    both = find_groups(pd.concat([df.assign(split_orig=df.split), ext.assign(split_orig='external')], ignore_index=True))
    seen = set(both[both.split_orig != 'external'].dup_group)
    ext = both[(both.split_orig == 'external') & ~both.dup_group.isin(seen)].reset_index(drop=True)  # drop overlap
    ext.to_csv(f'{OUT}/external_v2.csv', index=False)
    print(ext.groupby(['source', 'disease']).size().unstack(fill_value=0))
tests = {'internal_test': df[df.split == 'test']}
if len(ext):
    for s in ext.source.unique():
        tests[s] = ext[ext.source == s]
    tests['external_all'] = ext

# %% 3. Shortcut baselines (fix: view shortcut). The real model must clearly beat these.
from smartvet.eval.shortcut import run_shortcuts
sc = run_shortcuts(df[df.split == 'train'], tests, CLASSES)
sc.to_csv(f'{OUT}/shortcut_baselines.csv', index=False)
print(sc)

# %% 4. Sign labels: silver from text; vet gold overrides when attached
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
    print('gold sign rows applied:', len(sh))
pd.DataFrame(Y_all, columns=SN).assign(id=df.id).to_csv(f'{OUT}/signs_used.csv', index=False)
idx = {s: np.where(df.split == s)[0] for s in ['train', 'val', 'test']}

# %% 5. Train CNN baseline vs sign-bottleneck (fixed gradient path), 3 seeds
import torch
from smartvet.model.signs import SignModel, CNNBaseline
from smartvet.model.train import fit, predict
from smartvet.eval.stats import bootstrap_ci, mcnemar_exact, holm
tr, va = df.iloc[idx['train']], df.iloc[idx['val']]
results, preds, best_models = [], {}, {}
for seed in SEEDS:
    for name in ['cnn_baseline', 'sign_bottleneck']:
        if name == 'cnn_baseline':
            m = fit(CNNBaseline(3, 'mnv4_m'), tr, va, CLASSES, epochs=15, lr=1e-4, seed=seed)
        else:
            m = fit(SignModel(len(SN), 3, 'mnv4_m'), tr, va, CLASSES,
                    Y_all[idx['train']], Y_all[idx['val']], epochs=15, lr=3e-4, seed=seed)
        torch.save(m.state_dict(), f'{OUT}/{name}_s{seed}.pt')
        for tname, te in tests.items():
            r = predict(m, te, CLASSES)
            f, lo, hi = bootstrap_ci(r['y'], r['pred'], te.dup_group.values)
            preds[(name, seed, tname)] = r
            results.append({'model': name, 'seed': seed, 'test': tname, 'n': len(te),
                            'acc': r['acc'], 'macro_f1': f, 'f1_lo': lo, 'f1_hi': hi})
        if seed == SEEDS[0]:
            best_models[name] = m
R = pd.DataFrame(results)
R.to_csv(f'{OUT}/main_results.csv', index=False)
print(R.groupby(['model', 'test'])[['acc', 'macro_f1']].agg(['mean', 'std']).round(4))

# %% 6. Paired McNemar tests (seed 42), Holm-corrected
pv = {}
for tname in tests:
    a, b = preds[('cnn_baseline', 42, tname)], preds[('sign_bottleneck', 42, tname)]
    pv[tname] = mcnemar_exact(a['y'], a['pred'], b['pred'])['p']
json.dump(holm(pv), open(f'{OUT}/mcnemar_holm.json', 'w'), indent=1)
print('McNemar Holm-adjusted p:', holm(pv))

# %% 7. Per-region accuracy (is accuracy just the view?)
te = tests['internal_test']
r = preds[('sign_bottleneck', 42, 'internal_test')]
reg = pd.DataFrame({'region': te.region.values, 'ok': r['pred'] == r['y']}).groupby('region').ok.agg(['mean', 'size'])
reg.to_csv(f'{OUT}/per_region_accuracy.csv')
print(reg)

# %% 8. Grounding controls + sign intervention + sign accuracy
from smartvet.eval.grounding import image_controls, sign_intervention, sign_metrics
M = best_models['sign_bottleneck']
g = {'image_controls': image_controls(M, te, CLASSES, Y_all[idx['test']]),
     'sign_intervention': sign_intervention(M, te, CLASSES, SN),
     'sign_accuracy': sign_metrics(r['signs'], Y_all[idx['test']], SN)}
json.dump(g, open(f'{OUT}/grounding.json', 'w'), indent=1)
print(json.dumps(g['image_controls'], indent=1))

# %% 9. Abstention: thresholds fit on VAL only; evaluated on internal test and external sets
from smartvet.eval.abstain import msp, energy, fit_threshold, ood_auroc
from smartvet.eval.stats import risk_coverage
rv = predict(M, va, CLASSES)
cv, okv = msp(rv['logits']), rv['pred'] == rv['y']
ab = {'t_answer': fit_threshold(cv, okv, 0.05), 't_warn': fit_threshold(cv, okv, 0.15)}
for tname in tests:
    rr = preds[('sign_bottleneck', 42, tname)]
    c, ok = msp(rr['logits']), rr['pred'] == rr['y']
    cov, risk, aurc = risk_coverage(ok, c)
    ans = c >= ab['t_answer']
    ab[tname] = {'aurc': aurc, 'coverage': float(ans.mean()),
                 'risk_when_answering': float(1 - ok[ans].mean()) if ans.any() else None}
if len(ext):
    ab['energy_auroc_internal_vs_external'] = ood_auroc(
        -energy(preds[('sign_bottleneck', 42, 'internal_test')]['logits']),
        -energy(preds[('sign_bottleneck', 42, 'external_all')]['logits']))
json.dump(ab, open(f'{OUT}/abstention.json', 'w'), indent=1)
print(ab)

# %% 10. Export ONNX FP32 + INT8, agreement check, Kaggle-CPU reference latency (NOT a phone result)
from smartvet.device.export import export_onnx, quantise_int8, cpu_latency, onnx_agreement
from smartvet.model.data import ImgDS, transforms
fp = export_onnx(M, f'{OUT}/sign_bottleneck_fp32.onnx')
q8 = quantise_int8(fp, f'{OUT}/sign_bottleneck_int8.onnx')
ds = ImgDS(te, CLASSES, tf=transforms(320))
xb = torch.stack([ds[i][0] for i in range(min(64, len(te)))])
dev = {'fp32': cpu_latency(fp), 'int8': cpu_latency(q8), 'int8_agreement_with_torch': onnx_agreement(M, q8, xb)}
json.dump(dev, open(f'{OUT}/device_cpu_reference.json', 'w'), indent=1)
print(dev)

# %% 11. Vet pack for gold sign labels (download results/vet_pack.zip and give it to the vet)
from smartvet.review.vet_sheet import build_sheet
build_sheet(df[df.split == 'test'], SN, f'{OUT}/vet_pack', n=400)
subprocess.run(f'cd {OUT} && zip -qr vet_pack.zip vet_pack', shell=True)
print('done ->', sorted(os.listdir(OUT)))
