# %% [markdown]
# # Notebook 14: background-only shortcut with the animal masked out (gate 1.7)
# **Settings:** GPU **T4 x2**, Internet ON, Kaggle Secret `HF_TOKEN` (can read and write `zahir9897/smartvet-sg-results`). Run with **Save Version -> Save & Run All (Commit)**. About 15 to 30 minutes (UNVERIFIED: not timed yet).
#
# **Why:** notebook 13 found that the outer 15% band of each photo tells the class (0.78 balanced accuracy), but that band is 51% of the photo and often holds part of the animal. This notebook removes the animal itself and asks: can a model tell the class from the background alone?
#
# **What it does:**
# 1. Finds the animal in every clean photo with torchvision Mask R-CNN (ResNet-50 FPN v2, COCO weights). COCO classes cow, sheep and horse count as the animal (cattle are sometimes called sheep or horse); masks with score 0.5 or more are joined and grown by 3% of the short side so the edge of the animal is also removed.
# 2. Makes 4 views of each photo at 252 px and embeds them with frozen DINOv2 ViT-B/14 (as notebook 13): **full**, **background only** (animal grey), **animal only** (background grey), **mask only** (the grey shape alone, white on black: tells how much a shape and its size give away, because the background view still shows the hole).
# 3. Linear probes (as notebook 13: train split -> test split, balanced accuracy, 95% CI over `split_group`) on the photos where an animal was found and covers 5% to 90% of the photo. Photos with no animal found (often close-ups of skin) are counted per class and left out of the probes.
# 4. A sheet of 48 random photos with their masks, saved to HF to check by eye.
#
# One worker per GPU (cuda:0, cuda:1): Mask R-CNN and DINOv2 run in the same worker.
#
# **Input:** `smartvet-sg-results/nb11_clean_photos_v1/clean_photos_v1.zip` + `manifest.csv`.
#
# **Output** (saved to `smartvet-sg-results/nb14_background_check_v2/`; run 1 stays in `nb14_background_check_v1/`): `masks.csv` (id, animal found, mask share, score, COCO class), `masks_64.npz` (64x64 masks), `features.npz`, `probe_results.csv`, `per_source.csv`, `mask_sheet.jpg`, `summary.json`. On the computer: `python tools/background_check.py pull` -> `results/background_check_v1/`.
#
#
# **Run 2 (2026-12-12, folder `_v2`):** same tests on the final list (3,988 photos, split v3). The class probes are also scored on `external` (held-out sources, vet labels) and on the test without collages (`test_no_collage`; collages are mostly LSD and were kept in the list). Test and external labels are the vet diagnosis; train and val labels are folder names.
#
# **Honesty:** Mask R-CNN is trained on COCO, not on cattle close-ups; the masks are UNVERIFIED until checked by eye on the sheet. Class names are UNVERIFIED (folder names). A linear probe on a frozen encoder is a lower bound on what a fine-tuned model can learn. The pass rule of gate 1.7 is "tested and reported".

# %% 1. Setup
import os, sys, json, time, zipfile, subprocess
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
import numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw
from huggingface_hub import HfApi, hf_hub_download
SEED = 42; np.random.seed(SEED)

HF_OUT, HF_DIR, NB11 = 'zahir9897/smartvet-sg-results', 'nb14_background_check_v2', 'nb11_clean_photos_v1'
ENC, SIZE = 'vit_base_patch14_dinov2.lvd142m', 252
ANIMALS, MIN_SCORE, GROW = 'cow,sheep,horse', 0.5, 0.03
MIN_SHARE, MAX_SHARE = 0.05, 0.90          # photos used in the probes: the animal covers 5% to 90% of the photo
N_BOOT = 1000
WORK, OUT = '/tmp/nb14', '/kaggle/working/nb14_out'
os.makedirs(WORK, exist_ok=True); os.makedirs(OUT, exist_ok=True)
api = HfApi(token=os.environ['HF_TOKEN']); T0 = time.time()
def save(msg):
    api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo=HF_DIR, commit_message=f'nb14: {msg}')
    print(f'saved to HF: {msg} | {time.time() - T0:.0f} s')
NGPU = torch.cuda.device_count(); print('GPUs:', NGPU)

# %% 2. Clean photos v1
M = pd.read_csv(hf_hub_download(HF_OUT, f'{NB11}/manifest.csv', repo_type='model', token=os.environ['HF_TOKEN']), keep_default_na=False)
z = zipfile.ZipFile(hf_hub_download(HF_OUT, f'{NB11}/clean_photos_v1.zip', repo_type='model', token=os.environ['HF_TOKEN']))
z.extractall(f'{WORK}/img')
M['path'] = f'{WORK}/img/' + M.file
assert all(os.path.exists(p) for p in M.path), 'a photo of the manifest is missing in the zip'
M['collage'] = M.id.isin(set(pd.read_csv(hf_hub_download(HF_OUT, 'nb13_source_check_v2/input/collage_ids.csv', repo_type='model', token=os.environ['HF_TOKEN'])).id)).astype(int)   # photos the student marked as collage
print('photos:', len(M)); print(M.groupby(['split', 'label']).size().unstack())

# %% 3. Animal mask + 4 views + DINOv2, one worker per GPU
WORKER = r'''
import sys, json, numpy as np, pandas as pd, torch, timm, torchvision
import torch.nn.functional as Fn
from PIL import Image
part, out, enc, size, animals, min_score, grow = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5].split(','), float(sys.argv[6]), float(sys.argv[7])
torch.manual_seed(42)
P = pd.read_csv(part, keep_default_na=False)
W = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
det = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=W).cuda().eval()
cats = W.meta['categories']; keep_ids = [cats.index(a) for a in animals]
vit = timm.create_model(enc, pretrained=True, img_size=size, num_classes=0).cuda().eval().half()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
rows, V, M64 = [], {k: [] for k in ('full', 'background', 'animal', 'mask')}, []
with torch.no_grad():
    for i in range(0, len(P), 8):
        ims = [torch.from_numpy(np.asarray(Image.open(p).convert('RGB'), np.float32) / 255).permute(2, 0, 1).cuda() for p in P.path[i:i + 8]]
        res = det(ims)
        batch = {k: [] for k in V}
        for pid, im, r in zip(P.id[i:i + 8], ims, res):
            H, Wd = im.shape[1:]
            k = (r['scores'] >= min_score) & torch.isin(r['labels'], torch.tensor(keep_ids, device=r['labels'].device))
            if k.any():
                m = (r['masks'][k, 0] >= 0.5).any(0).float()
                g = max(1, int(round(grow * min(H, Wd)))) * 2 + 1
                m = Fn.max_pool2d(m[None, None], g, stride=1, padding=g // 2)[0, 0][:H, :Wd]
                best = int(r['labels'][k][r['scores'][k].argmax()]); sc = float(r['scores'][k].max())
            else:
                m = torch.zeros(H, Wd, device=im.device); best = -1; sc = 0.0
            rows.append({'id': pid, 'animal_found': int(k.any()), 'mask_share': round(float(m.mean()), 4), 'n_masks': int(k.sum()),
                         'best_score': round(sc, 4), 'coco_class': cats[best] if best >= 0 else ''})
            M64.append((Fn.interpolate(m[None, None], size=(64, 64), mode='area')[0, 0] >= 0.5).cpu().numpy())
            x = Fn.interpolate(im[None], size=(size, size), mode='bilinear', antialias=True, align_corners=False)      # whole photo squeezed to a square, as notebook 13
            ms = Fn.interpolate(m[None, None], size=(size, size), mode='nearest')
            x = (x - MEAN) / STD                                                                                      # 0 after normalising = ImageNet mean grey
            batch['full'].append(x); batch['background'].append(x * (1 - ms)); batch['animal'].append(x * ms)
            batch['mask'].append((ms.repeat(1, 3, 1, 1) - MEAN) / STD)                                                # white shape on black
        for v in V:
            V[v].append(vit(torch.cat(batch[v]).half()).float().cpu().numpy())
        print(min(i + 8, len(P)), 'of', len(P), flush=True)
pd.DataFrame(rows).to_csv(out + '.csv', index=False)
np.savez(out + '.npz', ids=P.id.values, masks64=np.stack(M64), **{v: np.concatenate(V[v]) for v in V})
'''
open(f'{WORK}/worker.py', 'w').write(WORKER)
n_work = max(1, min(2, NGPU)); procs, outs = [], []
for g, part in enumerate(np.array_split(np.arange(len(M)), n_work)):
    pf, of = f'{WORK}/part{g}.csv', f'{WORK}/out{g}'
    M.iloc[part][['id', 'path']].to_csv(pf, index=False); outs.append(of)
    procs.append(subprocess.Popen([sys.executable, f'{WORK}/worker.py', pf, of, ENC, str(SIZE), ANIMALS, str(MIN_SCORE), str(GROW)],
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
E = [np.load(o + '.npz', allow_pickle=True) for o in outs]
ids = np.concatenate([e['ids'] for e in E]); assert list(ids) == list(M.id), 'embedding order differs from the manifest'
FEAT = {f'dino_{v}': np.concatenate([e[v] for e in E]) for v in ('full', 'background', 'animal', 'mask')}
MK = pd.concat([pd.read_csv(o + '.csv') for o in outs], ignore_index=True)
assert list(MK.id) == list(M.id)
M = M.merge(MK, on='id')
M64 = np.concatenate([e['masks64'] for e in E])
M[['id', 'source', 'label', 'split', 'animal_found', 'mask_share', 'n_masks', 'best_score', 'coco_class']].to_csv(f'{OUT}/masks.csv', index=False)
np.savez_compressed(f'{OUT}/masks_64.npz', ids=ids, masks=M64)
np.savez_compressed(f'{OUT}/features.npz', ids=ids, **FEAT)
print(M.groupby('label').agg(found=('animal_found', 'mean'), share_mean=('mask_share', 'mean')).round(3))
save('animal masks and DINOv2 embeddings of 4 views')

# %% 4. Mask sheet to check by eye (48 random photos, animal tinted red, outline of the removed area)
rng = np.random.default_rng(SEED); pick = rng.choice(len(M), 48, replace=False); tiles = []
for j in pick:
    im = Image.open(M.path[j]).convert('RGB'); im.thumbnail((256, 256))
    m = Image.fromarray((M64[j] * 255).astype(np.uint8)).resize(im.size, Image.NEAREST)
    red = Image.new('RGB', im.size, (200, 30, 30)); im = Image.composite(Image.blend(im, red, 0.45), im, m)
    t = Image.new('RGB', (256, 280), 'white'); t.paste(im, (0, 0))
    ImageDraw.Draw(t).text((4, 260), f"{M.id[j]} {M.label[j]} {M.source[j][:12]} share {M.mask_share[j]:.2f}", fill='black')
    tiles.append(t)
sheet = Image.new('RGB', (256 * 8, 280 * 6), 'white')
for k, t in enumerate(tiles): sheet.paste(t, ((k % 8) * 256, (k // 8) * 280))
sheet.save(f'{OUT}/mask_sheet.jpg', quality=85)

# %% 5. Probes on the photos with an animal found (5% to 90% of the photo)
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

use = ((M.animal_found == 1) & M.mask_share.between(MIN_SHARE, MAX_SHARE)).values
tr, va, te = use & (M.split == 'train').values, use & (M.split == 'val').values, use & (M.split == 'test').values
G = M.split_group.astype(str).values; y = M.label.values
ex = use & (M.split == 'external').values; is_col = (M.collage == 1).values
FEAT['mask_share'] = M[['mask_share']].values.astype(float)            # how much of the photo is animal, a number alone
coverage = M.assign(used=use).groupby(['split', 'label']).agg(photos=('id', 'size'), animal_found=('animal_found', 'sum'), used=('used', 'sum'))
print(coverage)
rows, per_src, preds = [], [], {}
for f, X in FEAT.items():
    clf = probe().fit(X[tr], y[tr])
    evs = [(nm, m) for nm, m in (('val', va), ('test', te), ('external', ex), ('test_no_collage', te & ~is_col)) if m.any()]
    for nm, m in evs:
        p = clf.predict(X[m]); rows.append({'test': 'class', 'feature': f, 'eval': nm, **scores(y[m], p, G[m])})
        if nm == 'test': preds[f] = p
    print(f, {r['eval']: r['bal_acc'] for r in rows[-len(evs):]}, f'| {time.time() - T0:.0f} s', flush=True)
te_idx = np.flatnonzero(te)
for s, g in M[te].groupby('source'):
    if g.label.nunique() < 2 or len(g) < 10: continue
    sel = np.isin(te_idx, np.flatnonzero(te & (M.source == s).values))
    for f, p in preds.items():
        per_src.append({'source': s, 'feature': f, 'classes_in_source': ','.join(sorted(g.label.unique())), **scores(y[te_idx[sel]], p[sel], G[te_idx[sel]])})
R = pd.DataFrame(rows); PS = pd.DataFrame(per_src)
R.to_csv(f'{OUT}/probe_results.csv', index=False); PS.to_csv(f'{OUT}/per_source.csv', index=False)
print(R[R['eval'] == 'test'][['feature', 'n', 'chance', 'bal_acc', 'ba_lo', 'ba_hi']].to_string(index=False))

# %% 6. Summary and save
def ver(m):
    from importlib.metadata import version
    try: return version(m)
    except Exception: return 'not installed'
def get(feature, ev='test'):
    x = R[(R.feature == feature) & (R['eval'] == ev)]
    return None if x.empty else {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in x.iloc[0][['n', 'chance', 'bal_acc', 'ba_lo', 'ba_hi', 'macro_f1']].items()}
summ = {'photos': len(M), 'animal_found_per_class': {c: round(float(g.animal_found.mean()), 4) for c, g in M.groupby('label')},
        'mask_share_mean_per_class': {c: round(float(g.mask_share[g.animal_found == 1].mean()), 4) for c, g in M.groupby('label')},
        'used_in_probes_per_split_and_class': {f'{s}/{c}': int(n) for (s, c), n in coverage.used.items()},
        'class_test': {f: get(f) for f in FEAT},
        'class_external': {f: get(f, 'external') for f in FEAT}, 'class_test_no_collage': {f: get(f, 'test_no_collage') for f in FEAT},
        'collages_per_split': {s: int(n) for s, n in M[M.collage == 1].split.value_counts().items()},
        'detector': f'torchvision maskrcnn_resnet50_fpn_v2 COCO, classes {ANIMALS}, score >= {MIN_SCORE}, mask grown by {GROW:.0%} of the short side',
        'encoder': f'{ENC}, {SIZE} px, frozen, whole photo squeezed to a square',
        'photos_in_probes': f'animal found and mask share {MIN_SHARE} to {MAX_SHARE}',
        'probe': 'StandardScaler + LogisticRegression C=1, class_weight balanced, trained on train, scored on val and test',
        'ci': f'95% bootstrap over split_group, {N_BOOT} draws', 'gpus': NGPU, 'workers': n_work, 'seconds': round(time.time() - T0),
        **{m: ver(m) for m in ('torch', 'torchvision', 'timm', 'scikit-learn')},
        'note': 'Masks from a COCO model, UNVERIFIED until checked on mask_sheet.jpg. Read background against mask (the shape alone): the background view still shows the hole. Class names UNVERIFIED.'}
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1, default=str); print(json.dumps(summ, indent=1, default=str))
save('background-only probes and mask sheet')
