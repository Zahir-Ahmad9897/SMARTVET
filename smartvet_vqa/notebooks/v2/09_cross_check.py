# %% [markdown]
# # Notebook 09: copy cross-check of new photo sources against the project photos (embedding rule)
# **Settings:** GPU **T4 x2**, Internet ON, Kaggle Secret `ROBOFLOW_API_KEY` (optional: without it the Roboflow sets in `ROBOFLOW` are skipped), Kaggle Secret `HF_TOKEN` (can read and write `zahir9897/smartvet-sg-results`, can read `zahir9897/cattle-lsd-fmd-vqa`). Run with **Save Version -> Save & Run All (Commit)**. About 30 minutes.
#
# **What it does:** the copy rule of notebook 08 (same file, image hash, and rotation-aware DINOv2 similarity >= 0.93) on all 2,317 project photos plus the new photos that passed the hash check on the computer (`tools/cross_check.py`). No training.
#
# **Input:** `smartvet-sg-results/nb09_cross_check_v1/input/` (`pack.zip` + `manifest.csv`, made by `tools/cross_check_pack.py`), the Mendeley field set `ggpwpscjvm` and the Roboflow sets, both downloaded on Kaggle, and the project photos (`cattle-lsd-fmd-vqa`, tag `v1-qwen-2317`).
#
# **Output** (saved to `smartvet-sg-results/nb09_cross_check_v1/` after each stage): `images.csv` (one row per photo with its copy group), `pairs.csv` (linked pairs), `nearest.csv` (for each new photo: the most similar project photo and the most similar other new photo), `threshold_sensitivity.csv`, `emb_upright.npy`, `downloaded_new.zip` (Roboflow and Mendeley photos that are not copies of project photos, full size).
#
# **Two GPUs:** the photos are split in two halves, one DINOv2 copy per GPU.
#
# **Honesty:** class names of the new photos come from folder names (UNVERIFIED). A linked pair is a model judgement; the 0.93 rule was hand-checked on 80 pairs of the project photos only.

# %% 1. Setup
import os, sys, io, json, glob, time, zipfile, subprocess, threading, random
os.environ['SMARTVET_WORK'] = '/tmp/smartvet'      # downloaded photo sets go here, not into the saved notebook output
subprocess.run('pip install -q timm imagehash', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
from kaggle_secrets import UserSecretsClient
r = subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], capture_output=True, text=True)
assert r.returncode == 0, 'git clone failed (Internet ON? repo public?): ' + r.stderr[-300:]
sys.path.insert(0, '/kaggle/working/SMARTVET/smartvet_vqa')
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')

import numpy as np, pandas as pd, torch
from huggingface_hub import HfApi, hf_hub_download
from smartvet.eval import leak
from smartvet.model.feats import TokenEncoder, RotDS, rotation_similarity
from smartvet.model.data import transforms
random.seed(42); np.random.seed(42); torch.manual_seed(42)

HF_OUT, HF_DIR = 'zahir9897/smartvet-sg-results', 'nb09_cross_check_v1'
DATA, DATA_TAG = 'zahir9897/cattle-lsd-fmd-vqa', 'v1-qwen-2317'
HASH_THR, SIM_THR, SIZE = 6, 0.93, 252
PACKS = ['pack.zip', 'pack2.zip']                  # packs uploaded from the computer (photos that passed the hash check there)
MENDELEY = []                                      # Mendeley Data sets to download here on Kaggle. Empty: Mendeley refused the Kaggle server (403, 2026-12-11), so the field set ggpwpscjvm comes in pack2.zip
# Roboflow Universe sets downloaded here on Kaggle (no upload from the computer). Needs the Kaggle secret ROBOFLOW_API_KEY.
# name: (workspace, project, class name for all its photos or '' = take it from the folder name). Empty dict = skip.
ROBOFLOW = {'rf_fmd_moaz': ('moaz-ahmen', 'foot-and-mouth-disease-mfuiw', 'FMD'),
            'rf_cattle_rohan': ('mdzillur-rahaman-rohan', 'cattle_disease-detection', 'mixed'),   # several classes in one set: the class of a photo is not read here
            'rf_lsdv': ('lsdv-detection', 'lsdv-detection', 'mixed')}                              # a set that fails to download is logged and skipped
WORK, OUT = '/tmp/nb09', '/kaggle/working/nb09_out'
os.makedirs(WORK + '/internal', exist_ok=True); os.makedirs(OUT, exist_ok=True)
api = HfApi(token=os.environ['HF_TOKEN']); T0 = time.time()
def save(msg):
    api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo=HF_DIR, commit_message=f'nb09: {msg}')
    print(f'saved to HF: {msg} | {time.time() - T0:.0f} s')
print('GPUs:', torch.cuda.device_count())

# %% 2. Photos: project (2,317) + new pack
rows = []
for part in ['train', 'validation', 'test']:
    f = hf_hub_download(DATA, f'data/{part}-00000-of-00001.parquet', repo_type='dataset', revision=DATA_TAG, token=os.environ['HF_TOKEN'])
    df = pd.read_parquet(f, columns=['id', 'disease', 'image'])
    for pid, d, im in zip(df.id, df.disease, df.image):
        p = f'{WORK}/internal/{pid}.jpg'; open(p, 'wb').write(im['bytes']); rows.append((pid, 'internal', d, '', p))
packs = [f'{HF_DIR}/input/{f}' for f in PACKS]
mans = []
for f in packs:
    mans.append(pd.read_csv(hf_hub_download(HF_OUT, f.replace('pack', 'manifest').replace('.zip', '.csv'), repo_type='model', token=os.environ['HF_TOKEN']), keep_default_na=False))
    zipfile.ZipFile(hf_hub_download(HF_OUT, f, repo_type='model', token=os.environ['HF_TOKEN'])).extractall(WORK + '/new')
man = pd.concat(mans, ignore_index=True); assert man.id.is_unique, 'the packs share photo ids'
print('packs:', [os.path.basename(f) for f in packs], '| new photos:', len(man))
for pid, s, c, rel in zip(man.id, man.source, man['class'], man.rel): rows.append((pid, s, c, rel, f'{WORK}/new/img/{pid}.jpg'))

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp'); DL_LOG = {}
from smartvet.data.external import download_mendeley
for ds in MENDELEY:                                # class = name of the folder that holds the photo
    try:
        root = str(download_mendeley(ds)); files = sorted(p for p in glob.glob(root + '/**/*', recursive=True) if p.lower().endswith(IMG_EXT))
        for k, p in enumerate(files): rows.append((f'mendeley_{ds}_{k:05d}', f'mendeley_{ds}', os.path.basename(os.path.dirname(p)), os.path.relpath(p, root), p))
        DL_LOG[f'mendeley_{ds}'] = {'photos': len(files)}; print(f'mendeley_{ds}:', len(files), 'photos')
    except Exception as e:
        DL_LOG[f'mendeley_{ds}'] = {'error': f'{type(e).__name__}: {e}'[:300]}; print(f'mendeley_{ds} FAILED:', DL_LOG[f'mendeley_{ds}']['error'])

# Roboflow sets: the version with the fewest photos is taken (the raw one; other versions add augmented copies).
# A Roboflow file is named <original name>.rf.<hash>.jpg, so augmented versions of one photo share the part before '.rf.': one is kept.
import requests, re
RF_LOG = {}
try: RF_KEY = (UserSecretsClient().get_secret('ROBOFLOW_API_KEY') or '').strip()
except Exception: RF_KEY = ''
if ROBOFLOW and not RF_KEY: print('no Kaggle secret ROBOFLOW_API_KEY: the Roboflow sets are skipped')
for name, (ws, proj, cls) in (ROBOFLOW.items() if RF_KEY else []):
    try:
        info = requests.get(f'https://api.roboflow.com/{ws}/{proj}', params={'api_key': RF_KEY}, timeout=60).json()
        vers = info.get('versions', []); assert vers, f'no versions listed: {str(info)[:200]}'
        ver = min(vers, key=lambda v: v.get('images', 10**9)); vid = str(ver['id']).split('/')[-1]
        link = None
        for fmt in ['folder', 'coco']:
            ex = requests.get(f'https://api.roboflow.com/{ws}/{proj}/{vid}/{fmt}', params={'api_key': RF_KEY}, timeout=120).json()
            link = (ex.get('export') or {}).get('link')
            if link: break
        assert link, f'no download link: {str(ex)[:200]}'
        dst = f'{WORK}/rf/{name}'; os.makedirs(dst, exist_ok=True)
        zipfile.ZipFile(io.BytesIO(requests.get(link, timeout=600).content)).extractall(dst)
        files = sorted(p for p in glob.glob(dst + '/**/*', recursive=True) if p.lower().endswith(IMG_EXT))
        seen, k = set(), 0
        for p in files:
            stem = re.split(r'\.rf\.', os.path.basename(p))[0]
            if stem in seen: continue
            seen.add(stem); rel = os.path.relpath(p, dst)
            rows.append((f'{name}_{k:05d}', name, cls or os.path.basename(os.path.dirname(p)), rel, p)); k += 1
        RF_LOG[name] = {'project': f'{ws}/{proj}', 'version': vid, 'format': fmt, 'files': len(files), 'kept_one_per_original': k,
                        'versions_listed': {str(v['id']).split('/')[-1]: v.get('images') for v in vers}, 'license': (info.get('project') or {}).get('license')}
        print(name, RF_LOG[name])
    except Exception as e:
        RF_LOG[name] = {'project': f'{ws}/{proj}', 'error': f'{type(e).__name__}: {e}'[:300]}; print(name, 'FAILED:', RF_LOG[name]['error'])
T = pd.DataFrame(rows, columns=['id', 'source', 'class', 'rel', 'path'])
assert all(os.path.exists(p) for p in T.path), 'a photo file is missing'
it = (T.source == 'internal').values
print(T.groupby('source').size().to_string(), '| total', len(T))

# %% 3. File hashes and image hashes
md5 = [leak.md5_file(p) for p in T.path]
hp = leak.hash_pairs(T.path.values, HASH_THR)
print('near-copy pairs (image hash):', len(hp), f'| {time.time() - T0:.0f} s')

# %% 4. Rotation-aware DINOv2 embeddings on both GPUs
ANGLES = tuple(range(0, 360, 30))
@torch.no_grad()
def embed(dev, paths, out, k):
    vit = TokenEncoder('dinov2_b', size=SIZE).to(dev).eval(); res = []
    dl = torch.utils.data.DataLoader(RotDS(paths, ANGLES, transforms(SIZE)), batch_size=16, num_workers=2)
    for x in dl:
        b, v = x.shape[:2]
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev != 'cpu'):
            e = vit.m(x.flatten(0, 1).to(dev, non_blocking=True))
        res.append(torch.nn.functional.normalize(e.float(), dim=-1).view(b, v, -1).half().cpu())
    out[k] = torch.cat(res); del vit
n_gpu = torch.cuda.device_count(); devs = [f'cuda:{g}' for g in range(n_gpu)] or ['cpu']
parts = np.array_split(np.arange(len(T)), len(devs)); res = {}
th = [threading.Thread(target=embed, args=(d, T.path.values[ix], res, k)) for k, (d, ix) in enumerate(zip(devs, parts))]
[t.start() for t in th]; [t.join() for t in th]
assert len(res) == len(devs), 'an embedding worker failed (see the error above)'
EMB = torch.cat([res[k] for k in range(len(devs))]); torch.cuda.empty_cache()
np.save(f'{OUT}/emb_upright.npy', EMB[:, 0].numpy())
print('embeddings', tuple(EMB.shape), 'on', devs, f'| {time.time() - T0:.0f} s')

# %% 5. Similarity, pairs, copy groups
SIM = rotation_similarity(EMB)
sens = []
for thr in [0.90, SIM_THR, 0.96]:
    i, j = np.where(np.triu(SIM >= thr, 1))
    P = leak.pair_table(md5, hp, (i, j, SIM[i, j])); g = leak.groups_from_pairs(T.id.values, P.i, P.j)
    col = 'dup_group' if thr == SIM_THR else 'dup_group_s%03d' % round(100 * thr)
    T[col] = g
    if thr == SIM_THR: PAIRS = P
    new_g = set(g[~it]) - set(g[it])
    sens.append({'similarity_threshold': thr, 'pairs': len(P), 'groups_all': len(set(g)), 'groups_internal': len(set(g[it])),
                 'new_photos': int((~it).sum()), 'new_photos_linked_to_internal': int(pd.Series(g[~it]).isin(set(g[it])).sum()),
                 'new_groups_not_linked_to_internal': len(new_g)})
S = pd.DataFrame(sens); S.to_csv(f'{OUT}/threshold_sensitivity.csv', index=False); print(S.to_string(index=False))

# for every new photo: most similar project photo and most similar other new photo
ii, nn = np.where(it)[0], np.where(~it)[0]
a = SIM[np.ix_(nn, ii)]; b = SIM[np.ix_(nn, nn)]
N = pd.DataFrame({'id': T.id.values[nn], 'source': T.source.values[nn], 'class': T['class'].values[nn],
                  'best_internal': T.id.values[ii[a.argmax(1)]], 'sim_internal': a.max(1).round(4),
                  'best_new': T.id.values[nn[b.argmax(1)]], 'sim_new': b.max(1).round(4)})
N.to_csv(f'{OUT}/nearest.csv', index=False)
PAIRS['id_i'], PAIRS['id_j'] = T.id.values[PAIRS.i], T.id.values[PAIRS.j]
PAIRS.to_csv(f'{OUT}/pairs.csv', index=False)
T.drop(columns='path').to_csv(f'{OUT}/images.csv', index=False)

# %% 6. Summary and save
g = T.dup_group.values; linked = pd.Series(g).isin(set(g[it])).values
new = T[~it & ~linked]
summ = {'photos_internal': int(it.sum()), 'photos_new': int((~it).sum()), 'rule': f'md5, image hash <= {HASH_THR}, rotation-aware DINOv2-B similarity >= {SIM_THR}',
        'new_linked_to_internal': int((~it & linked).sum()), 'new_not_linked': len(new), 'new_unique_groups': int(new.dup_group.nunique()),
        'new_unique_groups_per_source_class': {f'{s}/{c}': int(x.dup_group.nunique()) for (s, c), x in new.groupby(['source', 'class'])},
        'gpus': devs, 'seconds': round(time.time() - T0),
        'note': 'A group that holds photos of two sources is counted under each of them. Class names of new photos come from folder names (UNVERIFIED).'}
summ['roboflow'] = RF_LOG; summ['downloads'] = DL_LOG
rf_new = T[(T.source.str.startswith('rf_') | T.source.str.startswith('mendeley_g')) & ~linked]   # photos downloaded here with no copy among the project photos: kept at full size
if len(rf_new):
    with zipfile.ZipFile(f'{OUT}/downloaded_new.zip', 'w', zipfile.ZIP_STORED) as z:
        for pid, p in zip(rf_new.id, rf_new.path): z.write(p, f'img/{pid}{os.path.splitext(p)[1].lower()}')
    summ['downloaded_new_photos_saved'] = len(rf_new)
# second look at the final list: one photo per copy group (a project photo first), then every kept photo against every other kept photo
order = np.lexsort((np.arange(len(T)), ~it)); keep = np.sort(order[np.unique(g[order], return_index=True)[1]])
K = SIM[np.ix_(keep, keep)]; ki, kj = np.where(np.triu(K >= 0.90, 1)); ks = K[ki, kj]
hset = {(min(a, b), max(a, b)) for a, b in zip(PAIRS.i, PAIRS.j)}
B = pd.DataFrame({'a': T.id.values[keep[ki]], 'b': T.id.values[keep[kj]], 'sim': ks.round(4), 'source_a': T.source.values[keep[ki]], 'source_b': T.source.values[keep[kj]],
                  'class_a': T['class'].values[keep[ki]], 'class_b': T['class'].values[keep[kj]]}).sort_values('sim', ascending=False)
B[B.sim < SIM_THR].to_csv(f'{OUT}/verify_borderline.csv', index=False)
summ['final_list_check'] = {'photos_kept': len(keep), 'kept_internal': int(it[keep].sum()), 'kept_new': int((~it[keep]).sum()),
                            f'pairs_at_or_above_{SIM_THR}': int((ks >= SIM_THR).sum()), 'linked_pairs_of_any_kind': sum((keep[a], keep[b]) in hset for a, b in zip(ki, kj)),
                            f'pairs_0.90_to_{SIM_THR}': int((ks < SIM_THR).sum()), 'photos_in_such_a_pair': int(len(set(B[B.sim < SIM_THR].a) | set(B[B.sim < SIM_THR].b))),
                            'highest_similarity_left': float(np.triu(K, 1).max().round(4)),
                            'note': 'Both pair counts at or above the rule must be 0. Pairs from 0.90 up to the rule are for a hand check (verify_borderline.csv).'}
assert summ['final_list_check'][f'pairs_at_or_above_{SIM_THR}'] == 0, 'a copy pair is still inside the final list'
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1); print(json.dumps(summ, indent=1))
save('copy groups of project + new photos')
