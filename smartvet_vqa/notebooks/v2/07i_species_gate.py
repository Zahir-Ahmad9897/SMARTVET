# %% [markdown]
# # Notebook 07i (v2): species gate (which animal is this?) + photo quality check, for the phone
# **Settings:** GPU **T4 x2**, Internet ON, Kaggle Secret `HF_TOKEN`. Run with **Save Version -> Save & Run All (Commit)**. Results: HF `smartvet-sg-results/nb07i_v2` (gate pack: `nb07i_v2/gate_pack_v1.zip`). v1 results stay in `nb07i`.
#
# **v2 changes (after v1: 9-16% of external cattle wrongly rejected, no method eligible):** external cattle use the fixed 07c-D split (`nb07c_D/splits_external.csv`, split_0): 1/4 training (ext_fit), 1/4 cut-offs (ext_cal), **1/2 test only (ext_test)**.
#
# **Add these Kaggle datasets as inputs** (right panel -> Add Input; if one is missing the notebook tries `kagglehub`):
# `iamsouravbanerjee/animal-image-dataset-90-different-animals`, `prasunroy/natural-images`, `puneet6060/intel-image-classification`, `akrsnv/horses-and-camels`, `tolgahayit/water-buffalo-dataset`.
#
# **Why:** the phone model only knows FMD / LSD / Healthy cattle, so a human photo came out as "possible LSD". The gate runs first and answers *which animal is this* (open set): cattle, buffalo, goat, sheep, horse, donkey, camel, pig, dog, cat, other animal, person, scene/object, or **unknown**. A settings file (`configs/gate/species.json`) decides what happens: cattle -> cattle disease pack, buffalo -> cattle pack with a warning, other animals -> "not supported yet", person / scene / unknown -> "take a new photo". **New species later = new photos + config, no code change.**
#
# **Decision (same code in the notebook, the tests and the phone, `smartvet/gate.py`):** class = arg-max of a small linear head (or zero-shot text similarity); accepted only if the photo is close enough to stored examples (16 centroids per class) of that class, else **unknown**. Cut-offs from validation photos: cattle keeps 99% (false-reject target 1%), other classes 95%.
#
# **Compared:** MobileNetV4-Conv-S / -M (ImageNet, phone-size) + head; MobileCLIP + head; MobileCLIP zero-shot (prompts, no training) — v2 takes the first of MobileCLIP2-S0 / MobileCLIP-S0 / -S1 / MobileCLIP2-S2 / -S2 that open_clip has; CLIP ViT-B/32 zero-shot (**reference only, too big for the phone**); app 0.6 interim rule (SSDLite: no cow box + sure large other object -> reject).
#
# **Test sets:** cattle: internal test (by body region and disease) + the ext_test half of every external source (never trained on, cut-offs not fitted on it); buffalo: 2 animals never seen in training; other species and person/scene photos; **unseen junk** never used in training (12 animal classes, look-alike animals antelope / deer / reindeer / okapi — v2 trains bison / rhino / hippo / boar as "other animal", so look-alike numbers are NOT comparable with v1, flowers, fruit, glacier, sea, synthetic documents / phone screens / blank and noise images).
#
# **Choice rule (fixed before results):** eligible = phone-size (ONNX <= 50 MB, estimated from parameters) AND cattle false-reject <= 2% on internal test AND <= 3% mean over external sources. Among eligible: lowest share of unseen junk + look-alikes + people sent to the cattle pack; within 1 point -> highest share of unseen junk rejected; within 2 points -> smaller model.
#
# **Provisional export (added after v2):** if no method meets the rule, the gate pack is still exported with `status: provisional` = the phone-size method with internal cattle false-reject <= 2% that sends the least junk / look-alikes / people to the cattle pack. Reason: without a gate the app calls a human photo "possible LSD". Its external false-reject is reported in `gate.json`.
#
# **Photo quality (measure only):** dark / bright / blurry cut-offs from training cattle photos (internal + ext_fit), v2: set so that at most 1% of them is flagged (v1: 1st / 99th percentile flagged 6% of good test photos); detection rate measured on SYNTHETIC blur / dark / bright copies (no real labelled poor-quality photos exist yet).
#
# **Honest limits:** labels of public sets come from folder names (UNVERIFIED); buffalo photos are faces of 8 animals on one farm; Kaggle CPU time is a reference only, phone time must be measured in the app. **Time:** about 1-1.5 h (estimate).

# %% [markdown]
# ## Cell 1: Setup

# %% 1. Setup
import os, sys, json, subprocess, time, glob, hashlib, shutil, zipfile, random
subprocess.run('pip install -q -U timm open_clip_torch && pip install -q imagehash onnx onnxruntime kagglehub', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], check=True)
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
subprocess.run(f'cd {ROOT} && python -m pytest -q tests', shell=True)
assert subprocess.run(f'cd {ROOT} && python -m pytest -q tests/test_gate.py', shell=True).returncode == 0, 'gate tests failed'
OUT = '/kaggle/working/results07i'; HF_DIR = 'nb07i_v2'; PACK = f'{OUT}/gate_pack_v1'
os.makedirs(f'{PACK}/check_images', exist_ok=True); os.makedirs(f'{OUT}/sheets', exist_ok=True)
SEED = 0; K_CENT = 16; MAX_PER_CLASS = 400; ONNX_MAX_MB = 50
random.seed(SEED)
import numpy as np, pandas as pd, torch
np.random.seed(SEED)
from huggingface_hub import HfApi, hf_hub_download
api = HfApi(token=os.environ['HF_TOKEN'])
HF_OUT = 'zahir9897/smartvet-sg-results'
def save_to_hf(msg, folder=OUT, ignore=('gate_pack_v1/*', 'synthetic/*', 'feats/*', 'feat_cache/*')):
    for attempt in range(3):
        try:
            api.upload_folder(folder_path=folder, repo_id=HF_OUT, repo_type='model', path_in_repo=HF_DIR, commit_message=msg,
                              ignore_patterns=list(ignore)); print('saved to HF:', msg); return
        except Exception as e:
            print('HF upload failed, retrying:', e); time.sleep(30)
T0 = time.time()
def elapsed(): return f'{(time.time() - T0) / 60:.1f} min'
NGPU = torch.cuda.device_count(); print('GPUs:', NGPU, [torch.cuda.get_device_name(i) for i in range(NGPU)])
from smartvet.gate import (load_gate_config, l2n, class_centroids, centroid_sims, fit_s_min, decide, route, goes_to, wilson, softmax)
CFG = load_gate_config(); CLASSES = CFG['species']; CI = {c: i for i, c in enumerate(CLASSES)}; NC = len(CLASSES)
print('classes:', CLASSES)

# %% [markdown]
# ## Cell 2: Photos. Cattle (internal + external), public animal / person / scene sets, buffalo, synthetic junk. Near-duplicates kept in one split.

# %% 2. Data
from smartvet.data.load import load_internal
from smartvet.data.external import load_external
from smartvet.data.dedup import find_groups
from PIL import Image, ImageDraw, ImageFilter
IMG = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
def find_input(slug):
    name = slug.split('/')[1]
    for d in [f'/kaggle/input/{name}'] + glob.glob(f'/kaggle/input/*/{name}') + glob.glob(f'/kaggle/input/*/*/{name}'):
        if os.path.isdir(d): return d
    try:
        import kagglehub; return kagglehub.dataset_download(slug)
    except Exception as e:
        print(f'MISSING input {slug}: {type(e).__name__} {e} -> its photos are skipped'); return None
def images(root): return sorted(p for p in glob.glob(f'{root}/**/*', recursive=True) if p.lower().endswith(IMG)) if root else []
def sample(lst, n, seed=SEED): lst = sorted(lst); random.Random(seed).shuffle(lst); return lst[:n]

R = []   # one row per photo: path, species (true), source, role (pool / test_only / lookalike), split ('' = assign by group), region, disease, ood_group, ext (external cattle)
def add(path, species, source, role='pool', split='', region='', disease='', ood='', ext=False):
    R.append(dict(path=path, species=species, source=source, role=role, split=split, region=region, disease=disease, ood_group=ood, ext=ext))

# A. cattle, internal (same split as all 07c notebooks)
df = load_internal()
sp = pd.read_csv(hf_hub_download('zahir9897/smartvet-cnn-baselines', 'results/splits.csv', token=os.environ['HF_TOKEN']))
df = df.drop(columns=['region']).merge(sp[['id', 'split_clean', 'region']], on='id', how='inner')
for r in df.itertuples(): add(r.path, 'cattle', 'internal', split=r.split_clean, region=str(r.region), disease=r.disease)
# B. cattle, external sources: fixed 07c-D split_0 -> ext_fit = training, ext_cal = cut-offs, ext_test = test only. Photos not in the saved split = test only.
ext = load_external({})
SPL = pd.read_csv(hf_hub_download(HF_OUT, 'nb07c_D/splits_external.csv', token=os.environ['HF_TOKEN']))[['id', 'split_0']]
ext = ext.merge(SPL, on='id', how='left'); ext['split_0'] = ext.split_0.fillna('ext_test')
print('external cattle by 07c-D split_0:', ext.split_0.value_counts().to_dict(), '| not in the saved split (-> test):', int((~ext.id.isin(SPL.id)).sum()))
EXT_MAP = {'ext_fit': ('pool', 'train'), 'ext_cal': ('pool', 'val'), 'ext_test': ('test_only', 'test')}
for r in ext.itertuples():
    role, s = EXT_MAP[r.split_0]; add(r.path, 'cattle', str(r.source), role=role, split=s, disease=r.disease, ext=True)
# C. 90 animals (Google images)
A90 = {'cow': 'cattle', 'ox': 'cattle', 'goat': 'goat', 'sheep': 'sheep', 'horse': 'horse', 'donkey': 'donkey', 'pig': 'pig', 'dog': 'dog', 'cat': 'cat'}
# v2: v1 sent 21% of look-alikes to the cattle pack -> these 4 are TRAINED as other_animal; 4 different look-alikes stay test only (honest test)
LOOK_TRAIN = ['bison', 'rhinoceros', 'hippopotamus', 'boar']
LOOK = ['antelope', 'deer', 'reindeer', 'okapi']
a90 = images(find_input('iamsouravbanerjee/animal-image-dataset-90-different-animals'))
names = sorted({os.path.basename(os.path.dirname(p)).lower() for p in a90})
print('look-alikes trained:', [n for n in LOOK_TRAIN if n in names], '| look-alikes test only:', [n for n in LOOK if n in names])
rest = [n for n in names if n not in A90 and n not in LOOK and n not in LOOK_TRAIN]
HELD = sorted(random.Random(SEED).sample(rest, min(12, len(rest))))          # unseen animal classes: test only
print('animal classes held out (never trained on):', HELD)
for p in a90:
    n = os.path.basename(os.path.dirname(p)).lower()
    if n in A90: add(p, A90[n], 'animals90')
    elif n in LOOK: add(p, 'lookalike', 'animals90', role='lookalike', split='test', ood='lookalike:' + n)
    elif n in HELD: add(p, 'unknown', 'animals90', role='test_only', split='test', ood='unseen_animal:' + n)
    else: add(p, 'other_animal', 'animals90')
# D. natural images (person, vehicles, cat, dog; flower and fruit = unseen)
NAT = {'person': 'person', 'airplane': 'scene_object', 'car': 'scene_object', 'motorbike': 'scene_object', 'cat': 'cat', 'dog': 'dog'}
nat = images(find_input('prasunroy/natural-images'))
by = {}
for p in nat: by.setdefault(os.path.basename(os.path.dirname(p)).lower(), []).append(p)
for n, ps in sorted(by.items()):
    for p in sample(ps, 300):
        if n in NAT: add(p, NAT[n], 'natural_images')
        elif n in ('flower', 'fruit'): add(p, 'unknown', 'natural_images', role='test_only', split='test', ood='unseen_object:' + n)
# E. scenes (glacier and sea = unseen)
SCN = {'buildings', 'street', 'forest', 'mountain'}
scn = images(find_input('puneet6060/intel-image-classification'))
scn = [p for p in scn if 'seg_pred' not in p]
by = {}
for p in scn: by.setdefault(os.path.basename(os.path.dirname(p)).lower(), []).append(p)
for n, ps in sorted(by.items()):
    for p in sample(ps, 250):
        if n in SCN: add(p, 'scene_object', 'intel_scenes')
        elif n in ('glacier', 'sea'): add(p, 'unknown', 'intel_scenes', role='test_only', split='test', ood='unseen_scene:' + n)
# F. camels (and more horses)
for p in images(find_input('akrsnv/horses-and-camels')):
    low = p.lower()
    if 'camel' in low: add(p, 'camel', 'horses_camels')
    elif 'horse' in low: add(p, 'horse', 'horses_camels')
# G. water buffalo: 8 animals, split BY ANIMAL (0-4 train, 5 val, 6-7 test); raw photos only
broot = find_input('tolgahayit/water-buffalo-dataset')
R_buf = [p for p in images(broot) if 'RAW_IMAGES' in p and os.path.basename(os.path.dirname(p)).isdigit()]
by = {}
for p in R_buf: by.setdefault(int(os.path.basename(os.path.dirname(p))), []).append(p)
for aid, ps in sorted(by.items()):
    for p in sample(ps, 60):
        add(p, 'buffalo', 'water_buffalo', split='train' if aid <= 4 else 'val' if aid == 5 else 'test', ood=f'buffalo_id:{aid}')
# H. synthetic junk (test only): document pages, phone screens, blank / gradient, noise
SYN = f'{OUT}/synthetic'; os.makedirs(SYN, exist_ok=True)
rng = np.random.default_rng(SEED)
WORDS = 'the of and farm report total price date name page section animal clinic order phone address amount note'.split()
for i in range(40):
    im = Image.new('RGB', (900, 1200), tuple(int(v) for v in rng.integers(225, 256, 3))); d = ImageDraw.Draw(im)
    for y in range(60, 1150, 28): d.text((60, y), ' '.join(rng.choice(WORDS, rng.integers(4, 12))), fill=(20, 20, 20))
    p = f'{SYN}/doc_{i:02d}.jpg'; im.save(p, quality=90); add(p, 'unknown', 'synthetic', role='test_only', split='test', ood='synthetic:document')
for i in range(40):
    im = Image.new('RGB', (720, 1440), tuple(int(v) for v in rng.integers(0, 256, 3))); d = ImageDraw.Draw(im)
    for _ in range(12):
        x0, y0 = int(rng.integers(0, 600)), int(rng.integers(0, 1300))
        d.rectangle([x0, y0, x0 + int(rng.integers(60, 400)), y0 + int(rng.integers(30, 160))], fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
        d.text((x0 + 8, y0 + 8), ' '.join(rng.choice(WORDS, 3)), fill=(255, 255, 255))
    p = f'{SYN}/screen_{i:02d}.jpg'; im.save(p, quality=90); add(p, 'unknown', 'synthetic', role='test_only', split='test', ood='synthetic:screen')
for i in range(20):
    a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3); t = np.linspace(0, 1, 800)[:, None, None]
    arr = (a * (1 - t) + b * t).astype(np.uint8).repeat(800, 1)
    p = f'{SYN}/plain_{i:02d}.jpg'; Image.fromarray(arr).save(p, quality=90); add(p, 'unknown', 'synthetic', role='test_only', split='test', ood='synthetic:plain')
for i in range(20):
    arr = rng.integers(0, 256, (600, 600, 3), dtype=np.uint8)
    p = f'{SYN}/noise_{i:02d}.jpg'; Image.fromarray(arr).save(p, quality=90); add(p, 'unknown', 'synthetic', role='test_only', split='test', ood='synthetic:noise')

D = pd.DataFrame(R).drop_duplicates('path').reset_index(drop=True)
D['id'] = [hashlib.sha1(p.encode()).hexdigest()[:16] for p in D.path]
# cap very large pools per (source, species) so no class dominates (internal cattle kept whole)
keep = []
for (src, spc), g in D.groupby(['source', 'species'], sort=True):
    keep += list(g.index) if (src == 'internal' or g.ext.any() or g.role.iloc[0] != 'pool') else sample(list(g.index), MAX_PER_CLASS)
D = D.loc[sorted(keep)].reset_index(drop=True)
# near-duplicates across ALL sources -> one group; a group never crosses splits
D = find_groups(D, thr=6)
g_int = D[D.source == 'internal'].groupby('dup_group').split.agg(lambda s: 'train' if 'train' in set(s) else sorted(set(s))[0])
ext_dup = D.ext & D.dup_group.isin(set(g_int.index))
print('external cattle photos dropped (duplicate of an internal photo):', int(ext_dup.sum()))
D = D[~ext_dup].reset_index(drop=True)
# a public photo that copies an external cattle photo follows that photo's split (test wins), so nothing leaks into ext_test
g_ext = D[D.ext].groupby('dup_group').split.agg(lambda s: 'test' if 'test' in set(s) else 'val' if 'val' in set(s) else 'train')
def by_group(g):                                    # stable 60 / 20 / 20 split by group name
    h = int(hashlib.md5(g.encode()).hexdigest(), 16) % 100
    return 'train' if h < 60 else 'val' if h < 80 else 'test'
for i in np.where(D.split.eq('') .values)[0]:
    g = D.dup_group.iat[i]
    D.at[i, 'split'] = g_ext[g] if g in g_ext.index else g_int[g] if g in g_int.index else by_group(g)
# public photos that duplicate an internal TRAIN photo go to train as well (no leakage into test)
D.loc[D.dup_group.isin(set(g_int[g_int == 'train'].index)) & D.role.eq('pool') & ~D.ext & ~D.dup_group.isin(set(g_ext.index)), 'split'] = 'train'
assert D[D.ext].groupby('dup_group').split.nunique().max() == 1, 'external duplicate group crosses splits'
D['y'] = D.species.map(CI).fillna(-1).astype(int)
D.to_csv(f'{OUT}/photos.csv', index=False)
print(pd.crosstab(D.species, D.split))
print('test-only junk groups:', D[D.ood_group.str.startswith(('unseen', 'synthetic', 'lookalike'))].ood_group.str.split(':').str[0].value_counts().to_dict())
print('photos:', len(D), '| elapsed', elapsed())

# %% [markdown]
# ## Cell 3: Features from each encoder (both GPUs in parallel). Input = what the phone does: long side <= 1024, then resize short side + centre crop (bilinear), normalise.

# %% 3. Features
import timm, open_clip, torchvision.transforms as T
from concurrent.futures import ThreadPoolExecutor
from smartvet.data.clean import phone_load
ENC = {
    'mnv4_s': dict(kind='timm', name='mobilenetv4_conv_small.e2400_r224_in1k', px=224, phone=True),
    'mnv4_m': dict(kind='timm', name='mobilenetv4_conv_medium.e500_r256_in1k', px=256, phone=True),
    'clip_b32_ref': dict(kind='clip', name=('ViT-B-32', 'laion2b_s34b_b79k'), px=224, phone=False),
}
# MobileCLIP: v1 asked for MobileCLIP-S0, which this open_clip does not have -> take the first small one that exists
MC_PREF = ['MobileCLIP2-S0', 'MobileCLIP-S0', 'MobileCLIP-S1', 'MobileCLIP2-S2', 'MobileCLIP-S2']
AVAIL = open_clip.list_pretrained()
MC = next(((n, t) for p in MC_PREF for n, t in AVAIL if n == p), None)
print('MobileCLIP in this open_clip:', [x for x in AVAIL if 'mobileclip' in x[0].lower()], '-> using', MC)
if MC: ENC['mobileclip'] = dict(kind='clip', name=MC, px=256, phone=True)
# shared code: used inside this notebook (export, Cell 8) AND by the feature program below (one program per encoder)
BUILD_SRC = r"""
import numpy as np, torch, timm, open_clip, torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset
from smartvet.data.clean import phone_load
class PhotoDS(Dataset):
    def __init__(self, paths, tf): self.p, self.tf = list(paths), tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        try: return self.tf(Image.fromarray(phone_load(self.p[i])))
        except Exception: return self.tf(Image.new('RGB', (256, 256)))
def build(name, dev):
    e = ENC[name]
    if e['kind'] == 'timm':
        m = timm.create_model(e['name'], pretrained=True, num_classes=0).eval().to(dev)
        dc = timm.data.resolve_data_config({}, model=m); mean, std = dc['mean'], dc['std']; tok = None; feat = m
    else:
        m, _, pre = open_clip.create_model_and_transforms(e['name'][0], pretrained=e['name'][1])
        m = m.eval().to(dev)
        nz = [t for t in pre.transforms if isinstance(t, T.Normalize)]
        mean, std = (tuple(nz[0].mean), tuple(nz[0].std)) if nz else ((0., 0., 0.), (1., 1., 1.))
        size = getattr(m.visual, 'image_size', e['px']); e['px'] = int(size[0] if isinstance(size, (tuple, list)) else size)   # model's own input size
        tok = open_clip.get_tokenizer(e['name'][0]); feat = m.visual
    tf = T.Compose([T.Resize(e['px'], interpolation=T.InterpolationMode.BILINEAR), T.CenterCrop(e['px']), T.ToTensor(), T.Normalize(mean, std)])
    return m, feat, tf, tok, list(mean), list(std)
"""
exec(BUILD_SRC)
# feature program: runs as its OWN process, so a crash or out-of-memory kills only that encoder, not the notebook, and the error is printed
_FEAT = BUILD_SRC + r"""
import sys, json, time
from torch.utils.data import DataLoader
name, dev, encj, paths_file, promptsj, out = sys.argv[1:7]
ENC = {name: json.loads(encj)}; prompts = json.loads(promptsj); t0 = time.time()
paths = open(paths_file, encoding='utf-8').read().split('\n')
m, feat, tf, tok, mean, std = build(name, dev)
dl = DataLoader(PhotoDS(paths, tf), batch_size=64, num_workers=2)
F = []
with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
    for j, x in enumerate(dl):
        F.append(feat(x.to(dev)).float().cpu())
        if j % 40 == 0: print(f'{name}: {j * 64}/{len(paths)} photos, {(time.time() - t0) / 60:.1f} min', flush=True)
F = torch.cat(F).numpy(); txt = np.zeros(0)
if tok is not None:
    with torch.no_grad():
        Tm = []
        for ps in prompts:
            t = m.encode_text(tok(ps).to(dev)).float(); t = t / t.norm(dim=-1, keepdim=True); Tm.append(t.mean(0))
        txt = torch.stack(Tm).cpu().numpy(); txt = txt / np.linalg.norm(txt, axis=1, keepdims=True)
meta = dict(mean=mean, std=std, px=ENC[name]['px'], dim=int(F.shape[1]), n_params_M=round(sum(p.numel() for p in feat.parameters()) / 1e6, 2))
np.savez(out, F=F.astype(np.float16), txt=txt, meta=json.dumps(meta))
print(f'{name}: done {F.shape} in {(time.time() - t0) / 60:.1f} min', flush=True)
"""
FEAT_PY = f'{OUT}/feat_one.py'; open(FEAT_PY, 'w').write(_FEAT)
PATHS_TXT = f'{OUT}/feat_paths.txt'; open(PATHS_TXT, 'w', encoding='utf-8').write('\n'.join(D.path))
FE, META, ERR = {}, {}, {}
# feature cache on HF: each encoder's features are uploaded as soon as it finishes; a rerun with the SAME photo list loads them (no 15-20 min recompute)
PHOTO_KEY = hashlib.sha1('\n'.join(D.id).encode()).hexdigest()[:12]; CACHE = f'{OUT}/feat_cache'; os.makedirs(CACHE, exist_ok=True)
print('photo list key:', PHOTO_KEY)
def cache_name(name): return f'{name}_{PHOTO_KEY}.npz'
def use_npz(name, path):
    z = np.load(path, allow_pickle=False); meta = json.loads(str(z['meta'])); ENC[name]['px'] = meta['px']
    META[name] = meta; FE[name] = (z['F'].astype(np.float32), z['txt'] if z['txt'].size else None)
def load_cached(name):
    try:
        use_npz(name, hf_hub_download(HF_OUT, f'{HF_DIR}/feat_cache/{cache_name(name)}', token=os.environ['HF_TOKEN']))
        print(f'{name}: features LOADED from HF cache {FE[name][0].shape}'); return True
    except Exception as e:
        print(f'{name}: no cache ({type(e).__name__}) -> computing'); return False
def run_encoder(name, dev):
    if load_cached(name): return
    p = f'{CACHE}/{cache_name(name)}'
    r = subprocess.run([sys.executable, FEAT_PY, name, dev, json.dumps(ENC[name]), PATHS_TXT, json.dumps([CFG['prompts'][c] for c in CLASSES]), p],
                       env={**os.environ, 'PYTHONPATH': ROOT}, capture_output=True, text=True, timeout=7200)
    print('\n'.join(r.stdout.strip().split('\n')[-4:]))
    if r.returncode != 0 or not os.path.exists(p):
        why = 'killed (most likely out of memory)' if r.returncode in (-9, 137) else f'exit code {r.returncode}'
        ERR[name] = f'{why}: ' + r.stderr[-1500:]; print(f'{name} FAILED: {ERR[name]}'); return
    use_npz(name, p); print(f'{name}: features {FE[name][0].shape} on {dev} | {elapsed()}')
    try: api.upload_file(path_or_fileobj=p, path_in_repo=f'{HF_DIR}/feat_cache/{cache_name(name)}', repo_id=HF_OUT, repo_type='model', commit_message=f'07i feature cache {name}')
    except Exception as e: print('cache upload failed (run continues):', e)
# one worker per GPU, each with its own fixed list of encoders -> both T4s busy at the same time, never two on one GPU
NG = max(1, NGPU); QUEUE = {g: [n for i, n in enumerate(ENC) if i % NG == g] for g in range(NG)}
print('GPU plan:', {f'cuda:{g}': q for g, q in QUEUE.items()})
def run_queue(g):
    for n in QUEUE[g]: run_encoder(n, f'cuda:{g}')
with ThreadPoolExecutor(NG) as ex:
    list(ex.map(run_queue, range(NG)))
os.makedirs(f'{OUT}/feats', exist_ok=True)
for n, (F, txt) in FE.items(): np.save(f'{OUT}/feats/{n}.npy', F.astype(np.float16))
print('encoders ok:', list(FE), '| failed:', ERR, '| elapsed', elapsed())

# %% [markdown]
# ## Cell 4: Gate methods. Head = linear layer on unit-length features (+ centroids for "close enough"). Zero-shot = text prompts only (cut-offs from validation photos).

# %% 4. Methods
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
TR = D.index[(D.split == 'train') & (D.y >= 0) & D.role.eq('pool')].values
VA = D.index[(D.split == 'val') & (D.y >= 0) & D.role.eq('pool')].values
TE = D.index[D.split == 'test'].values
y = D.y.values
TARGET = CFG['false_reject_target']
def run_head(F):
    Fn = l2n(F); best = None
    for C in [0.3, 1.0, 3.0, 10.0]:
        clf = LogisticRegression(C=C, class_weight='balanced', max_iter=4000).fit(Fn[TR], y[TR])
        f1 = f1_score(y[VA], clf.predict(Fn[VA]), average='macro')
        if best is None or f1 > best[0]: best = (f1, C, clf)
    f1, C, clf = best
    W = np.zeros((NC, Fn.shape[1]), np.float32); b = np.full(NC, -1e4, np.float32)    # classes absent from training never win
    W[clf.classes_] = clf.coef_; b[clf.classes_] = clf.intercept_
    P = Fn @ W.T + b
    Cn = class_centroids(Fn[TR], y[TR], NC, k=K_CENT, seed=SEED); S = centroid_sims(Fn, Cn)
    return dict(P=P, S=S, W=W, b=b, C=Cn, val_macro_f1=float(f1), C_reg=C)
def run_zero(F, txt):
    Fn = l2n(F); S = Fn @ txt.T
    return dict(P=100 * S, S=S, T=txt)
M = {}
for n, (F, txt) in FE.items():
    if ENC[n]['phone']: M[f'{n}+head'] = dict(enc=n, kind='head', **run_head(F))
    if txt is not None: M[f'{n}+zeroshot'] = dict(enc=n, kind='zeroshot', **run_zero(F, txt))
for k, m in M.items():
    m['s_min'] = fit_s_min(m['S'][VA], y[VA], CLASSES, TARGET)
    m['label'] = decide(m['P'], m['S'], CLASSES, m['s_min']); m['route'] = route(m['label'], CFG)
print('methods:', list(M), '| elapsed', elapsed())

# B0: app 0.6 interim rule (SSDLite, same weights; no cattle-type box + score >= 0.6 + area >= 20% of photo -> reject)
from smartvet.data.clean import det_input, _ssdlite, PHONE
try:
    ssd, SSD_IDS = _ssdlite(); ssd = ssd.to('cuda:0').eval(); b0 = []
    with torch.no_grad():
        for p in D.path.values[TE]:
            try: a = phone_load(p)
            except Exception: b0.append(True); continue
            o = ssd([torch.from_numpy(det_input(a, PHONE['det_px'])[0]).to('cuda:0')])[0]
            s, l, bx = o['scores'].cpu().numpy(), o['labels'].cpu().numpy(), o['boxes'].cpu().numpy()
            cow = (np.isin(l, SSD_IDS) & (s >= PHONE['det_score'])).any()
            area = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1]) / PHONE['det_px'] ** 2 if len(bx) else np.zeros(0)
            other = (~np.isin(l, SSD_IDS) & (s >= 0.6) & (area >= 0.2)).any()
            b0.append(bool(cow or not other))
    r0 = np.full(len(D), 'reject_unknown', dtype=object); r0[TE] = np.where(b0, 'pack:cattle', 'reject_not_animal')
    M['app06_interim_ssdlite'] = dict(enc='ssdlite', kind='rule', route=r0, label=np.where(r0 == 'pack:cattle', 'cattle', 'unknown'))
    del ssd; torch.cuda.empty_cache()
except Exception as e:
    print('B0 (app 0.6 rule) FAILED:', type(e).__name__, e)

# %% [markdown]
# ## Cell 5: Results on test photos only (with 95% Wilson intervals)

# %% 5. Results
def rate(mask_rows, cond):
    n = int(mask_rows.sum()); k = int((cond & mask_rows).sum()); p, lo, hi = wilson(k, n); return dict(n=n, k=k, rate=p, lo=lo, hi=hi)
te = np.zeros(len(D), bool); te[TE] = True
is_cat = te & (D.species == 'cattle').values
JUNK = te & D.ood_group.str.startswith(('unseen', 'synthetic')).values
LOOKA = te & (D.role == 'lookalike').values
PERSON = te & (D.species == 'person').values
EXT_SRC = sorted(D.loc[is_cat & (D.role == 'test_only'), 'source'].unique())
RES = {}
for k, m in M.items():
    to_cattle = goes_to(m['route'], 'cattle'); rej = np.array([str(r).startswith('reject') for r in m['route']])
    lab = np.asarray(m['label'])
    r = dict(kind=m['kind'], encoder=m['enc'])
    r['cattle_false_reject_internal'] = rate(is_cat & (D.source == 'internal').values, ~to_cattle)
    r['cattle_false_reject_internal_sick'] = rate(is_cat & (D.source == 'internal').values & D.disease.isin(['FMD', 'LSD']).values, ~to_cattle)
    r['cattle_false_reject_by_region'] = {g: rate(is_cat & (D.source == 'internal').values & (D.region == g).values, ~to_cattle)
                                          for g in sorted(D.loc[is_cat & (D.source == 'internal'), 'region'].unique())}
    r['cattle_false_reject_external'] = {s: rate(is_cat & (D.source == s).values, ~to_cattle) for s in EXT_SRC}
    r['cattle_false_reject_external_mean'] = float(np.mean([v['rate'] for v in r['cattle_false_reject_external'].values()])) if EXT_SRC else float('nan')
    r['cattle_false_reject_web_cows'] = rate(is_cat & (D.source == 'animals90').values, ~to_cattle)
    r['buffalo_sent_to_cattle_pack'] = rate(te & (D.species == 'buffalo').values, to_cattle)
    r['junk_sent_to_cattle_pack'] = rate(JUNK, to_cattle)
    r['junk_rejected'] = rate(JUNK, rej)
    r['lookalike_sent_to_cattle_pack'] = rate(LOOKA, to_cattle)
    r['person_sent_to_cattle_pack'] = rate(PERSON, to_cattle)
    r['person_rejected'] = rate(PERSON, rej)
    r['danger_sent_to_cattle_pack'] = rate(JUNK | LOOKA | PERSON, to_cattle)
    r['junk_by_group'] = {g: rate(te & (D.ood_group == g).values, to_cattle)['rate'] for g in sorted(D.loc[JUNK | LOOKA, 'ood_group'].unique())}
    if m['kind'] != 'rule':
        kn = te & (D.y >= 0).values & (D.role == 'pool').values
        r['species_accuracy_known'] = rate(kn, lab == D.species.values)
        r['species_recall'] = {c: rate(kn & (D.species == c).values, lab == c)['rate'] for c in CLASSES}
        r['s_min'] = m['s_min']
    RES[k] = r
def pct(d): return f"{100 * d['rate']:.1f}% ({d['k']}/{d['n']})"
rows = []
for k, r in RES.items():
    rows.append({'method': k, 'cattle FR internal': pct(r['cattle_false_reject_internal']), 'FR sick': pct(r['cattle_false_reject_internal_sick']),
                 'FR external mean': f"{100 * r['cattle_false_reject_external_mean']:.1f}%",
                 'junk->cattle': pct(r['junk_sent_to_cattle_pack']), 'lookalike->cattle': pct(r['lookalike_sent_to_cattle_pack']),
                 'person->cattle': pct(r['person_sent_to_cattle_pack']), 'junk rejected': pct(r['junk_rejected']),
                 'species acc': pct(r['species_accuracy_known']) if 'species_accuracy_known' in r else '-'})
TAB = pd.DataFrame(rows); TAB.to_csv(f'{OUT}/results_table.csv', index=False)
pd.set_option('display.width', 250); print(TAB.to_string(index=False))
# what did each method call the test cattle it rejected? (unknown = not close to any class; buffalo / other_animal = wrong class)
REJ = []
for k, m in M.items():
    if m['kind'] == 'rule': continue
    rj = is_cat & ~goes_to(m['route'], 'cattle'); lab = np.asarray(m['label'], dtype=object)
    for i in np.where(rj)[0]:
        REJ.append(dict(method=k, where='internal' if D.source.iat[i] == 'internal' else D.source.iat[i], called=str(lab[i])))
REJ = pd.DataFrame(REJ, columns=['method', 'where', 'called'])
if len(REJ):
    RT = REJ.groupby(['method', 'where', 'called']).size().unstack(fill_value=0); RT.to_csv(f'{OUT}/rejected_cattle_labels.csv')
    print('\nREJECTED TEST CATTLE, what the gate called them:'); print(RT.to_string())
    for k in RES: RES[k]['rejected_cattle_called'] = REJ[REJ.method == k].called.value_counts().to_dict()
json.dump({'results': RES, 'encoders': META, 'encoder_errors': ERR, 'held_out_animal_classes': HELD, 'counts': pd.crosstab(D.species, D.split).to_dict()},
          open(f'{OUT}/results.json', 'w'), indent=1, default=float)
save_to_hf('07i results (gate methods)')

# %% [markdown]
# ## Cell 6: Choice (rule fixed in the header), failure sheets

# %% 6. Choice
def onnx_mb_estimate(m):
    return META[m['enc']]['n_params_M'] * 4 + 1 if m['enc'] in META else 999
cand = []
for k, r in RES.items():
    m = M[k]
    if m['kind'] == 'rule' or not ENC.get(m['enc'], {}).get('phone'): continue
    ok = (onnx_mb_estimate(m) <= ONNX_MAX_MB and r['cattle_false_reject_internal']['rate'] <= 0.02
          and (np.isnan(r['cattle_false_reject_external_mean']) or r['cattle_false_reject_external_mean'] <= 0.03))
    cand.append((k, ok, r['danger_sent_to_cattle_pack']['rate'], r['junk_rejected']['rate'], onnx_mb_estimate(m)))
print('candidates (name, eligible, danger->cattle, junk rejected, est MB):'); [print(' ', c) for c in cand]
elig = [c for c in cand if c[1]]
if not elig:
    print('NO candidate meets the cattle false-reject limits -> nothing is exported; look at the sheets'); CHOSEN = None
else:
    best = min(c[2] for c in elig); s1 = [c for c in elig if c[2] <= best + 0.01]
    top = max(c[3] for c in s1); s2 = [c for c in s1 if c[3] >= top - 0.02]
    CHOSEN = min(s2, key=lambda c: c[4])[0]
print('CHOSEN by the fixed rule:', CHOSEN)
# PROVISIONAL gate (decided 2026-12-01 after v2): the app has no real "is this a cow?" check, so a human photo came out as "possible LSD".
# If no method meets the rule, the app still gets the safest phone-size method that keeps the INTERNAL limit (<= 2%): lowest share of junk /
# look-alikes / people sent to the cattle pack. Its external cattle false-reject is REPORTED (cost = a real cow photo is asked again), not hidden.
STATUS = 'meets_rule' if CHOSEN else 'provisional'
prov = sorted([c for c in cand if c[4] <= ONNX_MAX_MB and RES[c[0]]['cattle_false_reject_internal']['rate'] <= 0.02], key=lambda c: (c[2], c[4]))
EXPORT_ORDER = ([CHOSEN] if CHOSEN else []) + [c[0] for c in prov if c[0] != CHOSEN]     # next one is tried only if the ONNX export fails
if not CHOSEN and EXPORT_ORDER: CHOSEN = EXPORT_ORDER[0]
print('status:', STATUS, '| export order:', EXPORT_ORDER, '| CHOSEN:', CHOSEN)
def sheet(idx, title, path, n=40):
    idx = list(idx)[:n]
    if not idx: return
    cols = 8; rows_ = (len(idx) + cols - 1) // cols; W_ = 160
    canvas = Image.new('RGB', (cols * W_, rows_ * (W_ + 18)), 'white'); dr = ImageDraw.Draw(canvas)
    for j, i in enumerate(idx):
        try: im = Image.fromarray(phone_load(D.path.iat[i])); im.thumbnail((W_, W_))
        except Exception: continue
        x, y_ = (j % cols) * W_, (j // cols) * (W_ + 18); canvas.paste(im, (x, y_ + 18))
        dr.text((x + 2, y_ + 2), f'{D.species.iat[i]}/{D.source.iat[i]}'[:26], fill='black')
    canvas.save(path); print('sheet:', title, '->', path)
SHOW = CHOSEN or (min((c for c in cand), key=lambda c: RES[c[0]]['cattle_false_reject_external_mean'])[0] if cand else None)   # none chosen -> sheets of the closest one
if SHOW:
    print('sheets for:', SHOW); m = M[SHOW]; to_c = goes_to(m['route'], 'cattle')
    sheet(np.where(is_cat & ~to_c)[0], 'cattle wrongly rejected', f'{OUT}/sheets/cattle_rejected.jpg')
    sheet(np.where((JUNK | LOOKA | PERSON) & to_c)[0], 'junk sent to cattle pack', f'{OUT}/sheets/junk_to_cattle.jpg')
save_to_hf('07i choice + sheets')

# %% [markdown]
# ## Cell 7: Photo quality (measure only): cut-offs from training cattle, checked on synthetic blur / dark / bright copies

# %% 7. Quality
import cv2
def qmeasure(a):
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY); r = 512 / max(g.shape)
    g = cv2.resize(g, (max(1, round(g.shape[1] * r)), max(1, round(g.shape[0] * r))))
    return float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var())
tr_cat = D.index[(D.split == 'train') & (D.species == 'cattle') & (D.source.eq('internal') | D.ext)].values   # internal + ext_fit cattle
qtr = np.array([qmeasure(phone_load(p)) for p in D.path.values[tr_cat]])
# v2: v1 cut-offs (1st / 99th percentile each) flagged 6% of good test cattle -> lower the percentile until at most 1% of training cattle is flagged in total
for q in [0.005, 0.004, 0.003, 0.002, 0.001, 0.0]:
    Q = dict(dark_below=float(np.quantile(qtr[:, 0], q)), bright_above=float(np.quantile(qtr[:, 0], 1 - q)),
             blur_below=float(np.quantile(qtr[:, 1], q)), percentile=q, measure='gray mean and Laplacian variance at long side 512')
    flag = (qtr[:, 0] < Q['dark_below']) | (qtr[:, 0] > Q['bright_above']) | (qtr[:, 1] < Q['blur_below'])
    if flag.mean() <= 0.01: break
print(f'quality cut-offs at percentile {q}: {flag.mean():.2%} of {len(qtr)} training cattle flagged')
def qbad(b, l): return b < Q['dark_below'] or b > Q['bright_above'] or l < Q['blur_below']
te_cat = sample(list(np.where(is_cat)[0]), 300)
real, syn = [], {'blur': [], 'dark': [], 'bright': []}
for i in te_cat:
    a = phone_load(D.path.iat[i]); real.append(qbad(*qmeasure(a)))
    im = Image.fromarray(a)
    syn['blur'].append(qbad(*qmeasure(np.array(im.filter(ImageFilter.GaussianBlur(4))))))
    syn['dark'].append(qbad(*qmeasure((a * 0.2).astype(np.uint8))))
    syn['bright'].append(qbad(*qmeasure(np.clip(a.astype(np.float32) * 3 + 60, 0, 255).astype(np.uint8))))
QRES = dict(cutoffs=Q, real_test_cattle_flagged=wilson(sum(real), len(real)),
            synthetic_detected={k: wilson(sum(v), len(v)) for k, v in syn.items()},
            note='Synthetic degradations only; no real labelled poor-quality photos yet. Thresholds are a starting point.')
print(json.dumps(QRES, indent=1, default=float))
json.dump(QRES, open(f'{OUT}/quality.json', 'w'), indent=1, default=float)

# %% [markdown]
# ## Cell 8: Gate pack v1 for the phone: ONNX (image -> logits, sims), gate.json, 24 check photos + expected outputs from the ONNX file

# %% 8. Export
from smartvet.device.export import _sub, cpu_latency
from smartvet.device.gate_export import GateModel
_EXP = '''
import sys, torch
m = torch.load(sys.argv[1], weights_only=False).eval(); x = torch.randn(1, 3, int(sys.argv[3]), int(sys.argv[3]))
with torch.no_grad(): torch.onnx.export(m, (x,), sys.argv[2], dynamo=False, opset_version=17, input_names=["image"], output_names=["logits", "sims"])
'''
_RUNG = '''
import sys, numpy as np, onnxruntime as ort
s = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]); x = np.load(sys.argv[2]); L, S = [], []
for i in range(len(x)):
    l, z = s.run(["logits", "sims"], {"image": x[i:i + 1]}); L.append(l); S.append(z)
np.savez(sys.argv[3], L=np.concatenate(L), S=np.concatenate(S))
'''
onnx_path = f'{PACK}/gate_fp32.onnx'; EXPORT_FAIL = {}
for cand_name in EXPORT_ORDER:
    m = M[cand_name]; en = m['enc']; e = ENC[en]
    mod, feat, tf, tok, mean, std = build(en, 'cpu')
    G = GateModel(feat, m['kind'], W=m.get('W'), b=m.get('b'), C=m.get('C'), Tt=m.get('T')).eval()
    torch.save(G, f'{OUT}/gate.pt')
    if os.path.exists(onnx_path): os.remove(onnx_path)
    ok, msg = _sub(_EXP, [f'{OUT}/gate.pt', onnx_path, e['px']], 1200)
    if ok and os.path.exists(onnx_path): CHOSEN = cand_name; print('ONNX export ok:', cand_name); break
    EXPORT_FAIL[cand_name] = str(msg)[-800:]; print('ONNX export FAILED for', cand_name, '->', EXPORT_FAIL[cand_name]); CHOSEN = None
if CHOSEN:
    m = M[CHOSEN]; en = m['enc']; e = ENC[en]
    # check photos: 8 internal cattle (mouth / feet / skin / whole), 2 external cattle, 2 buffalo, 4 other species, 2 person, 2 scene, 4 junk
    pick = []
    def take(mask, n):
        idx = [i for i in sample(list(np.where(mask)[0]), n * 3) if i not in pick][:n]; pick.extend(idx)
    for g in sorted(D.loc[is_cat & (D.source == 'internal'), 'region'].unique())[:4]: take(is_cat & (D.source == 'internal').values & (D.region == g).values, 2)
    take(is_cat & (D.role == 'test_only').values, 2); take(te & (D.species == 'buffalo').values, 2)
    take(te & D.species.isin(['goat', 'dog', 'horse', 'camel']).values, 4); take(PERSON, 2)
    take(te & (D.species == 'scene_object').values, 2); take(JUNK | LOOKA, 4)
    X = []; names = []
    for j, i in enumerate(pick):
        a = phone_load(D.path.iat[i]); nm = f'{j:02d}_{D.species.iat[i]}.png'; Image.fromarray(a).save(f'{PACK}/check_images/{nm}')
        X.append(tf(Image.open(f'{PACK}/check_images/{nm}').convert('RGB')).numpy()); names.append(nm)
    X = np.stack(X).astype(np.float32); np.save('/tmp/gx.npy', X)
    with torch.no_grad(): Lt, St = [t.numpy() for t in G(torch.from_numpy(X))]
    ok2, msg2 = _sub(_RUNG, [onnx_path, '/tmp/gx.npy', '/tmp/gout.npz'], 900)
    if ok2:
        z = np.load('/tmp/gout.npz'); Lo, So = z['L'], z['S']
        lo, lt = decide(Lo, So, CLASSES, m['s_min']), decide(Lt, St, CLASSES, m['s_min'])
        agree = int((lo == lt).sum()); print(f'ONNX vs PyTorch: same label on {agree}/{len(lo)} check photos, max |sims| diff {np.abs(So - St).max():.5f}')
        EXP = {'files': names, 'logits': Lo.tolist(), 'sims': So.tolist(), 'label': list(map(str, lo)), 'route': list(map(str, route(lo, CFG))),
               'true_species': [str(D.species.iat[i]) for i in pick]}
        json.dump(EXP, open(f'{PACK}/expected.json', 'w'), indent=1)
    else: print('ONNX run FAILED:', msg2); agree = None
    lat = cpu_latency(onnx_path, size=e['px'])
    GCFG = dict(version=1, created=time.strftime('%Y-%m-%d'), notebook='07i_v2', status=STATUS, method=CHOSEN, kind=m['kind'], encoder=en,
                encoder_weights=str(e['name']), input_px=e['px'], mean=META[en]['mean'], std=META[en]['std'],
                preprocess='long side <= 1024 (bilinear), resize short side to input_px (bilinear), centre crop, /255, (x - mean) / std',
                classes=CLASSES, route=CFG['route'], s_min=m['s_min'], centroids_per_class=K_CENT if m['kind'] == 'head' else None,
                decision='label = argmax(logits) if sims[label] >= s_min[label] else "unknown"; route = route[label]',
                outputs=['logits', 'sims'], quality=Q,
                test_summary={k_: RES[CHOSEN][k_] for k_ in ['cattle_false_reject_internal', 'cattle_false_reject_internal_sick', 'cattle_false_reject_external_mean',
                                                              'junk_sent_to_cattle_pack', 'lookalike_sent_to_cattle_pack', 'person_sent_to_cattle_pack', 'buffalo_sent_to_cattle_pack', 'cattle_false_reject_external']},
                export_failed=EXPORT_FAIL,
                onnx_agreement=f'{agree}/{len(pick)}', kaggle_cpu_latency=lat,
                limits='Public labels from folder names (UNVERIFIED); buffalo = faces of 8 animals on one farm; phone time must be measured on the phone.')
    json.dump(GCFG, open(f'{PACK}/gate.json', 'w'), indent=1, default=float)
    zp = f'{OUT}/gate_pack_v1.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(f'{PACK}/**/*', recursive=True):
            if os.path.isfile(f): z.write(f, os.path.relpath(f, OUT))
    print('pack:', zp, f'{os.path.getsize(zp) / 2**20:.1f} MB | latency', lat)
    api.upload_file(path_or_fileobj=zp, path_in_repo=f'{HF_DIR}/gate_pack_v1.zip', repo_id=HF_OUT, repo_type='model', commit_message='07i gate pack v1')
save_to_hf('07i final')
print('ALL DONE |', elapsed())

# %% [markdown]
# ## Cell 9: Summary (copy this output back)

# %% 9. Summary
print('CHOSEN:', CHOSEN, '| status:', STATUS, '| export failed:', EXPORT_FAIL)
print(TAB.to_string(index=False))
if CHOSEN:
    r = RES[CHOSEN]
    print('cattle false-reject by region:', {g: f"{100 * v['rate']:.1f}% of {v['n']}" for g, v in r['cattle_false_reject_by_region'].items()})
    print('cattle false-reject by external source:', {s: f"{100 * v['rate']:.1f}% of {v['n']}" for s, v in r['cattle_false_reject_external'].items()})
    print('junk -> cattle by group:', {g: f'{100 * v:.0f}%' for g, v in r['junk_by_group'].items()})
    print('species recall:', {c: f'{100 * v:.0f}%' for c, v in r.get('species_recall', {}).items() if v == v})
if len(REJ): print('rejected test cattle, what the gate called them:'); print(RT.to_string())
print('quality:', json.dumps(QRES, default=float))
print('encoder errors:', ERR)
