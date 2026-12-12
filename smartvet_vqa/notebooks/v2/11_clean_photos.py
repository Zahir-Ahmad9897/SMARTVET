# %% [markdown]
# # Notebook 11: clean photos of the list v1 (fix + text blur) and a second text read (gate 1.3)
# **Settings:** GPU **T4 x2**, Internet ON, Kaggle Secret `HF_TOKEN` (can read and write `zahir9897/smartvet-sg-results`, can read `zahir9897/cattle-lsd-fmd-vqa`). Run with **Save Version -> Save & Run All (Commit)**. About 30 to 50 minutes (UNVERIFIED: not timed yet).
#
# **What it does:**
# 1. Writes every photo of the list v1 (3,998 photos, split v3: train / val / test / external) as it will be used: turned and cut by its fix (`fix_angle`, `fix_box`), then the text blur of `tools/text_clean.py` (91 photos with real text + 468 random decoys that cover at most 10 % of the animal, so every class has the same blurred share in each split). Every photo is saved the same way (JPEG quality 95, longest side at most 1024), so the file itself does not tell which photos were blurred.
# 2. Reads the text again with EasyOCR (same reader and settings as notebook 10) on the clean photos, one worker per GPU, to check the blur: on the computer, `python tools/text_clean.py pull` and `report` run the text-only shortcut test again.
#
# **Input:** `smartvet-sg-results/nb11_clean_photos_v1/input/photos.csv` (the list with split, fix and blur boxes, uploaded by `python tools/text_clean.py upload`), the project photos (`cattle-lsd-fmd-vqa`, tag `v1-qwen-2317`) and the new photos (`nb09_cross_check_v1/input/pack.zip`, `pack2.zip`, `nb09_cross_check_v1/downloaded_new.zip`).
#
# **Output** (saved to `smartvet-sg-results/nb11_clean_photos_v1/`): `clean_photos_v1.zip` (`<split>/<label>/<id>.jpg`), `manifest.csv` (id, source, label, split, split_group, blur kind, size), `text_scan_raw.csv` (same columns as notebook 10), `summary.json`.
#
# **Honesty:** the blur hides text from OCR and from the eye at the checked photos; a model may still see that a patch is blurred, which is why decoys exist. Class names are UNVERIFIED (folder or file names). The blur code is a copy of `smartvet/data/textmask.py` (kept here so the run does not need a GitHub push); keep both the same.

# %% 1. Setup
import os, sys, io, json, time, zipfile, subprocess
subprocess.run('pip install -q easyocr', shell=True)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
import numpy as np, pandas as pd, torch
from PIL import Image, ImageOps, ImageFilter
from huggingface_hub import HfApi, hf_hub_download
np.random.seed(42)

HF_OUT, HF_DIR, NB09 = 'zahir9897/smartvet-sg-results', 'nb11_clean_photos_v1', 'nb09_cross_check_v1'
DATA, DATA_TAG = 'zahir9897/cattle-lsd-fmd-vqa', 'v1-qwen-2317'
OUT_SIDE, QUALITY = 1024, 95           # clean photos: longest side at most 1024, JPEG quality 95, the same for every photo
MAX_SIDE, MIN_CONF = 1280, 0.10        # OCR exactly as notebook 10
WORK, OUT = '/tmp/nb11', '/kaggle/working/nb11_out'
os.makedirs(WORK + '/img', exist_ok=True); os.makedirs(WORK + '/clean', exist_ok=True); os.makedirs(OUT, exist_ok=True)
api = HfApi(token=os.environ['HF_TOKEN']); T0 = time.time()
def save(msg):
    api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo=HF_DIR, commit_message=f'nb11: {msg}')
    print(f'saved to HF: {msg} | {time.time() - T0:.0f} s')
NGPU = torch.cuda.device_count(); print('GPUs:', NGPU)

# %% 2. Photos of the list v1
L = pd.read_csv(hf_hub_download(HF_OUT, f'{HF_DIR}/input/photos.csv', repo_type='model', token=os.environ['HF_TOKEN']), keep_default_na=False)
need = set(L.id); path = {}
for part in ['train', 'validation', 'test']:          # project photos
    f = hf_hub_download(DATA, f'data/{part}-00000-of-00001.parquet', repo_type='dataset', revision=DATA_TAG, token=os.environ['HF_TOKEN'])
    df = pd.read_parquet(f, columns=['id', 'image'])
    for pid, im in zip(df.id, df.image):
        if pid in need:
            p = f'{WORK}/img/{pid}.jpg'; open(p, 'wb').write(im['bytes']); path[pid] = p
for f in [f'{NB09}/input/pack.zip', f'{NB09}/input/pack2.zip', f'{NB09}/downloaded_new.zip']:   # new photos
    z = zipfile.ZipFile(hf_hub_download(HF_OUT, f, repo_type='model', token=os.environ['HF_TOKEN']))
    for n in z.namelist():
        pid = os.path.splitext(os.path.basename(n))[0]
        if pid in need and not n.endswith('/'):
            p = f'{WORK}/img/{os.path.basename(n)}'; open(p, 'wb').write(z.read(n)); path[pid] = p
L['path'] = L.id.map(path)
missing = L.id[L.path.isna()].tolist(); print('photos:', len(L), '| found:', len(path), '| missing:', len(missing), missing[:5])
assert not missing, 'a photo of the list was not found'
print(L.groupby(['split', 'label']).size().unstack())

# %% 3. Fix + blur, write the clean photos
def as_used(r):
    """Same as notebook 10: turn by fix_angle and cut to fix_box (scaled when the photo has another size)."""
    im = ImageOps.exif_transpose(Image.open(r.path)).convert('RGB'); size_ok = 1
    if r.fix:
        if im.size != (int(float(r.fix_w)), int(float(r.fix_h))):
            size_ok = 0; sx, sy = im.width / float(r.fix_w), im.height / float(r.fix_h)
        else: sx = sy = 1.0
        a = float(r.fix_angle)
        if a: im = im.rotate(a, expand=True, resample=Image.BICUBIC)
        x0, y0, x1, y1 = (float(v) for v in r.fix_box.split())
        im = im.crop((round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)))
    return im, size_ok

def blur_boxes(im, boxes, strength=0.35):
    """Copy of smartvet/data/textmask.py blur_boxes: strong Gaussian blur inside each relative box [x0, y0, x1, y1]."""
    if isinstance(boxes, str): boxes = json.loads(boxes)
    im = im.copy(); W, H = im.size
    for x0, y0, x1, y1 in boxes:
        b = (max(0, int(x0 * W)), max(0, int(y0 * H)), min(W, int(round(x1 * W))), min(H, int(round(y1 * H))))
        if b[2] - b[0] < 2 or b[3] - b[1] < 2: continue
        r = max(6, strength * min(b[2] - b[0], b[3] - b[1]))
        im.paste(im.crop(b).filter(ImageFilter.GaussianBlur(r)).filter(ImageFilter.GaussianBlur(r)), b[:2])
    return im

rows = []
for i, r in enumerate(L.itertuples()):
    im, size_ok = as_used(r); w0, h0 = im.size
    if r.blur_boxes: im = blur_boxes(im, r.blur_boxes)          # blur on the full-size photo, then resize (as the plan was checked)
    k = min(1.0, OUT_SIDE / max(im.size))
    if k < 1: im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    p = f'{WORK}/clean/{r.split}/{r.label}/{r.id}.jpg'; os.makedirs(os.path.dirname(p), exist_ok=True)
    im.save(p, 'JPEG', quality=QUALITY)
    rows.append({'id': r.id, 'clean_path': p, 'w_used': w0, 'h_used': h0, 'w': im.width, 'h': im.height, 'size_ok': size_ok})
    if i % 500 == 0: print(f'{i} of {len(L)} written | {time.time() - T0:.0f} s', flush=True)
C = L.merge(pd.DataFrame(rows), on='id')
C['file'] = C.split + '/' + C.label + '/' + C.id + '.jpg'
man = C[['id', 'source', 'label', 'split', 'split_group', 'blur_kind', 'file', 'w', 'h', 'w_used', 'h_used', 'size_ok']]
man.to_csv(f'{OUT}/manifest.csv', index=False)
with zipfile.ZipFile(f'{OUT}/clean_photos_v1.zip', 'w', zipfile.ZIP_STORED) as z:      # JPEG is already packed
    for p, f in zip(C.clean_path, C.file): z.write(p, f)
print('zip MB:', round(os.path.getsize(f'{OUT}/clean_photos_v1.zip') / 1e6))
save('clean photos of the list v1 (fix + text blur)')

# %% 4. Read the text again on the clean photos, one worker per GPU (as notebook 10, no fix step: the photos are already fixed)
WORKER = r'''
import sys, json, numpy as np, pandas as pd, easyocr
from PIL import Image
part, out, max_side, min_conf = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
P = pd.read_csv(part, keep_default_na=False)
reader = easyocr.Reader(['en'], gpu=True, verbose=False)
with open(out, 'a', encoding='utf-8') as f:
    for r in P.itertuples():
        im = Image.open(r.clean_path).convert('RGB')
        W, H = im.size; k = min(1.0, max_side / max(W, H))
        s = im.resize((round(W * k), round(H * k)), Image.BILINEAR) if k < 1 else im
        boxes = []
        try:
            for b, t, c in reader.readtext(np.asarray(s)[:, :, ::-1].copy(), canvas_size=max_side):
                if c >= min_conf: boxes.append({'box': [[round(x / k), round(y / k)] for x, y in b], 'text': t, 'conf': round(float(c), 4)})
            err = ''
        except Exception as e:
            err = f'{type(e).__name__}: {e}'[:200]
        f.write(json.dumps({'id': r.id, 'w': W, 'h': H, 'size_ok': 1, 'error': err, 'boxes': boxes}) + '\n'); f.flush()
'''
open(f'{WORK}/worker.py', 'w').write(WORKER)
n_work = max(1, min(2, NGPU)); procs, outs = [], []
for g, part in enumerate(np.array_split(np.arange(len(C)), n_work)):
    pf, of = f'{WORK}/part{g}.csv', f'{WORK}/ocr_part{g}.jsonl'
    C.iloc[part][['id', 'clean_path']].to_csv(pf, index=False); outs.append(of)
    if os.path.exists(of): os.remove(of)
    procs.append(subprocess.Popen([sys.executable, f'{WORK}/worker.py', pf, of, str(MAX_SIDE), str(MIN_CONF)],
                                  env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}, stderr=open(f'{WORK}/worker{g}.err', 'w')))
print('workers:', n_work)
while any(p.poll() is None for p in procs):
    time.sleep(60)
    done = sum(sum(1 for _ in open(o)) for o in outs if os.path.exists(o))
    print(f'{done} of {len(C)} photos | {time.time() - T0:.0f} s', flush=True)
for g, p in enumerate(procs):
    if p.returncode != 0: print(f'worker {g} failed, last lines:\n' + ''.join(open(f'{WORK}/worker{g}.err').readlines()[-15:]))

# %% 5. Result table, summary and save
R = [json.loads(l) for o in outs if os.path.exists(o) for l in open(o, encoding='utf-8')]
S = pd.DataFrame(R).drop_duplicates('id'); S['boxes'] = S.boxes.map(json.dumps)
S = C[['id', 'source', 'label']].merge(S, on='id', how='left')
S.to_csv(f'{OUT}/text_scan_raw.csv', index=False)
nb = S.boxes.fillna('[]').map(lambda b: sum(x['conf'] >= 0.5 for x in json.loads(b)))
kind = S.id.map(C.set_index('id').blur_kind)
summ = {'photos': len(C), 'per_split_and_class': {s: {c: int(n) for c, n in g.label.value_counts().sort_index().items()} for s, g in C.groupby('split')},
        'blurred': {k: int(n) for k, n in C.blur_kind.replace('', 'none').value_counts().items()},
        'fix_box_scaled_size_differs': int((C.size_ok == 0).sum()), 'clean_photo': f'JPEG quality {QUALITY}, longest side at most {OUT_SIDE}',
        'ocr_read': int(S.w.notna().sum()), 'ocr_errors': int((S.error.fillna('x') != '').sum()),
        'with_text_conf_0.5': int((nb > 0).sum()), 'with_text_conf_0.5_per_class': {c: int((nb[S.label == c] > 0).sum()) for c in sorted(S.label.unique())},
        'with_text_conf_0.5_by_blur': {k: int((nb[kind.replace('', 'none') == k] > 0).sum()) for k in ['text', 'decoy', 'none']},
        'reader': 'EasyOCR en, canvas_size=%d, longest side %d' % (MAX_SIDE, MAX_SIDE), 'min_conf_saved': MIN_CONF,
        'gpus': NGPU, 'workers': n_work, 'seconds': round(time.time() - T0), 'easyocr': __import__('easyocr').__version__,
        'note': 'Text read on the clean photos (fix + blur). OCR misses logos without letters. Class names UNVERIFIED.'}
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1); print(json.dumps(summ, indent=1))
assert summ['ocr_read'] == len(C), 'some photos were not read: see the worker errors above'
os.remove(f'{OUT}/clean_photos_v1.zip')       # already on HF: do not upload it again
save('text read again on the clean photos')
