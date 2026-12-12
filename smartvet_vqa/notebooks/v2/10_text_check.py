# %% [markdown]
# # Notebook 10: text, logos and watermarks on the frozen photo list v1 (gate 1.3)
# **Settings:** GPU **T4 x2**, Internet ON, Kaggle Secret `HF_TOKEN` (can read and write `zahir9897/smartvet-sg-results`, can read `zahir9897/cattle-lsd-fmd-vqa`). Run with **Save Version -> Save & Run All (Commit)**. About 20 to 40 minutes (UNVERIFIED: not timed yet).
#
# **What it does:** reads the text on every photo of the frozen list v1 (4,988 photos) with EasyOCR, the same reader as `smartvet/data/clean.py`. Each photo is first turned and cut by its fix (`fix_angle`, `fix_box` from `tools/photo_fix.py`), so the text is read on the photo as it will be used. No training, no change to any photo.
#
# **Input:** `smartvet-sg-results/nb10_text_check_v1/input/photos.csv` (the frozen list with the fix of each photo, uploaded from the computer), the project photos (`cattle-lsd-fmd-vqa`, tag `v1-qwen-2317`) and the new photos (`nb09_cross_check_v1/input/pack.zip`, `pack2.zip`, `nb09_cross_check_v1/downloaded_new.zip`).
#
# **Output** (saved to `smartvet-sg-results/nb10_text_check_v1/`): `text_scan_raw.csv` (one row per photo: size as used, every text box EasyOCR found with its text and confidence, as JSON) and `summary.json`. On the computer, `python tools/text_check.py pull` reads them; `report` and `page` follow there.
#
# **Two GPUs:** the photos are split in two halves, one EasyOCR worker process per GPU.
#
# **Honesty:** OCR finds letters and digits, not logos without letters, and it can read a pattern as letters. Class names are UNVERIFIED (folder or file names).

# %% 1. Setup
import os, sys, io, json, time, zipfile, subprocess
subprocess.run('pip install -q easyocr', shell=True)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
import numpy as np, pandas as pd, torch
from huggingface_hub import HfApi, hf_hub_download
np.random.seed(42)

HF_OUT, HF_DIR, NB09 = 'zahir9897/smartvet-sg-results', 'nb10_text_check_v1', 'nb09_cross_check_v1'
DATA, DATA_TAG = 'zahir9897/cattle-lsd-fmd-vqa', 'v1-qwen-2317'
MAX_SIDE, MIN_CONF = 1280, 0.10        # OCR on a copy with this longest side (as clean.py); boxes under 0.10 are not saved (the computer filters again)
WORK, OUT = '/tmp/nb10', '/kaggle/working/nb10_out'
os.makedirs(WORK + '/img', exist_ok=True); os.makedirs(OUT, exist_ok=True)
api = HfApi(token=os.environ['HF_TOKEN']); T0 = time.time()
def save(msg):
    api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo=HF_DIR, commit_message=f'nb10: {msg}')
    print(f'saved to HF: {msg} | {time.time() - T0:.0f} s')
NGPU = torch.cuda.device_count(); print('GPUs:', NGPU)

# %% 2. Photos of the frozen list v1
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

# %% 3. Read the text, one worker per GPU
WORKER = r'''
import sys, json, numpy as np, pandas as pd, easyocr
from PIL import Image, ImageOps
part, out, max_side, min_conf = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
P = pd.read_csv(part, keep_default_na=False)
reader = easyocr.Reader(['en'], gpu=True, verbose=False)
with open(out, 'a', encoding='utf-8') as f:
    for r in P.itertuples():
        im = ImageOps.exif_transpose(Image.open(r.path)).convert('RGB'); size_ok = 1
        if r.fix:
            if im.size != (int(float(r.fix_w)), int(float(r.fix_h))):          # box was measured on a photo of another size: scale it
                size_ok = 0; sx, sy = im.width / float(r.fix_w), im.height / float(r.fix_h)
            else: sx = sy = 1.0
            a = float(r.fix_angle)
            if a: im = im.rotate(a, expand=True, resample=Image.BICUBIC)
            x0, y0, x1, y1 = (float(v) for v in r.fix_box.split())
            im = im.crop((round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)))
        W, H = im.size; k = min(1.0, max_side / max(W, H))
        s = im.resize((round(W * k), round(H * k)), Image.BILINEAR) if k < 1 else im
        boxes = []
        try:
            for b, t, c in reader.readtext(np.asarray(s)[:, :, ::-1].copy(), canvas_size=max_side):
                if c >= min_conf: boxes.append({'box': [[round(x / k), round(y / k)] for x, y in b], 'text': t, 'conf': round(float(c), 4)})
            err = ''
        except Exception as e:
            err = f'{type(e).__name__}: {e}'[:200]
        f.write(json.dumps({'id': r.id, 'w': W, 'h': H, 'size_ok': size_ok, 'error': err, 'boxes': boxes}) + '\n'); f.flush()
'''
open(f'{WORK}/worker.py', 'w').write(WORKER)
n_work = max(1, min(2, NGPU)); procs, outs = [], []
for g, part in enumerate(np.array_split(np.arange(len(L)), n_work)):
    pf, of = f'{WORK}/part{g}.csv', f'{OUT}/ocr_part{g}.jsonl'
    L.iloc[part][['id', 'path', 'fix', 'fix_angle', 'fix_box', 'fix_w', 'fix_h']].to_csv(pf, index=False); outs.append(of)
    if os.path.exists(of): os.remove(of)
    procs.append(subprocess.Popen([sys.executable, f'{WORK}/worker.py', pf, of, str(MAX_SIDE), str(MIN_CONF)],
                                  env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}, stderr=open(f'{WORK}/worker{g}.err', 'w')))
print('workers:', n_work)
while any(p.poll() is None for p in procs):
    time.sleep(60)
    done = sum(sum(1 for _ in open(o)) for o in outs if os.path.exists(o))
    print(f'{done} of {len(L)} photos | {time.time() - T0:.0f} s', flush=True)
for g, p in enumerate(procs):
    if p.returncode != 0: print(f'worker {g} failed, last lines:\n' + ''.join(open(f'{WORK}/worker{g}.err').readlines()[-15:]))

# %% 4. Result table, summary and save
R = [json.loads(l) for o in outs if os.path.exists(o) for l in open(o, encoding='utf-8')]
S = pd.DataFrame(R).drop_duplicates('id'); S['boxes'] = S.boxes.map(json.dumps)
S = L[['id', 'source', 'label']].merge(S, on='id', how='left')
S.to_csv(f'{OUT}/text_scan_raw.csv', index=False)
for o in outs: os.remove(o)
nb = S.boxes.fillna('[]').map(lambda b: sum(x['conf'] >= 0.5 for x in json.loads(b)))
summ = {'photos': len(L), 'read': int(S.w.notna().sum()), 'errors': int((S.error.fillna('x') != '').sum()),
        'fix_box_scaled_size_differs': int((S.size_ok == 0).sum()), 'with_text_conf_0.5': int((nb > 0).sum()),
        'with_text_conf_0.5_per_class': {c: int((nb[S.label == c] > 0).sum()) for c in sorted(S.label.unique())},
        'reader': 'EasyOCR en, canvas_size=%d, longest side %d' % (MAX_SIDE, MAX_SIDE), 'min_conf_saved': MIN_CONF,
        'gpus': NGPU, 'workers': n_work, 'seconds': round(time.time() - T0), 'easyocr': __import__('easyocr').__version__,
        'note': 'Text read on each photo after its fix. OCR misses logos without letters. Class names UNVERIFIED.'}
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1); print(json.dumps(summ, indent=1))
assert summ['read'] == len(L), 'some photos were not read: see the worker errors above'
save('text read on the frozen list v1')
