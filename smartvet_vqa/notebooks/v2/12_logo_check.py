# %% [markdown]
# # Notebook 12: EuFMD logo found by its picture on the clean photos (gate 1.3, last check)
# **Settings:** Accelerator **None (CPU)**, Internet ON, Kaggle Secret `HF_TOKEN` (can read and write `zahir9897/smartvet-sg-results`, can read `zahir9897/cattle-lsd-fmd-vqa`). Run with **Save Version -> Save & Run All (Commit)**. About 10 to 20 minutes (UNVERIFIED: not timed yet).
#
# **Why CPU, not the two GPUs:** SIFT keypoints and RANSAC in OpenCV run only on the CPU; with a GPU session the GPUs would sit idle and use quota. The work is split over all CPU cores (Kaggle gives 4), one worker process per core.
#
# **What it does:** OCR missed the whole EuFMD logo on img00356, so this check looks for the logo picture itself. SIFT keypoints of 3 logo templates (cut from img00330, img00347, img00363 by `tools/logo_check.py templates`) are matched to every clean photo of notebook 11 (4,839, fix + text blur, longest side at most 1024); a RANSAC homography counts the matches that agree on one logo position (`score` = inliers, best template). Positive control: the known logo photos (OCR read EuFMD words on them, plus img00356), as used with no blur and the same size rule, give the hit rate of the check.
#
# **Input:** `smartvet-sg-results/nb11_clean_photos_v1/clean_photos_v1.zip` + `manifest.csv`, `nb12_logo_check_v1/input/` (`positives.csv`, `templates/*.png`), project photos (`cattle-lsd-fmd-vqa`, tag `v1-qwen-2317`) for the positives.
#
# **Output** (saved to `smartvet-sg-results/nb12_logo_check_v1/`): `logo_scan_raw.csv` (one row per photo: set clean / positive, score, template, box as shares of width and height) and `summary.json`. On the computer: `python tools/logo_check.py pull`, then `page` for the student.
#
# **Honesty:** SIFT finds the logo when enough of its letters are sharp; a tiny or blurred logo can be missed, and a pattern can give a few chance matches. The student decides on the page. Class names are UNVERIFIED.

# %% 1. Setup
import os, sys, io, json, time, zipfile, subprocess
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
np.random.seed(42); cv2.setRNGSeed(42)

HF_OUT, HF_DIR, NB11 = 'zahir9897/smartvet-sg-results', 'nb12_logo_check_v1', 'nb11_clean_photos_v1'
DATA, DATA_TAG = 'zahir9897/cattle-lsd-fmd-vqa', 'v1-qwen-2317'
OUT_SIDE = 1024                   # same size rule as the clean photos of notebook 11
TEMPLATE_W = [480, 200]           # each template at two widths (big and small logos)
RATIO, RANSAC_PX, MIN_GOOD = 0.75, 5.0, 4
WORK, OUT = '/tmp/nb12', '/kaggle/working/nb12_out'
os.makedirs(WORK + '/pos', exist_ok=True); os.makedirs(OUT, exist_ok=True)
api = HfApi(token=os.environ['HF_TOKEN']); T0 = time.time(); TOK = os.environ['HF_TOKEN']
def save(msg):
    api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo=HF_DIR, commit_message=f'nb12: {msg}')
    print(f'saved to HF: {msg} | {time.time() - T0:.0f} s')
NCPU = os.cpu_count(); print('CPU cores:', NCPU, '| OpenCV', cv2.__version__)

# %% 2. Clean photos, known logo photos and templates
z = zipfile.ZipFile(hf_hub_download(HF_OUT, f'{NB11}/clean_photos_v1.zip', repo_type='model', token=TOK)); z.extractall(WORK + '/clean')
C = pd.read_csv(hf_hub_download(HF_OUT, f'{NB11}/manifest.csv', repo_type='model', token=TOK), keep_default_na=False)
C['path'] = WORK + '/clean/' + C.file; C['set'] = 'clean'; C['template'] = 0
assert all(os.path.exists(p) for p in C.path), 'a clean photo is missing in the zip'
Q = pd.read_csv(hf_hub_download(HF_OUT, f'{HF_DIR}/input/positives.csv', repo_type='model', token=TOK), keep_default_na=False)
tdir = snapshot_download(HF_OUT, repo_type='model', allow_patterns=[f'{HF_DIR}/input/templates/*'], token=TOK)
TPL = sorted(os.path.join(tdir, HF_DIR, 'input', 'templates', f) for f in os.listdir(os.path.join(tdir, HF_DIR, 'input', 'templates')))
print('clean:', len(C), '| known logo photos:', len(Q), '| templates:', [os.path.basename(t) for t in TPL])

def as_used(im, r):
    """Same as notebooks 10 and 11: turn by fix_angle and cut to fix_box (scaled when the photo has another size)."""
    im = ImageOps.exif_transpose(im).convert('RGB')
    if r.fix:
        sx, sy = (1.0, 1.0) if im.size == (int(float(r.fix_w)), int(float(r.fix_h))) else (im.width / float(r.fix_w), im.height / float(r.fix_h))
        a = float(r.fix_angle)
        if a: im = im.rotate(a, expand=True, resample=Image.BICUBIC)
        x0, y0, x1, y1 = (float(v) for v in r.fix_box.split())
        im = im.crop((round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)))
    return im

need = set(Q.id); got = {}
for part in ['train', 'validation', 'test']:
    df = pd.read_parquet(hf_hub_download(DATA, f'data/{part}-00000-of-00001.parquet', repo_type='dataset', revision=DATA_TAG, token=TOK), columns=['id', 'image'])
    for pid, im in zip(df.id, df.image):
        if pid in need: got[pid] = im['bytes']
assert set(got) == need, f'known logo photos missing: {sorted(need - set(got))[:5]}'
paths = []
for r in Q.itertuples():                                  # as used, no blur, same size rule as the clean photos
    im = as_used(Image.open(io.BytesIO(got[r.id])), r); k = min(1.0, OUT_SIDE / max(im.size))
    if k < 1: im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    p = f'{WORK}/pos/{r.id}.jpg'; im.save(p, 'JPEG', quality=95); paths.append(p)
Q['path'] = paths; Q['set'] = 'positive'; Q['blur_kind'] = ''
J = pd.concat([C[['id', 'label', 'set', 'blur_kind', 'template', 'path']], Q[['id', 'label', 'set', 'blur_kind', 'template', 'path']]], ignore_index=True)
print(J.groupby('set').size().to_dict())

# %% 3. Logo search, one worker per CPU core
WORKER = r'''
import sys, json, numpy as np, pandas as pd, cv2
cv2.setNumThreads(1); cv2.setRNGSeed(42)
part, out, tpls, widths, ratio, rpx, min_good = sys.argv[1], sys.argv[2], sys.argv[3].split('|'), [int(w) for w in sys.argv[4].split(',')], float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
sift = cv2.SIFT_create(); bf = cv2.BFMatcher(cv2.NORM_L2)
T = []
for t in tpls:
    g = cv2.imread(t, cv2.IMREAD_GRAYSCALE)
    for w in widths:
        h = round(g.shape[0] * w / g.shape[1]); s = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
        kp, de = sift.detectAndCompute(s, None); T.append((t.split('/')[-1] + f'@{w}', kp, de, w, h))
P = pd.read_csv(part, keep_default_na=False)
with open(out, 'a') as f:
    for r in P.itertuples():
        g = cv2.imread(r.path, cv2.IMREAD_GRAYSCALE); H, W = g.shape
        kp, de = sift.detectAndCompute(g, None); best = (0, '', '')
        if de is not None and len(kp) >= min_good:
            for name, tk, td, tw, th in T:
                if td is None: continue
                m = [a for a, b in (p for p in bf.knnMatch(td, de, k=2) if len(p) == 2) if a.distance < ratio * b.distance]
                if len(m) < min_good: continue
                src = np.float32([tk[a.queryIdx].pt for a in m]).reshape(-1, 1, 2); dst = np.float32([kp[a.trainIdx].pt for a in m]).reshape(-1, 1, 2)
                Hm, mask = cv2.findHomography(src, dst, cv2.RANSAC, rpx)
                if Hm is None: continue
                q = cv2.perspectiveTransform(np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2), Hm).reshape(-1, 2)
                area = cv2.contourArea(q); ok = cv2.isContourConvex(q.astype(np.float32)) and area > 0.0005 * W * H and area < 1.5 * W * H
                n = int(mask.sum()) if ok else 0
                if n > best[0]:
                    x0, y0 = np.clip(q.min(0), 0, [W, H]); x1, y1 = np.clip(q.max(0), 0, [W, H])
                    best = (n, name, json.dumps([round(float(x0 / W), 4), round(float(y0 / H), 4), round(float(x1 / W), 4), round(float(y1 / H), 4)]))
        f.write(json.dumps({'id': r.id, 'set': r.set, 'w': W, 'h': H, 'n_kp': len(kp), 'score': best[0], 'match_template': best[1], 'box': best[2]}) + '\n'); f.flush()
'''
open(f'{WORK}/worker.py', 'w').write(WORKER)
n_work = max(1, NCPU); procs, outs = [], []
order = np.random.permutation(len(J))                    # mix big and small photos over the workers
for g, part in enumerate(np.array_split(order, n_work)):
    pf, of = f'{WORK}/part{g}.csv', f'{WORK}/scan{g}.jsonl'
    J.iloc[part][['id', 'set', 'path']].to_csv(pf, index=False); outs.append(of)
    if os.path.exists(of): os.remove(of)
    procs.append(subprocess.Popen([sys.executable, f'{WORK}/worker.py', pf, of, '|'.join(TPL), ','.join(map(str, TEMPLATE_W)), str(RATIO), str(RANSAC_PX), str(MIN_GOOD)],
                                  stderr=open(f'{WORK}/worker{g}.err', 'w')))
print('workers:', n_work)
while any(p.poll() is None for p in procs):
    time.sleep(30)
    done = sum(sum(1 for _ in open(o)) for o in outs if os.path.exists(o))
    print(f'{done} of {len(J)} photos | {time.time() - T0:.0f} s', flush=True)
for g, p in enumerate(procs):
    if p.returncode != 0: print(f'worker {g} failed, last lines:\n' + ''.join(open(f'{WORK}/worker{g}.err').readlines()[-15:]))

# %% 4. Result table, summary and save
R = pd.DataFrame([json.loads(l) for o in outs for l in open(o)]).drop_duplicates(['id', 'set'])
R = J[['id', 'label', 'set', 'blur_kind', 'template']].merge(R, on=['id', 'set'], how='left')
R.to_csv(f'{OUT}/logo_scan_raw.csv', index=False)
pos = R[(R.set == 'positive') & (R.template == 0)]; cl = R[R.set == 'clean']
summ = {'clean_photos': len(cl), 'known_logo_photos': len(pos), 'templates': [os.path.basename(t) for t in TPL], 'template_widths': TEMPLATE_W,
        'scanned': int(R.score.notna().sum()),
        'known_logo_found': {t: int((pos.score >= t).sum()) for t in [6, 8, 10, 15, 20]},
        'clean_at_or_above': {t: int((cl.score >= t).sum()) for t in [6, 8, 10, 15, 20]},
        'clean_at_or_above_8_by_class': {c: int(((cl.score >= 8) & (cl.label == c)).sum()) for c in sorted(cl.label.unique())},
        'clean_at_or_above_8_by_blur': {k: int(((cl.score >= 8) & (cl.blur_kind.replace('', 'none') == k)).sum()) for k in ['text', 'decoy', 'none']},
        'score_quantiles_clean': {str(q): float(cl.score.quantile(q)) for q in [0.5, 0.9, 0.99, 1.0]},
        'settings': {'ratio': RATIO, 'ransac_px': RANSAC_PX, 'min_good': MIN_GOOD, 'size': f'longest side at most {OUT_SIDE}'},
        'cpu_workers': n_work, 'seconds': round(time.time() - T0), 'opencv': cv2.__version__,
        'note': 'score = RANSAC inliers of the best template. Positive control = known logo photos without blur (templates not counted). Class names UNVERIFIED.'}
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1); print(json.dumps(summ, indent=1))
assert summ['scanned'] == len(R), 'some photos were not scanned: see the worker errors above'
save('EuFMD logo search on the clean photos')
