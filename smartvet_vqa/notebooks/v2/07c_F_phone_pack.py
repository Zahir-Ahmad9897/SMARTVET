# %% [markdown]
# # Notebook 07c-F: phone pack (fp32 / fp16 / static INT8) for the phone test. CPU ONLY, no GPU quota
# **Settings:** Accelerator **None (CPU)**, Internet ON, Kaggle Secret `HF_TOKEN`. Needs 07c-D and 07c-E results on HF. Run with **Save Version -> Save & Run All (Commit)**. Output: HF `nb07c_F/phone_pack.zip` (private).
#
# **What it does**
# 1. fp16 copy of each ONNX model (float32 input/output).
# 2. Static INT8 (QDQ), calibrated on 128 internal **train + val_fit** photos (never test photos). Two settings are tried; the one closest to fp32 on 96 internal **val_cal** photos is kept (still no test photo).
# 3. Every variant is checked against the 07c-D notebook decisions on the 96 check photos, using exactly the pixels the phone will read (lossless PNG).
# 4. `phone_pack.zip`: models, 96 PNG check photos, expected scores/decisions, config. The phone app reads only this file.
#
# **Honesty:** the 07c-E dynamic INT8 changed 11.5% of decisions and was slow; static INT8 is unverified until this check. Kaggle CPU speed is a reference only.
#
# **Time:** about 30-45 minutes (estimate; cleaning 224 photos on CPU is the slow part).

# %% 1. Setup
import os, sys, json, subprocess, time, shutil, zipfile
subprocess.run('pip install -q timm onnx onnxruntime onnxconverter-common easyocr', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], check=True)
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
import numpy as np, pandas as pd
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download
HF_OUT = 'zahir9897/smartvet-sg-results'
api = HfApi(token=os.environ['HF_TOKEN'])
def hf_file(path): return hf_hub_download(HF_OUT, path, token=os.environ['HF_TOKEN'])
OUT = '/kaggle/working/results07c_F'; PACK = f'{OUT}/phone_pack'; os.makedirs(f'{PACK}/check_images', exist_ok=True)
T0 = time.time()
def log(*a): print(f'[{(time.time() - T0) / 60:5.1f} min]', *a, flush=True)
CFG = json.load(open(hf_file('nb07c_E/app/config.json')))
CB = np.load(hf_file('nb07c_D/app_inputs/check_batch.npz'))
ENCS = list(CFG['files'])
SIZE, CLASSES, H = CFG['input_px'], CFG['classes'], CFG['healthy_index']
FP32 = {}
for n in ENCS:
    FP32[n] = f'{PACK}/{n}_fp32.onnx'; shutil.copy(hf_file(f'nb07c_E/app/{n}_fp32.onnx'), FP32[n])
log('encoders:', ENCS, '| members:', len(CFG['members']), '| check photos:', CB['x'].shape)

# %% 2. Check photos as lossless PNG (the exact pixels the phone reads) + notebook reference decisions
from smartvet.eval.safety import logit_sick, decide
from smartvet.device.export import _sub, run_onnx, cpu_latency
MEAN = np.array(CFG['mean'], np.float32)[:, None, None]; STD = np.array(CFG['std'], np.float32)[:, None, None]
U8 = np.clip(np.rint((CB['x'].astype(np.float32) * STD + MEAN) * 255), 0, 255).astype(np.uint8)
X = ((U8.astype(np.float32) / np.float32(255) - MEAN) / STD).astype(np.float32)          # same float32 steps as the app
print('max |PNG pixels -> tensor - notebook tensor|:', float(np.abs(X - CB['x'].astype(np.float32)).max()), '(fp16 storage only)')
for i in range(len(U8)): Image.fromarray(U8[i].transpose(1, 2, 0)).save(f'{PACK}/check_images/{i:03d}.png')
LAM = CFG['thresholds_per_source'][str(CFG['operating_point'])]
def score_and_decide(L, G):
    a, b = [], []
    for j, m in enumerate(CFG['members']):
        s = (logit_sick(L[:, j], H, m['T']) - m['a_med']) / m['a_s']
        a.append(np.maximum(s, (G[:, j] - m['b_med']) / m['b_s'])); b.append(L[:, j] / m['T'])
    S, Lm = np.mean(a, 0), np.mean(b, 0)
    return S, decide(S, LAM, Lm, CLASSES)
IDX = {n: [CFG['member_output_index'][f"{m['encoder']}_s{m['seed']}"] for m in CFG['members'] if m['encoder'] == n] for n in ENCS}
POS = {n: [j for j, m in enumerate(CFG['members']) if m['encoder'] == n] for n in ENCS}
def collect(outs, n_img):
    L = np.zeros((n_img, len(CFG['members']), 3), np.float32); G = np.zeros((n_img, len(CFG['members'])), np.float32)
    for n, (l, g) in outs.items():
        for j, k in zip(POS[n], IDX[n]): L[:, j], G[:, j] = l[:, k], g[:, k]
    return L, G
NB_S, NB_DEC = score_and_decide(CB['logits'], CB['gate'])
def run_variant(files, x, timeout=1200):
    outs = {}
    for n in ENCS:
        o, err = run_onnx(files[n], x, timeout=timeout)
        if err: return None, f'{n}: {err}'
        outs[n] = o
    return score_and_decide(*collect(outs, len(x))), ''
log('notebook decisions on the 96 check photos:', pd.Series(NB_DEC).value_counts().to_dict())

# %% 3. fp16 copy (weights in float16, input/output float32)
import onnx
from onnxconverter_common import float16
FP16 = {}
for n in ENCS:
    try:
        m16 = float16.convert_float_to_float16(onnx.load(FP32[n]), keep_io_types=True)
        FP16[n] = f'{PACK}/{n}_fp16.onnx'; onnx.save(m16, FP16[n]); log(n, 'fp16 ok', round(os.path.getsize(FP16[n]) / 2 ** 20, 1), 'MB')
    except Exception as e:
        log(n, 'fp16 FAILED:', type(e).__name__, str(e)[:300])

# %% 4. Static INT8 (QDQ): calibrate on 128 internal train+val_fit photos, choose the setting on 96 val_cal photos (no test photo)
from smartvet.data.load import load_internal
from smartvet.data.clean import clean_all
from smartvet.model.data import transforms
import torch
df = load_internal()
dd = pd.read_csv(hf_file('nb07c_D/chosen_decisions_split0.csv'))
rng = np.random.default_rng(0)
path_of = dict(zip(df.id.astype(str), df.path))
def pool(names): return np.array([i for i in dd.id[dd.split.isin(names)].astype(str).values if i in path_of])
cal_pool, sel_pool = pool(['train', 'val_fit']), pool(['val_cal'])   # calibration: train + val_fit; selection: val_cal; never test
print('pool sizes | calibration (train+val_fit):', len(cal_pool), '| selection (val_cal):', len(sel_pool))
cal_ids = rng.choice(cal_pool, min(128, len(cal_pool)), replace=False)
sel_ids = rng.choice(sel_pool, min(96, len(sel_pool)), replace=False)
TCACHE = f'/kaggle/working/calib_sel_{len(cal_ids)}_{len(sel_ids)}.npy'   # kept on disk: a rerun skips the 20-min cleaning
if os.path.exists(TCACHE): T = np.load(TCACHE)
else:
    meta = clean_all([path_of[i] for i in np.r_[cal_ids, sel_ids]], '/kaggle/working/clean_calib')
    tf = transforms(SIZE)
    T = np.stack([tf(Image.open(p).convert('RGB')).numpy() for p in meta.path_clean]).astype(np.float32)
    np.save(TCACHE, T)
CAL, SEL = T[:len(cal_ids)], T[len(cal_ids):]
np.save('/tmp/calib.npy', CAL)
log('calibration photos cleaned:', CAL.shape, '| selection photos:', SEL.shape)
REF, err = run_variant(FP32, SEL); assert REF is not None, err
_QS = '''
import sys, numpy as np
from onnxruntime.quantization import quantize_static, QuantFormat, QuantType, CalibrationDataReader, CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process
src, dst, calib, method, ops = sys.argv[1:6]
pre = dst + '.pre.onnx'; quant_pre_process(src, pre, skip_symbolic_shape=True)
x = np.load(calib)
class R(CalibrationDataReader):
    def __init__(self): self.i = 0
    def get_next(self):
        if self.i >= len(x): return None
        self.i += 1; return {'image': x[self.i - 1:self.i]}
kw = {} if ops == 'all' else {'op_types_to_quantize': ops.split(',')}
extra = {'CalibMaxIntermediateOutputs': 8}   # merge min/max every 8 photos: same result, far less memory (all 128 at once ran out of RAM)
quantize_static(pre, dst, R(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8, calibrate_method=getattr(CalibrationMethod, method), extra_options=extra, **kw)
'''
SETTINGS = [('MinMax', 'all'), ('MinMax', 'Conv')]   # Percentile dropped: its histograms need too much RAM on Kaggle CPU
TRY = []
for method, ops in SETTINGS:
    tag = f'{method}_{ops}'; files = {}
    for n in ENCS:
        dst = f'/kaggle/working/int8_{tag}_{n}.onnx'; t0 = time.time()
        ok, msg = _sub(_QS, [FP32[n], dst, '/tmp/calib.npy', method, ops], 1800)
        log(f'  INT8 {tag} {n}:', 'ok' if ok else 'FAILED', f'{time.time() - t0:.0f}s', '' if ok else msg)
        if ok: files[n] = dst
    if len(files) < len(ENCS): TRY.append({'setting': tag, 'error': 'quantisation failed'}); continue
    r, err = run_variant(files, SEL)
    if r is None: TRY.append({'setting': tag, 'error': err}); continue
    TRY.append({'setting': tag, 'files': files, 'sel_same_decision_vs_fp32': float((r[1] == REF[1]).mean()),
                'sel_max_score_diff': float(np.abs(r[0] - REF[0]).max())})
    log('  ', {k: v for k, v in TRY[-1].items() if k != 'files'})
ok_try = [t for t in TRY if 'files' in t]
INT8 = {}
if ok_try:
    best = max(ok_try, key=lambda t: (t['sel_same_decision_vs_fp32'], -t['sel_max_score_diff']))
    for n in ENCS:
        INT8[n] = f'{PACK}/{n}_int8.onnx'; shutil.copy(best['files'][n], INT8[n])
    log('INT8 setting kept (chosen on val_cal, not test):', best['setting'])

# %% 5. Check every variant on the 96 check photos (PNG pixels) against the notebook + Kaggle CPU reference speed
VARIANTS = {'fp32': FP32, 'fp16': FP16, 'int8': INT8}
CHECK = {}
for v, files in VARIANTS.items():
    if len(files) < len(ENCS): CHECK[v] = {'error': 'not built'}; continue
    r, err = run_variant(files, X)
    if r is None: CHECK[v] = {'error': err}; continue
    CHECK[v] = {'same_decision_vs_notebook': float((r[1] == NB_DEC).mean()), 'max_score_diff': float(np.abs(r[0] - NB_S).max()),
                'pass_98pct': bool((r[1] == NB_DEC).mean() >= 0.98),
                'size_MB': round(sum(os.path.getsize(f) for f in files.values()) / 2 ** 20, 1),
                'kaggle_cpu_ms_per_photo': round(sum(cpu_latency(f, size=SIZE, timeout=300).get('median_ms', np.nan) for f in files.values()), 1)}
    log(v, CHECK[v])

# %% 6. Build phone_pack.zip and save to HF (private)
for f in os.listdir(PACK):
    if f.endswith('.pre.onnx'): os.remove(f'{PACK}/{f}')
PCFG = {k: CFG[k] for k in ['classes', 'healthy_index', 'input_px', 'mean', 'std', 'members', 'member_output_index',
                            'thresholds_per_source', 'operating_point', 'chosen_config', 'split_fingerprints']}
PCFG['variants'] = {v: {n: os.path.basename(f) for n, f in files.items()} for v, files in VARIANTS.items() if len(files) == len(ENCS)}
PCFG['python_check'] = CHECK; PCFG['int8_selection'] = [{k: v for k, v in t.items() if k != 'files'} for t in TRY]
PCFG['check_images'] = 'check_images/000.png ... 095.png (RGB, input_px x input_px, already cleaned, resized and centre-cropped)'
json.dump(PCFG, open(f'{PACK}/config.json', 'w'), indent=1, default=float)
json.dump({'ids': CB['ids'].tolist(), 'score': NB_S.tolist(), 'decision': NB_DEC.tolist()}, open(f'{PACK}/expected.json', 'w'))
ZIP = f'{OUT}/phone_pack.zip'
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for dp, _, fs in os.walk(PACK):
        for f in sorted(fs): z.write(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), PACK))
json.dump(PCFG, open(f'{OUT}/phone_pack_config.json', 'w'), indent=1, default=float)
log('phone_pack.zip:', round(os.path.getsize(ZIP) / 2 ** 20, 1), 'MB')
for attempt in range(3):
    try:
        api.upload_file(path_or_fileobj=ZIP, path_in_repo='nb07c_F/phone_pack.zip', repo_id=HF_OUT, repo_type='model')
        api.upload_file(path_or_fileobj=f'{OUT}/phone_pack_config.json', path_in_repo='nb07c_F/phone_pack_config.json',
                        repo_id=HF_OUT, repo_type='model'); log('saved to HF: nb07c_F'); break
    except Exception as e:
        print('HF upload failed, retrying:', e); time.sleep(30)
log('ALL DONE | python check per variant:', json.dumps(CHECK))
