# %% [markdown]
# # Notebook 07c-E: app export (ONNX) of the frozen 07c-D model. CPU ONLY, no GPU quota
# **Settings:** Accelerator **None (CPU)**, Internet ON, Kaggle Secret `HF_TOKEN`. No data input needed: everything is read from HF `nb07c_D/app_inputs`. Run 07c-D first. Run with **Save Version -> Save & Run All (Commit)**. Results go to HF `nb07c_E/app`.
#
# **Why separate (07c-C log):** INT8 failed on MobileNetV4-M (`Expected onnx::Conv_... to be an initializer`) and the hybrid export then hung for 2 hours with no output. Now every export / INT8 / check step runs in a **separate process with a time limit** and prints one line when it ends, so nothing can hang and every failure is visible.
#
# **What is checked:** (1) the rebuilt PyTorch model gives the same outputs as the 07c-D notebook on 96 test images; (2) the ONNX model gives the same **decisions** (pass = at least 98% same). Kaggle CPU speed is a reference only, NOT a phone result.
#
# **Time:** about 20-40 minutes (estimate).

# %% 1. Setup
import os, sys, json, subprocess, time
subprocess.run('pip install -q timm onnx onnxruntime onnxscript', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Zahir-Ahmad9897/SMARTVET', '/kaggle/working/SMARTVET'], check=True)
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
import numpy as np, torch
from huggingface_hub import HfApi, hf_hub_download
HF_OUT = 'zahir9897/smartvet-sg-results'
api = HfApi(token=os.environ['HF_TOKEN'])
def hf_file(path): return hf_hub_download(HF_OUT, path, token=os.environ['HF_TOKEN'])
OUT = '/kaggle/working/results07c_E'; APP = f'{OUT}/app'; os.makedirs(APP, exist_ok=True)
T0 = time.time()
def log(*a): print(f'[{(time.time() - T0) / 60:5.1f} min]', *a, flush=True)
AIN = json.load(open(hf_file('nb07c_D/app_inputs/app_inputs.json')))
CB = np.load(hf_file('nb07c_D/app_inputs/check_batch.npz'))
SIZE, CLASSES, H = AIN['input_px'], AIN['classes'], AIN['healthy_index']
log('chosen:', AIN['chosen_config'], '| members:', [(m['encoder'], m['seed']) for m in AIN['members']],
    '| check images:', CB['x'].shape)

# %% 2. Rebuild the model in PyTorch and check it against the 07c-D notebook outputs
from smartvet.config import load_pack
from smartvet.data.signs import sign_names
from smartvet.model.signs import evidence_mask
from smartvet.model.feats import TokenEncoder
from smartvet.model.heads import TokenSignModel
from smartvet.device.export import AppModel, export_safe, quantise_safe, run_onnx, cpu_latency
from smartvet.eval.safety import logit_sick, decide
pack = load_pack('cattle'); MASK = evidence_mask(pack, CLASSES); NS = len(sign_names(pack))
assert NS == AIN['n_signs']
PARTS = {}                                       # encoder -> (AppModel, member indices)
for name in dict.fromkeys(m['encoder'] for m in AIN['members']):
    cfg = AIN['encoders'][name]
    enc = TokenEncoder('mnv4_m' if name == 'mnv4_m' else 'mnv4_h', proj_dim=cfg['proj_dim'])
    if name != 'mnv4_m':
        enc.load_state_dict(torch.load(hf_file(cfg['weights']), map_location='cpu'))
    idx = [i for i, m in enumerate(AIN['members']) if m['encoder'] == name]
    heads = []
    for i in idx:
        h = TokenSignModel(enc.dim, 36, NS, MASK)
        h.load_state_dict(torch.load(hf_file('nb07c_D/app_inputs/' + AIN['members'][i]['head_file']), map_location='cpu'))
        heads.append(h.eval())
    PARTS[name] = (AppModel(enc.eval(), heads).eval(), idx)
    log(name, 'rebuilt:', round(sum(p.numel() for p in enc.parameters()) / 1e6, 2), 'M encoder params,', len(heads), 'heads')
X = CB['x'].astype(np.float32)
def score_and_decide(L, G, alpha):
    """L (N,M,3), G (N,M) per member -> ensemble score and decision, exactly as in 07c-D."""
    a, b = [], []
    for j, m in enumerate(AIN['members']):
        s = (logit_sick(L[:, j], H, m['T']) - m['a_med']) / m['a_s']
        a.append(np.maximum(s, (G[:, j] - m['b_med']) / m['b_s'])); b.append(L[:, j] / m['T'])
    S, Lm = np.mean(a, 0), np.mean(b, 0)
    return S, decide(S, AIN['thresholds_per_source'][str(alpha)], Lm, CLASSES)
def collect(outs):
    L = np.zeros((len(X), len(AIN['members']), 3), np.float32); G = np.zeros((len(X), len(AIN['members'])), np.float32)
    for name, (l, g) in outs.items():
        for k, i in enumerate(PARTS[name][1]): L[:, i], G[:, i] = l[:, k], g[:, k]
    return L, G
ALPHA = AIN['operating_point']
NB_S, NB_DEC = score_and_decide(CB['logits'], CB['gate'], ALPHA)
retake = CB['decision'] == 'retake'
print('notebook decisions reproduced from saved outputs:', float((NB_DEC[~retake] == CB['decision'][~retake]).mean()),
      '(retake images excluded: the photo gate is outside the ONNX model)')
PT = {}
with torch.no_grad():
    for n, (m, _) in PARTS.items():
        o = [m(torch.from_numpy(X[i:i + 8])) for i in range(0, len(X), 8)]
        PT[n] = (torch.cat([a for a, _ in o]).numpy(), torch.cat([b for _, b in o]).numpy())
PT_S, PT_DEC = score_and_decide(*collect(PT), ALPHA)
CHECK = {'pytorch_vs_notebook': {'same_decision': float((PT_DEC == NB_DEC).mean()), 'max_score_diff': float(np.abs(PT_S - NB_S).max())}}
log('PyTorch rebuild vs notebook:', CHECK['pytorch_vs_notebook'])

# %% 3. Export each encoder + its heads (separate process, time limit), INT8, decision check, CPU reference speed
HW, ONNX = {}, {'fp32': {}, 'int8': {}}
for name, (model, idx) in PARTS.items():
    log(f'--- {name} ---')
    fp, how = export_safe(model, f'{APP}/{name}_fp32.onnx', SIZE, timeout=900, log=log)
    HW[name] = {'export': how}
    if fp is None: continue
    HW[name]['onnx_fp32_MB'] = round(os.path.getsize(fp) / 2 ** 20, 1)
    ONNX['fp32'][name], err = run_onnx(fp, X, timeout=900); log('  fp32 run:', 'ok' if not err else err)
    q8, qhow = quantise_safe(fp, f'{APP}/{name}_int8.onnx', timeout=600, log=log)
    HW[name]['int8'] = qhow
    if q8:
        HW[name]['onnx_int8_MB'] = round(os.path.getsize(q8) / 2 ** 20, 1)
        ONNX['int8'][name], err = run_onnx(q8, X, timeout=900); log('  int8 run:', 'ok' if not err else err)
    for kind, path in [('fp32', fp), ('int8', q8)]:
        if path: HW[name][f'kaggle_cpu_{kind}'] = cpu_latency(path, size=SIZE, timeout=240)
    log('  ', {k: v for k, v in HW[name].items() if not k.startswith('kaggle')})
for kind in ['fp32', 'int8']:
    if any(ONNX[kind].get(n) is None for n in PARTS): CHECK[f'onnx_{kind}_vs_notebook'] = 'could not run'; continue
    S_, D_ = score_and_decide(*collect(ONNX[kind]), ALPHA)
    CHECK[f'onnx_{kind}_vs_notebook'] = {'same_decision': float((D_ == NB_DEC).mean()), 'max_score_diff': float(np.abs(S_ - NB_S).max()),
                                         'pass_98pct': bool((D_ == NB_DEC).mean() >= 0.98)}
log('ONNX vs notebook decisions:', json.dumps(CHECK))

# %% 4. App package: config.json + cattle bank, saved to HF
import shutil
shutil.copy(hf_file('nb07c_D/app_inputs/cattle_bank_fp16.npy'), f'{APP}/cattle_bank_fp16.npy')
CFG = {k: v for k, v in AIN.items() if k not in ('encoders',)}
CFG['files'] = {n: {'fp32': f'{n}_fp32.onnx' if HW[n].get('onnx_fp32_MB') else None,
                    'int8': f'{n}_int8.onnx' if HW[n].get('onnx_int8_MB') else None} for n in PARTS}
CFG['member_output_index'] = {f"{m['encoder']}_s{m['seed']}": PARTS[m['encoder']][1].index(i) for i, m in enumerate(AIN['members'])}
CFG['onnx_io'] = 'input image (1,3,S,S) float32 normalised; outputs class_logits (1,heads,3), gate (1,heads); flip-TTA inside'
CFG['onnx_check'] = CHECK
json.dump(CFG, open(f'{APP}/config.json', 'w'), indent=1, default=float)
json.dump(HW, open(f'{OUT}/hardware_reference.json', 'w'), indent=1, default=str)
print(json.dumps(HW, indent=1, default=str)[:3000])
for attempt in range(3):
    try:
        api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo='nb07c_E', commit_message='app export')
        log('saved to HF: nb07c_E'); break
    except Exception as e:
        print('HF upload failed, retrying:', e); time.sleep(30)
log('ALL DONE | ONNX vs notebook decisions:', json.dumps(CHECK))
