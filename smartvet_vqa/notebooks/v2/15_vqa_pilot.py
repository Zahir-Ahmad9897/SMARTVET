# %% [markdown]
# # Notebook 15: VQA pilot with an open model (gate 2.5)
# **Settings:** GPU **T4 x2**, Internet ON, Kaggle Secret `HF_TOKEN` (can read and write `zahir9897/smartvet-sg-results`). Run with **Save Version -> Save & Run All (Commit)**. Time UNVERIFIED (not run yet): the model download is 17.5 GB.
#
# **What it does:** asks `Qwen/Qwen3-VL-8B-Instruct` the fixed sign questions (`configs/cattle/vqa_questions.json`, draft 2) for the 50 pilot photos from val. No training, no test photo.
#
# **Label-blind:** the model gets only the photo and the prompt. The photos are named `p00..p49`; no class, no source and no real file name reaches the notebook.
#
# **Input:** `smartvet-sg-results/nb15_vqa_pilot_v1/input/pilot.zip` (50 clean photos) and `prompt.txt` (written by `python tools/vqa_gen.py upload`; the Claude run uses the same text).
#
# **Output** (saved to `smartvet-sg-results/nb15_vqa_pilot_v1/`): `qwen_answers.csv` (one row per photo: raw answer, whether it is valid JSON, new tokens, seconds) and `summary.json`. On the computer: `python tools/vqa_gen.py pull`.
#
# **Two GPUs:** the model is in half precision (no 4-bit) and is spread over cuda:0 and cuda:1, because 17.5 GB does not fit on one T4. Decoding is greedy, so a second run gives the same text.
#
# **Honesty:** the answers are model output, not vet labels. This run measures speed and answer form only; quality is judged afterwards by a human on a blind page.

# %% 1. Setup
import os, sys, io, json, time, zipfile, subprocess
subprocess.run('pip install -q -U transformers accelerate', shell=True)
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
import numpy as np, pandas as pd, torch, transformers
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download
torch.manual_seed(42); np.random.seed(42)

HF_OUT, HF_DIR = 'zahir9897/smartvet-sg-results', 'nb15_vqa_pilot_v1'
MODEL, MAX_NEW, MIN_SIDE = 'Qwen/Qwen3-VL-8B-Instruct', 900, 448   # a photo with a shorter side under 448 is enlarged to it (many pilot photos are about 256 x 320)
OUT = '/kaggle/working/nb15_out'; os.makedirs(OUT, exist_ok=True)
api = HfApi(token=os.environ['HF_TOKEN']); T0 = time.time()
def save(msg):
    api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo=HF_DIR, commit_message=f'nb15: {msg}')
    print(f'saved to HF: {msg} | {time.time() - T0:.0f} s')
NGPU = torch.cuda.device_count(); print('GPUs:', NGPU, '| transformers', transformers.__version__)
assert NGPU == 2, 'choose GPU T4 x2'

# %% 2. Photos and prompt
get = lambda n: hf_hub_download(HF_OUT, f'{HF_DIR}/input/{n}', repo_type='model', token=os.environ['HF_TOKEN'])
PROMPT = open(get('prompt.txt'), encoding='utf-8').read()
z = zipfile.ZipFile(get('pilot.zip'))
PHOTOS = {os.path.splitext(n)[0]: Image.open(io.BytesIO(z.read(n))).convert('RGB') for n in sorted(z.namelist())}
print(len(PHOTOS), 'photos | prompt:', len(PROMPT), 'characters')
assert len(PHOTOS) == 50

# %% 3. Model on both GPUs
from transformers import AutoProcessor, AutoModelForImageTextToText
proc = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.float16, device_map='auto',
                                                    max_memory={0: '13GiB', 1: '13GiB'}).eval()
print('layers per device:', pd.Series([str(v) for v in model.hf_device_map.values()]).value_counts().to_dict(), f'| {time.time() - T0:.0f} s')

# %% 4. One answer per photo
def as_json(t):
    a, b = t.find('{'), t.rfind('}')
    try: return json.loads(t[a:b + 1])
    except Exception: return None

def ask(im):
    if min(im.size) < MIN_SIDE:
        k = MIN_SIDE / min(im.size); im = im.resize((round(im.width * k), round(im.height * k)), Image.BICUBIC)
    msg = [{'role': 'user', 'content': [{'type': 'image', 'image': im}, {'type': 'text', 'text': PROMPT}]}]
    x = proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(model.device)
    with torch.no_grad():
        y = model.generate(**x, max_new_tokens=MAX_NEW, do_sample=False)
    new = y[0, x['input_ids'].shape[1]:]
    return proc.decode(new, skip_special_tokens=True), int(x['input_ids'].shape[1]), int(len(new))

rows = []
for n, (pid, im) in enumerate(PHOTOS.items()):
    t = time.time(); raw, n_in, n_out = ask(im)
    rows.append({'pilot_id': pid, 'valid_json': as_json(raw) is not None, 'in_tokens': n_in, 'out_tokens': n_out,
                 'cut_off': n_out >= MAX_NEW, 'seconds': round(time.time() - t, 1), 'raw': raw})
    print(pid, rows[-1]['valid_json'], n_in, n_out, rows[-1]['seconds'], flush=True)
    if n % 10 == 9:
        pd.DataFrame(rows).to_csv(f'{OUT}/qwen_answers.csv', index=False); save(f'{n + 1} photos')

# %% 5. Summary and save
A = pd.DataFrame(rows); A.to_csv(f'{OUT}/qwen_answers.csv', index=False)
J = [as_json(r) or {} for r in A.raw]
signs = pd.DataFrame([j.get('signs', {}) if isinstance(j.get('signs', {}), dict) else {} for j in J]).astype(str)
summ = {'model': MODEL, 'precision': 'float16, two GPUs', 'photos': len(A), 'valid_json': int(A.valid_json.sum()),
        'cut_off': int(A.cut_off.sum()), 'seconds_per_photo': round(float(A.seconds.mean()), 1),
        'in_tokens_mean': round(float(A.in_tokens.mean())), 'out_tokens_mean': round(float(A.out_tokens.mean())),
        'hours_for_3988_photos': round(float(A.seconds.mean()) * 3988 / 3600, 1),
        'sign_answers': {c: signs[c].str.lower().value_counts().to_dict() for c in signs.columns},
        'gpu_memory_GiB': [round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(NGPU)],
        'transformers': transformers.__version__, 'minutes': round((time.time() - T0) / 60, 1)}
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1); print(json.dumps(summ, indent=1))
save('pilot done')
