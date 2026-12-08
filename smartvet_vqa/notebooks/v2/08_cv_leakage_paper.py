# %% [markdown]
# # Notebook 08: how much do copies and shortcuts inflate cattle disease classifiers? (computer-vision paper)
# **Settings:** GPU **T4 x2**, Internet ON, Kaggle Secret `HF_TOKEN` (a token that can write to `zahir9897/smartvet-sg-results`). If the GitHub repo SMARTVET is private, also a Kaggle Secret `GITHUB_TOKEN` (read access to that repo). Attach the Kaggle datasets named in `EXTRA_SETS` (Add Input). Run with **Save Version -> Save & Run All (Commit)**. Everything is saved to Hugging Face `smartvet-sg-results/nb08_cv_paper_v1/` while it runs.
#
# **Scope:** image classifiers only (FMD, LSD, Healthy). No sign layer, no decoder, no chat.
#
# **What it measures**
# 1. **Copies in the data:** exact copies (same file), near copies (image hash), similar copies (rotated, mirrored, cropped, same scene; embedding search). Inside our dataset and inside each public set, and between them.
# 2. **Main ladder, 5 models x 3 seeds:** random 5-fold (copies cross folds) -> grouped 5-fold (no copies) -> photos from other sources. Every internal photo is tested once per protocol, so the test set is all 2,317 photos, not 224.
# 3. **Where the gain comes from:** photos with a copy in training against photos with none, by copy type.
# 4. **The released split against the clean split,** all models (the old result was EfficientNet-B0 only).
# 5. **Planted copies (controlled test):** the same test photos, with a copy of 10 / 25 / 50 / 100% of them added to training, and by copy type (exact, mirrored, rotated, cropped).
# 6. **Shortcuts:** body part shown, 4x4 and 8x8 thumbnails, colours; accuracy per body part; photos whose class is unusual for their body part; changed test photos (no colour, 8x8 pixels, shuffled blocks, centre hidden, border hidden).
# 7. **Public sets:** random against grouped folds inside each public set.
# 8. **Size and speed:** parameters, GFLOPs, file size, GPU and CPU time per image, training time, GPU memory.
#
# **Numbers reported for every test:** accuracy, balanced accuracy, macro-F1, per-class precision / recall / F1, MCC, kappa, AUROC, sick animals called Healthy (miss rate), healthy animals cleared, ECE, Brier score, NLL. Mean and SD over seeds, bootstrap intervals over copy groups, McNemar test with Holm correction.
#
# **Two GPUs:** one worker process per GPU takes jobs from one queue. Images are cached once and augmented on the GPU, so the CPU does not slow the GPUs. GPU load is logged to `gpu_utilisation.csv`.
#
# **If the session stops:** run the notebook again. Finished jobs are loaded from Hugging Face and skipped. Change `TAG` only if you change the training settings.
#
# **Honesty:** labels of public sets come from folder names (UNVERIFIED). Fixed recipe, fixed number of epochs, last weights; nothing is chosen on test photos. Speed is measured on the Kaggle machine, not on a phone.

# %% [markdown]
# ## Cell 1: Setup and settings

# %% 1. Setup
import os, sys, json, subprocess, time, glob, shutil
os.environ['SMARTVET_WORK'] = '/tmp/smartvet'      # downloaded images go here, not into the saved notebook output
subprocess.run('pip install -q timm imagehash fvcore', shell=True)
subprocess.run('rm -rf /kaggle/working/SMARTVET', shell=True)
from kaggle_secrets import UserSecretsClient
def clone_repo(dst, url='https://github.com/Zahir-Ahmad9897/SMARTVET'):
    """Clone the code. A private repo needs the Kaggle secret GITHUB_TOKEN (read access to the repo is enough)."""
    import base64
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0')
    try: gh = (UserSecretsClient().get_secret('GITHUB_TOKEN') or '').strip()
    except Exception: gh = ''
    if gh:                                         # sent as a request header: not printed, not written into the cloned folder
        b64 = base64.b64encode(f'x-access-token:{gh}'.encode()).decode()
        env.update(GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='http.https://github.com/.extraheader', GIT_CONFIG_VALUE_0=f'AUTHORIZATION: basic {b64}')
    r = subprocess.run(['git', 'clone', '--depth', '1', url, dst], env=env, capture_output=True, text=True)
    if r.returncode:
        why = 'the secret GITHUB_TOKEN was used but GitHub refused it (wrong, expired, or no access to this repo)' if gh else 'no secret GITHUB_TOKEN was found'
        raise RuntimeError(f'git clone failed: {why}. Make the GitHub repo SMARTVET public, OR add a Kaggle secret GITHUB_TOKEN '
                           '(GitHub token with read access to SMARTVET) and switch it on for this notebook. Internet must be ON.')
    print('code cloned', '(with GITHUB_TOKEN)' if gh else '(public repo)')
clone_repo('/kaggle/working/SMARTVET')
ROOT = '/kaggle/working/SMARTVET/smartvet_vqa'
sys.path.insert(0, ROOT)
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')

TAG = 'v2'                                         # v1 = first run (our photos + Zenodo). v2 = the public Kaggle sets below added: new copy groups and folds
MODELS = ['efficientnet_b0', 'resnet50', 'convnext_tiny', 'mobilenetv4_m', 'deit_small']
SEEDS = [42, 43, 44, 45, 46]                       # five seeds (the first run, v1, had 42-44)
K = 5                                              # folds
EXTRA_MODELS = ['efficientnet_b0', 'deit_small']   # one CNN and one transformer for the three extra checks (cell 9c)
FOLD_SEED_B = 7                                    # seed of the second fold assignment (the main folds use 42)
TRAIN = {'epochs': 12, 'bs': 32, 'size': 224, 'wd': 0.05, 'label_smoothing': 0.1}
CACHE_PX = 256
HASH_THR = 6                                       # near copy: pHash and dHash distance <= 6 (same as 07c)
SIM_THR = 0.93                                     # similar copy: rotation-aware embedding similarity (same as 07c-D)
DOSE_RATES = [0.1, 0.25, 0.5, 1.0]                 # share of test photos with a planted copy in training
TYPE_RATE = 0.5                                    # rate used to compare the copy types
BUDGET_H = 10.0                                    # workers start no new job after this many hours
NEW_MENDELEY = ['ggpwpscjvm']                      # new FMD-LSD field set (not hand-checked yet: audit and public-set test only)
def kaggle_input(slug):
    """Folder of an attached Kaggle dataset (the mount path is not the same on every Kaggle version)."""
    hits = [p for pat in ['/kaggle/input/%s', '/kaggle/input/*/%s', '/kaggle/input/*/*/%s'] for p in sorted(glob.glob(pat % slug))]
    assert hits, f'dataset {slug} is not attached (Add Input). Attached now: ' + str(glob.glob('/kaggle/input/*'))
    return hits[0]
EXTRA_SETS = {'cowhealth6k_full': 'cowhealth-6k-cow-disease-detection',     # the full Kaggle collection our 2,317 photos were taken from
              'kaggle_lumpy_1024': 'lumpy-skin-images-dataset'}             # LSD / normal skin, 1,024 photos
EXTRA_DIRS = {name: kaggle_input(slug) for name, slug in EXTRA_SETS.items()}
EXTRA_SKIP = ['/Mastitis/']                        # folders left out (its "normal teats" folder would be read as Healthy)
OUT = '/kaggle/working/results08'; RUNS = f'{OUT}/runs'; TAB = f'{OUT}/tables'; FRO = f'{OUT}/frozen'
WORKDIR = '/tmp/nb08'; HF_DIR = f'nb08_cv_paper_{TAG}'; HF_OUT = 'zahir9897/smartvet-sg-results'
for d in [RUNS, TAB, FRO, WORKDIR]: os.makedirs(d, exist_ok=True)

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
TOKEN = os.environ['HF_TOKEN']; api = HfApi(token=TOKEN)
try: print('Hugging Face login OK:', api.whoami()['name'])
except Exception as e: raise RuntimeError('The Kaggle secret HF_TOKEN is not valid. Make a new write token on Hugging Face and save it as the secret HF_TOKEN.') from e
def save_to_hf(msg):
    for attempt in range(3):
        try:
            api.upload_folder(folder_path=OUT, repo_id=HF_OUT, repo_type='model', path_in_repo=HF_DIR, commit_message=f'nb08: {msg}',
                              ignore_patterns=['*.lock', '*.tmp.npz'])
            print('saved to HF:', msg); return
        except Exception as e:
            print('HF upload failed, retrying:', type(e).__name__, str(e)[:200]); time.sleep(30)
try:                                               # results of an earlier session
    prev = snapshot_download(HF_OUT, repo_type='model', allow_patterns=[f'{HF_DIR}/*'], local_dir='/tmp/nb08_prev', token=TOKEN)
    if os.path.isdir(f'{prev}/{HF_DIR}'): shutil.copytree(f'{prev}/{HF_DIR}', OUT, dirs_exist_ok=True)
except Exception as e:
    print('no earlier results loaded:', type(e).__name__)
RESUMED = os.path.exists(f'{FRO}/images.csv')
print('earlier session found:', RESUMED, '| finished jobs loaded:', len(glob.glob(f'{RUNS}/*.npz')))

subprocess.run(f'cd {ROOT} && python -m pytest -q tests', shell=True)
import numpy as np, pandas as pd, torch
from tqdm.auto import tqdm
from IPython.display import display
NGPU = torch.cuda.device_count()
print('GPUs:', NGPU, [torch.cuda.get_device_name(i) for i in range(NGPU)])
assert NGPU >= 1, 'no GPU: set Accelerator to GPU T4 x2'
T0 = time.time()
def elapsed(): return f'{(time.time() - T0) / 60:.1f} min'

# %% [markdown]
# ## Cell 2: Internal data (dataset labels, body part shown, the released split and the clean split, vet diagnosis where it exists)

# %% 2. Internal data
from smartvet.config import CLASSES
from smartvet.data.load import load_internal
from smartvet.eval import leak, audit
df = load_internal()
sp = pd.read_csv(hf_hub_download('zahir9897/smartvet-cnn-baselines', 'results/splits.csv', token=TOKEN))
sp = sp[['id', 'split_clean', 'split_leak', 'view', 'group_id']].rename(columns={'group_id': 'old_group'})
df = df[['id', 'path', 'disease', 'source']].merge(sp, on='id', how='inner').sort_values('id').reset_index(drop=True)
df['vet_status'] = 'none'; df['vet_label'] = ''
try:
    vb = pd.read_csv(hf_hub_download(HF_OUT, 'nb07c_B/chosen_decisions.csv', token=TOKEN))
    vb = vb[vb.split == 'test'].drop_duplicates('id'); vb.index = vb.id.astype(str)
    df['vet_status'] = df.id.astype(str).map(vb.vet_status).fillna('none').values
    df['vet_label'] = np.where(df.vet_status == 'confirmed', df.id.astype(str).map(vb.label).fillna('').values, '')
    print('vet status:', df.vet_status.value_counts().to_dict())
except Exception as e:
    print('vet labels not loaded (the vet table is skipped):', type(e).__name__, str(e)[:120])
print(df.groupby(['split_leak', 'disease']).size().unstack(fill_value=0)); print(pd.crosstab(df['view'], df.disease))

# %% [markdown]
# ## Cell 3: Public sets (labels from folder names: UNVERIFIED)

# %% 3. Public sets
from smartvet.data.external import load_external, download_mendeley, scan_folder, readable
ext = load_external(EXTRA_DIRS)
if len(ext) and EXTRA_SKIP: ext = ext[~ext.id.str.contains('|'.join(EXTRA_SKIP))].reset_index(drop=True)
if not len(ext): ext = pd.DataFrame(columns=['id', 'path', 'disease', 'source']); print('WARNING: no public set was downloaded; the external rows will be missing')
for ds in NEW_MENDELEY:
    try:
        d = scan_folder(download_mendeley(ds), f'mendeley_{ds}')
        d = d[d.path.map(readable)].reset_index(drop=True)
        print(f'mendeley_{ds}: {len(d)} labelled photos |', d.disease.value_counts().to_dict())
        print('  folder -> label (check by eye):', d.groupby(d.id.str.split(':').str[1].str.split('/').str[:-1].str.join('/')).disease.agg(lambda s: s.value_counts().to_dict()).head(12).to_dict())
        ext = pd.concat([ext, d], ignore_index=True)
    except Exception as e:
        print(f'mendeley_{ds} not added:', type(e).__name__, str(e)[:160])
ext = ext[['id', 'path', 'disease', 'source']].sort_values('id').reset_index(drop=True)
REAL = pd.concat([df, ext], ignore_index=True)
for c in ['split_clean', 'split_leak', 'view', 'vet_status', 'vet_label']: REAL[c] = REAL[c].fillna('')
REAL['old_group'] = REAL.old_group.fillna(-1).astype(int)
REAL['y'] = REAL.disease.map({c: i for i, c in enumerate(CLASSES)}).astype(int)
REAL['vet_y'] = REAL.vet_label.map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).astype(int)
print(REAL.groupby(['source', 'disease']).size().unstack(fill_value=0)); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 4: Copies (exact, near, similar), copy groups, folds, and which test photos have a copy in training
# The groups and folds are made once, saved to HF (`frozen/`), and loaded by every later session, so the photos in each fold cannot change.

# %% 4. Copies and folds
if RESUMED:
    T = pd.read_csv(f'{FRO}/images.csv', keep_default_na=False); PAIRS = pd.read_csv(f'{FRO}/pairs.csv')
    path = dict(zip(REAL.id, REAL.path)); real = (T.kind == 'real').values
    miss = [i for i in T.id[real] if i not in path]
    assert not miss, f'{len(miss)} photos of the first session are missing now (a download failed?), e.g. {miss[:3]}. Run again, or set a new TAG to start fresh.'
    T['path'] = T.id.map(path).fillna('')
    print('copy groups and folds LOADED from HF | photos:', int(real.sum()), '| new photos ignored:', len(set(REAL.id) - set(T.id)))
else:
    from smartvet.model.feats import TokenEncoder, rotation_embeddings, rotation_similarity
    T = REAL.copy(); it = (T.source == 'internal').values
    md5 = [leak.md5_file(p) for p in tqdm(T.path, desc='file hashes')]
    hp = leak.hash_pairs(T.path.values, HASH_THR); print('near-copy pairs (image hash):', len(hp), '| elapsed', elapsed())
    teacher = TokenEncoder('dinov2_b', size=252)
    SIM = rotation_similarity(rotation_embeddings(teacher, T.path.values, size=252))
    teacher.cpu(); del teacher; torch.cuda.empty_cache()
    sens = []
    for thr in [0.90, SIM_THR, 0.96]:
        i, j = np.where(np.triu(SIM >= thr, 1))
        if len(i) > 3_000_000: print(f'threshold {thr}: {len(i)} pairs, too many to list, skipped'); continue
        P = leak.pair_table(md5, hp, (i, j, SIM[i, j])); g = leak.groups_from_pairs(T.id.values, P.i, P.j)
        sens.append({'similarity_threshold': thr, 'pairs': len(P), **{'internal_' + k: v for k, v in leak.group_stats(g[it]).items()},
                     **{'all_' + k: v for k, v in leak.group_stats(g).items()}})
        if thr == SIM_THR: PAIRS, T['dup_group'] = P, g
        else: T['dup_group_s%03d' % round(100 * thr)] = g               # copy groups under another rule (cell 9c)
    del SIM
    sens.append({'similarity_threshold': 'old groups (first baseline notebook), internal only',
                 **{'internal_' + k: v for k, v in leak.group_stats(T.old_group.values[it]).items()}})
    pd.DataFrame(sens).to_csv(f'{FRO}/threshold_sensitivity.csv', index=False); print(pd.DataFrame(sens).round(3).to_string(index=False))
    st = leak.group_stats(T.dup_group.values[it])
    if st['largest_group'] > 0.05 * it.sum(): print(f"WARNING: the largest copy group has {st['largest_group']} photos. Look at it before trusting the groups.")
    for c in ['random5', 'group5', 'pub_random5', 'pub_group5']: T[c] = -1
    T.loc[it, 'random5'], T.loc[it, 'group5'] = leak.make_folds(T.y.values[it], T.dup_group.values[it], K, 42)
    for s in sorted(set(T.source[~it])):
        m = (T.source == s).values; n_c = T.y[m].value_counts(); m &= T.y.isin(n_c.index[n_c >= 4 * K]).values
        if m.sum() >= 300 and T.y[m].nunique() >= 2:
            try: T.loc[m, 'pub_random5'], T.loc[m, 'pub_group5'] = leak.make_folds(T.y.values[m], T.dup_group.values[m], K, 42)
            except Exception as e: print(f'{s}: no folds ({type(e).__name__}: {e})')
        else: print(f'{s}: no random-vs-grouped test (needs 2 classes and 300 photos; has {int(m.sum())} photos, {T.y[m].nunique()} classes)')
    T['ext_clean'] = ~it & ~T.dup_group.isin(set(T.dup_group[it])).values
    part = lambda col: np.where(it & T[col].isin(['train', 'val']).values, 0, np.where(it & (T[col] == 'test').values, 1, -1))
    G = T.dup_group.values
    T['leak_random5'] = leak.leak_types(T.random5.values, PAIRS, G); T['leak_group5'] = leak.leak_types(T.group5.values, PAIRS, G)
    T['leak_orig'] = leak.leak_types(part('split_leak'), PAIRS, G); T['leak_clean'] = leak.leak_types(part('split_clean'), PAIRS, G)
    T['random5_b'] = -1; T['group5_b'] = -1                              # second fold assignment
    T.loc[it, 'random5_b'], T.loc[it, 'group5_b'] = leak.make_folds(T.y.values[it], T.dup_group.values[it], K, FOLD_SEED_B)
    for c in [c for c in T.columns if c.startswith('dup_group_s')]:      # grouped folds under the other copy rules
        n_ = 'group5_' + c[len('dup_group_'):]; T[n_] = -1; T.loc[it, n_] = leak.make_folds(T.y.values[it], T[c].values[it], K, 42)[1]
        T['leak_' + n_] = leak.leak_types(T[n_].values, PAIRS, G)        # test photos that still have a main-rule copy in training
    T['leak_pub_random5'] = ''
    for s in sorted(set(T.source[T.pub_random5 >= 0])):
        m = (T.source == s).values; T.loc[m, 'leak_pub_random5'] = leak.leak_types(np.where(m, T.pub_random5.values, -1), PAIRS, G)[m]
    assert (T.leak_group5[it] == '').all(), 'a copy group crosses the grouped folds'
    te0_, tr0_ = np.where(it & (T.group5 == 0).values)[0], np.where(it & (T.group5 != 0).values)[0]
    T = leak.add_copies(T, np.r_[te0_, leak.control_bases(T, te0_, tr0_)])    # planted copies: test photos of grouped fold 0, and as many training photos (size control)
    T.drop(columns=['path']).to_csv(f'{FRO}/images.csv', index=False); PAIRS.to_csv(f'{FRO}/pairs.csv', index=False)
real = (T.kind == 'real').values; it = real & (T.source == 'internal').values; N_REAL = int(real.sum())
named = {'released split, test part': T.leak_orig[it & (T.split_leak == 'test').values], 'clean split, test part': T.leak_clean[it & (T.split_clean == 'test').values],
         'internal random 5-fold': T.leak_random5[it], 'internal grouped 5-fold': T.leak_group5[it]}
for s in sorted(set(T.source[real & (T.pub_random5 >= 0).values])): named[f'{s} random 5-fold'] = T.leak_pub_random5[real & (T.source == s).values & (T.pub_random5 >= 0).values]
LR = audit.leak_rates(named); LR.to_csv(f'{TAB}/leak_rates.csv', index=False)
print('\n=== share of TEST photos with a copy in training ===\n', LR.round(3).to_string(index=False))
AS, AX = audit.audit_sources(T, PAIRS, CLASSES)
print('\n=== copies inside each source ===\n', AS.round(3).to_string(index=False))
if len(AX): print('\n=== copy pairs between sources ===\n', AX.to_string(index=False))
print('external photos linked to an internal photo (kept out of the external test):', int((real & ~it & ~T.ext_clean.values).sum()), '| elapsed', elapsed())

# %% [markdown]
# ## Cell 5: Image cache (256 px, once), planted copies, and the job list

# %% 5. Cache and jobs
from smartvet.data.cache import build_cache
from smartvet.model import cvtrain
cache = build_cache(T.path.values[real], f'{WORKDIR}/cache.npy', CACHE_PX, extra=int((~real).sum()))
leak.fill_copies(cache, T); cache.flush(); del cache
np.save(f'{WORKDIR}/labels.npy', T.y.values.astype(np.int64))
S, JOBS = leak.build_plan(T, MODELS, SEEDS, K, DOSE_RATES, TYPE_RATE, controls=cvtrain.CONTROLS)
XJ = leak.extra_plan(T, S, EXTRA_MODELS, SEEDS, K, DOSE_RATES) if hasattr(leak, 'extra_plan') else []
cut = next((n for n, j in enumerate(JOBS) if j['seed'] != SEEDS[0]), len(JOBS)); JOBS = JOBS[:cut] + XJ + JOBS[cut:]   # extra checks run right after the first seed
CFG = {**TRAIN, 'n_cls': len(CLASSES), 'models': MODELS, 'cache_px': CACHE_PX, 'hash_thr': HASH_THR, 'sim_thr': SIM_THR,
       'lr': {m: cvtrain.MODELS[m]['lr'] for m in MODELS}, 'timm': {m: cvtrain.MODELS[m]['timm'] for m in MODELS}}
if RESUMED:
    old = json.load(open(f'{FRO}/config.json')); old_ids = [j['id'] for j in json.load(open(f'{FRO}/jobs.json'))]
    assert all(old.get(k) == v for k, v in CFG.items() if k != 'models'), 'training settings changed since the first session: set a new TAG'
    assert set(old_ids) >= {j['id'] for j in JOBS} or set(old_ids) <= {j['id'] for j in JOBS}, 'the job list does not match the first session: set a new TAG'
S['smoke.tr'], S['smoke.te'] = S['int.group5.f0.tr'][:96], S['int.group5.f0.te'][:64]
np.savez(f'{WORKDIR}/sets.npz', **S); np.savez(f'{FRO}/sets.npz', **S)
for d in [WORKDIR, FRO]:
    json.dump(CFG, open(f'{d}/config.json', 'w'), indent=1); json.dump(JOBS, open(f'{d}/jobs.json', 'w'))
print('jobs:', len(JOBS), pd.Series([j['exp'] for j in JOBS]).value_counts().to_dict(), '| already done:', sum(os.path.exists(f"{RUNS}/{j['id']}.npz") for j in JOBS))
print('photos per grouped fold:', [len(S[f'int.group5.f{f}.te']) for f in range(K)], '| external test photos:', len(S['ext']), '| planted copies:', int((~real).sum()))
save_to_hf('frozen groups, folds and job list'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 6: Short test of every model (1 epoch, 96 photos). A problem shows here in 2 minutes, not after hours.

# %% 6. Smoke test
smoke = [{'id': f'smoke.{m}', 'exp': 'smoke', 'data': 'internal', 'proto': 'group5', 'fold': 0, 'model': m, 'seed': 0, 'train': 'smoke.tr',
          'evals': {'test': 'smoke.te'}, 'controls': cvtrain.CONTROLS, 'epochs': 1} for m in MODELS]
json.dump(smoke, open(f'{WORKDIR}/jobs_smoke.json', 'w'))
shutil.rmtree(f'{WORKDIR}/smoke_runs', ignore_errors=True)
cvtrain.launch(WORKDIR, [0], jobs_file='jobs_smoke.json', runs=f'{WORKDIR}/smoke_runs', tick=20, cwd=ROOT)
bad = [j['id'] for j in smoke if not os.path.exists(f"{WORKDIR}/smoke_runs/{j['id']}.npz")]
if bad:
    print(open(f'{WORKDIR}/worker_0_jobs_smoke.log').read()[-4000:])
    raise RuntimeError(f'smoke test failed for {bad}: fix this before the long run')
for j in smoke:
    m = json.load(open(f"{WORKDIR}/smoke_runs/{j['id']}.json")); print(f"{j['model']:16s} ok | {m['total_s']:.0f} s | GPU memory {m['peak_mem_mb']:.0f} MB")
print('elapsed', elapsed())

# %% [markdown]
# ## Cell 7: All jobs, one worker per GPU, saved to HF every 15 minutes
# Order: all of seed 42 first (main ladder, released split, planted copies, public sets), then seeds 43 and 44. If the time budget ends, the tables below use what is finished and a second run of the notebook continues.

# %% 7. Train (both GPUs)
if os.path.exists(f'{WORKDIR}/gpu_util.csv'): os.remove(f'{WORKDIR}/gpu_util.csv')
DEADLINE = T0 + BUDGET_H * 3600; state = {'saved': time.time(), 'start': time.time(), 'done0': None}
def tick(done, failed):
    if state['done0'] is None: state['done0'] = done
    rate = (done - state['done0']) / max(1e-9, time.time() - state['start']); left = len(JOBS) - done
    try: load = ' | GPU load % / MB: ' + '  '.join(l.split(',', 1)[1] for l in open(f'{WORKDIR}/gpu_util.csv').read().strip().splitlines()[-NGPU:])
    except Exception: load = ''
    print(f'{done}/{len(JOBS)} jobs done, {failed} failed | {elapsed()} | about {left / rate / 3600:.1f} h left' if rate > 0 else f'{done}/{len(JOBS)} jobs done | {elapsed()}', load)
    if time.time() - state['saved'] > 900: save_to_hf(f'{done} jobs'); state['saved'] = time.time()
codes = cvtrain.launch(WORKDIR, list(range(NGPU)), deadline=DEADLINE, runs=RUNS, tick=120, on_tick=tick, cwd=ROOT)
DONE = sum(os.path.exists(f"{RUNS}/{j['id']}.npz") for j in JOBS); ERR = sorted(glob.glob(f'{RUNS}/*.err'))
print(f'workers ended with codes {codes} | jobs done {DONE}/{len(JOBS)} | failed {len(ERR)} | elapsed', elapsed())
for e in ERR[:3]: print('---', os.path.basename(e), '\n', open(e).read()[-800:])
for g in range(NGPU): shutil.copy(f'{WORKDIR}/worker_{g}_jobs.log', f'{OUT}/worker_{g}.log')
try:
    U = pd.read_csv(f'{WORKDIR}/gpu_util.csv', names=['time', 'gpu', 'load_percent', 'memory_mb']); U.to_csv(f'{OUT}/gpu_utilisation.csv', index=False)
    print('GPU use during training (mean load %, peak memory MB):\n', U.groupby('gpu').agg(mean_load=('load_percent', 'mean'), peak_memory_mb=('memory_mb', 'max')).round(1).to_string())
except Exception as e: print('no GPU log:', type(e).__name__)
if DONE < len(JOBS): print(f'NOTE: {len(JOBS) - DONE} jobs are not done. The tables below use the finished jobs. Run the notebook again to continue.')
save_to_hf(f'training, {DONE} of {len(JOBS)} jobs')

# %% [markdown]
# ## Cell 8: Size and speed of the models (GPUs idle now; Kaggle machine, not a phone)

# %% 8. Size and speed
subprocess.run([sys.executable, '-m', 'smartvet.model.cvtrain', '--work', WORKDIR, '--profile'], cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'})
EFF = json.load(open(f'{WORKDIR}/efficiency.json')) if os.path.exists(f'{WORKDIR}/efficiency.json') else []

# %% [markdown]
# ## Cell 9: Tables (saved as CSV in `tables/`)

# %% 9. Tables
cache = np.load(f'{WORKDIR}/cache.npy', mmap_mode='r')
R = audit.build_tables(T, PAIRS, S, JOBS, RUNS, TAB, CLASSES, eff_rows=EFF, F=audit.shortcut_features(cache, N_REAL))
def show(name, title, cols=None, r=3):
    if name in R:
        d = R[name]; d = d[[c for c in cols if c in d]] if cols else d
        print(f'\n=== {title} ===\n', d.round(r).to_string(index=not isinstance(d.index, pd.RangeIndex)))
    else: print(f'\n=== {title} === not available (jobs not finished)')
show('main_ladder', 'MAIN LADDER: mean over seeds (SD in *_sd)', ['test', 'model', 'n', 'acc', 'acc_sd', 'balanced_acc', 'macro_f1_present', 'mcc', 'auroc_macro',
     'recall_FMD', 'recall_LSD', 'recall_Healthy', 'miss_rate', 'healthy_cleared', 'ece', 'seeds'])
show('inflation', 'INFLATION: random folds minus grouped folds, same photos (95% bootstrap interval over copy groups)')
show('leaked_subsets', 'WHERE THE GAIN IS: photos with a copy in another fold against photos with none')
show('released_vs_clean_split', 'RELEASED SPLIT against CLEAN SPLIT', ['proto', 'model', 'n', 'acc', 'acc_sd', 'macro_f1', 'miss_rate', 'share_leaked', 'acc_leaked_photos', 'acc_not_leaked_photos', 'seeds'])
show('dose_response', 'PLANTED COPIES: same test photos, more of them copied into training', ['copy_type', 'rate', 'model', 'n', 'n_with_copy', 'acc', 'acc_sd', 'clean_acc', 'inflation',
     'acc_with_copy', 'clean_acc_same_photos', 'acc_without_copy', 'seeds'])
show('shortcut_baselines', 'SHORTCUT BASELINES (cannot see a lesion)')
show('class_by_body_part', 'CLASS by BODY PART SHOWN (internal photos)')
show('accuracy_by_body_part', 'MODEL ACCURACY by BODY PART SHOWN')
show('accuracy_usual_vs_unusual_class', 'ACCURACY when the class is the usual one for the body part, and when it is not')
show('image_controls', 'CHANGED TEST PHOTOS (accuracy)')
show('public_sets_inflation', 'PUBLIC SETS: random folds minus grouped folds inside each set')
show('public_to_internal', 'TRAINED ON A PUBLIC SET, TESTED ON OUR PHOTOS', ['data', 'proto', 'model', 'n', 'acc', 'balanced_acc', 'macro_f1_present', 'miss_rate'])
show('vet_confirmed_subset', 'VET-CONFIRMED PHOTOS (AI-assisted vet labels)')
show('efficiency', 'SIZE AND SPEED', None, 2)
def group_counted_once(cvf, n_boot=2000, seed=0):
    """Accuracy with each copy group counted once (a group of 10 copies weighs the same as one single photo).
    Only seeds that are complete under BOTH split types are used, so the two columns always score the same photos.
    Returns (table per model and split type, table of the paired gap per model and seed). The interval is a bootstrap over copy groups."""
    cvf = cvf[cvf['data'] == 'internal'] if 'data' in cvf else cvf
    cnt = cvf.groupby(['model', 'proto', 'seed'])['idx'].nunique().unstack('proto'); full = cvf['idx'].nunique()
    ok = cnt[(cnt.get('random5', 0) == full) & (cnt.get('group5', 0) == full)].index
    A, B = [], []; rng = np.random.default_rng(seed)
    for m in sorted(set(i[0] for i in ok)):
        seeds = sorted(s for mm, s in ok if mm == m); d = cvf[(cvf['model'] == m) & cvf['seed'].isin(seeds)]
        g = d.groupby(['proto', 'seed', 'group'])['correct'].mean().unstack('group')          # rows (split type, seed), columns copy group
        per_seed = g.mean(axis=1).unstack('proto'); diff = (g.loc['random5'] - g.loc['group5'])  # rows seed, columns copy group
        dm = diff.mean(axis=0).to_numpy(); boot = dm[rng.integers(0, len(dm), (n_boot, len(dm)))].mean(axis=1)
        for p in ['random5', 'group5']:
            A.append({'model': m, 'proto': p, 'photos': int(d[d['proto'] == p]['idx'].nunique()), 'groups': int(g.shape[1]), 'seeds': len(seeds),
                      'acc_per_photo': d[d['proto'] == p]['correct'].mean(), 'acc_group_counted_once': per_seed[p].mean(),
                      'sd_over_seeds': per_seed[p].std() if len(seeds) > 1 else np.nan, 'gap_random_minus_grouped': dm.mean(),
                      'gap_lo': np.percentile(boot, 2.5), 'gap_hi': np.percentile(boot, 97.5)})
        for s in seeds: B.append({'model': m, 'seed': s, 'gap_random_minus_grouped': diff.loc[s].mean()})
    return pd.DataFrame(A), pd.DataFrame(B), sorted(set(cnt.index) - set(ok))
SKIPPED = []                                       # parts of this run that are missing; listed in cell 11
try:
    G1, G1S, part = group_counted_once(R['_frames']['cv'])
    G1.to_csv(f'{TAB}/group_counted_once.csv', index=False); G1S.to_csv(f'{TAB}/group_counted_once_per_seed.csv', index=False)
    print('\n=== EACH COPY GROUP COUNTED ONCE (gap = random minus grouped, 95% bootstrap interval over copy groups) ===\n', G1.round(4).to_string(index=False))
    print('\npaired gap per seed:\n', G1S.pivot(index='model', columns='seed', values='gap_random_minus_grouped').round(4).to_string())
    if part: SKIPPED.append(f'group-counted-once table: {len(part)} (model, seed) pairs left out, not finished under both split types: {part[:6]}')
except Exception as e: print('[group counted once] skipped:', type(e).__name__, e); SKIPPED.append(f'group-counted-once table: {type(e).__name__}')
save_to_hf('tables'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 9c: Three extra checks (two models, to save time)
# 1. **Second fold assignment:** the folds are made again with another seed. Does the gap stay?
# 2. **Another copy rule:** grouped folds made with a stricter (0.96) and a looser (0.90) similarity threshold. Does the gap depend on the rule?
# 3. **Size control for planted copies:** the same number and types of copies, but of training photos. Is the gain from seeing a copy of the test photo, or only from a bigger training set?

# %% 9c. Extra checks
def acc_table(d, by):
    """Per-photo accuracy per group of rows, with the number of photos, so an unfinished part is easy to see."""
    return d.groupby(by).agg(photos=('idx', 'nunique'), acc=('correct', 'mean')).reset_index()
try:
    runs = audit.read_runs(RUNS, [j for j in JOBS if j['exp'] in ('cv2', 'cvrule', 'dosectl')]); cvA = R['_frames']['cv']
    cv1 = cvA[(cvA['data'] == 'internal') & (cvA.seed == SEEDS[0]) & cvA.model.isin(EXTRA_MODELS)]; n_int = int(it.sum())
    # 1. second fold assignment
    c2 = audit.frame(runs, T, 'cv2')
    if len(c2):
        A = []
        for name, d in [(f'first (fold seed 42)', cv1), (f'second (fold seed {FOLD_SEED_B})', c2)]:
            g, _, part = group_counted_once(d); g.insert(0, 'fold_assignment', name)
            w = g.pivot(index='model', columns='proto', values='acc_per_photo'); g['gap_per_photo'] = g.model.map(w['random5'] - w['group5']); A.append(g)
            if part: SKIPPED.append(f'second fold assignment, {name}: not finished for {part}')
        A = pd.concat(A, ignore_index=True); A.to_csv(f'{TAB}/second_fold_assignment.csv', index=False)
        print('\n=== SECOND FOLD ASSIGNMENT (training seed %d) ===\n' % SEEDS[0], A.round(4).to_string(index=False))
    else: SKIPPED.append('second fold assignment: no finished jobs')
    # 2. another copy rule
    cr = audit.frame(runs, T, 'cvrule')
    if len(cr):
        B = acc_table(pd.concat([cv1, cr], ignore_index=True), ['model', 'proto']); B = B[B.photos == n_int]
        rnd = B[B.proto == 'random5'].set_index('model').acc; B['gap_random_minus_this'] = B.model.map(rnd) - B.acc
        rule = {'random5': 'none (random folds)', 'group5': f'similarity >= {SIM_THR} (main rule)'}
        B['copy_rule'] = [rule.get(p, 'similarity >= 0.' + p[-2:]) for p in B.proto]
        B['copy_groups'] = [T[it]['dup_group' if p == 'group5' else 'dup_group_' + p.split('_')[-1]].nunique() if p != 'random5' else n_int for p in B.proto]
        B['share_test_photos_with_main_rule_copy_in_training'] = [float((T[it]['leak_' + p] != '').mean()) for p in B.proto]
        B.to_csv(f'{TAB}/copy_rule_sensitivity.csv', index=False)
        print('\n=== ANOTHER COPY RULE (training seed %d) ===\n' % SEEDS[0], B.round(4).to_string(index=False))
    else: SKIPPED.append('copy rule check: no finished jobs (or the other thresholds gave no groups)')
    # 3. size control for planted copies
    dc = audit.frame(runs, T, 'dosectl'); ds = R['_frames']['dose']; C = []
    if len(dc) and len(ds):
        key = ['proto', 'model', 'seed']; a = ds[ds.proto.str.startswith('mix@')].set_index(key + ['idx']).correct; b = dc.set_index(key + ['idx']).correct
        for k_ in sorted(set(a.index.droplevel('idx')) & set(b.index.droplevel('idx'))):
            x, y_ = a.loc[k_], b.loc[k_].reindex(a.loc[k_].index); L = x.index.isin(S[f"dose.r{k_[0].split('@')[1]}.leaked"])
            if y_.isna().any(): continue
            C.append({'rate': float(k_[0].split('@')[1]), 'model': k_[1], 'seed': k_[2], 'n': len(x), 'n_with_copy': int(L.sum()),
                      'acc_copies_of_test_photos': x.mean(), 'acc_copies_of_training_photos': y_.mean(), 'difference': x.mean() - y_.mean(),
                      'difference_on_photos_with_copy': x[L].mean() - y_[L].mean() if L.any() else np.nan,
                      'difference_on_photos_without_copy': x[~L].mean() - y_[~L].mean() if (~L).any() else np.nan})
    if C:
        C = pd.DataFrame(C); C.to_csv(f'{TAB}/planted_copies_control_per_seed.csv', index=False)
        g = C.groupby(['rate', 'model']); CS = g.mean(numeric_only=True).drop(columns=['seed']).join(g.difference.std().rename('difference_sd')).join(g.size().rename('seeds')).reset_index()
        CS.to_csv(f'{TAB}/planted_copies_control.csv', index=False)
        print('\n=== PLANTED COPIES, SIZE CONTROL: copies of test photos against the same number of copies of training photos ===\n', CS.round(4).to_string(index=False))
    else: SKIPPED.append('planted-copy size control: no finished pairs of jobs')
except Exception as e: print('[extra checks] skipped:', type(e).__name__, e); SKIPPED.append(f'extra checks stopped ({type(e).__name__})')
save_to_hf('extra checks'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 9b: A published recipe under both splits (Valerio and Ticona 2026, Vet. Sci. 13(9):962)
# Their recipe, taken from their Methods: frozen pretrained encoder, 224 px with no centre crop, features standardised on the training fold, one linear layer, class-weighted cross-entropy, AdamW (learning rate 1e-3, weight decay 0.01, cosine schedule), batch 64, at most 100 epochs, early stop after 10 epochs with no gain in macro-F1 on an inner grouped validation part, 5 start seeds per fold.
# **Not the same as the paper:** the exact encoder checkpoints are not named there (the `timm` names below are our choice); their hand-cleaned 1,277-photo set is not public as a list, so the recipe runs on our photos and on the public sets; their temperature scaling is left out (it does not change accuracy). So this is their recipe, not a reproduction of their numbers.

# %% 9b. Published recipe (frozen encoder + linear layer)
PUB_ENC = {'ConvNeXt-Base': 'convnext_base.fb_in22k_ft_in1k', 'ResNet50-BiT': 'resnetv2_50x1_bit.goog_in21k_ft_in1k',
           'EfficientNetV2-M': 'tf_efficientnetv2_m.in21k_ft_in1k', 'ViT-B/16 AugReg': 'vit_base_patch16_224.augreg_in21k_ft_in1k',
           'CLIP ViT-B/16': 'vit_base_patch16_clip_224.openai', 'MAE ViT-B/16': 'vit_base_patch16_224.mae'}
PUB_HEAD = {'lr': 1e-3, 'wd': 0.01, 'bs': 64, 'epochs': 100, 'patience': 10, 'inner_val': 0.143, 'seeds': [0, 1, 2, 3, 4]}
def frozen_features(tag, rows, bs=128):
    """Features of the cached photos `rows` from a frozen timm encoder (224 px, no crop, the encoder's own mean and std). Uses every GPU."""
    import timm, torch.nn.functional as Fn
    net = timm.create_model(tag, pretrained=True, num_classes=0).eval()
    mean = torch.tensor(net.pretrained_cfg['mean']).view(1, 3, 1, 1).cuda(); std = torch.tensor(net.pretrained_cfg['std']).view(1, 3, 1, 1).cuda()
    net = torch.nn.DataParallel(net.cuda()) if NGPU > 1 else net.cuda()
    px = np.load(f'{WORKDIR}/cache.npy', mmap_mode='r'); out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for a in range(0, len(rows), bs):
            x = torch.from_numpy(np.ascontiguousarray(px[np.sort(rows[a:a + bs])])).cuda().permute(0, 3, 1, 2).float() / 255
            x = Fn.interpolate(x, size=(224, 224), mode='bilinear', antialias=True, align_corners=False)
            out.append(net((x - mean) / std).float().cpu())
    del net; torch.cuda.empty_cache()
    return torch.cat(out).numpy()
def linear_head(Xtr, ytr, gtr, Xte, seed, n_cls, cfg=PUB_HEAD, dev=None):
    """The head of the published recipe. Returns the predicted class of every test row."""
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import f1_score
    dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu')
    a, v = next(GroupShuffleSplit(1, test_size=cfg['inner_val'], random_state=seed).split(Xtr, ytr, gtr))      # inner part, split by copy group
    mu, sd = Xtr[a].mean(0), Xtr[a].std(0) + 1e-6
    Z = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)
    Xa, Xv, Xt = Z(Xtr[a]), Z(Xtr[v]), Z(Xte); ya = torch.tensor(ytr[a], device=dev)
    cnt = np.bincount(ytr[a], minlength=n_cls).astype(float); wgt = torch.tensor(len(a) / (n_cls * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    torch.manual_seed(seed); head = torch.nn.Linear(Xa.shape[1], n_cls).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg['lr'], weight_decay=cfg['wd']); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg['epochs'])
    gen = torch.Generator(device='cpu').manual_seed(seed); best, keep, bad = -1.0, None, 0
    for ep in range(cfg['epochs']):
        head.train(); order = torch.randperm(len(a), generator=gen).to(dev)
        for b in range(0, len(a), cfg['bs']):
            k = order[b:b + cfg['bs']]; opt.zero_grad(); torch.nn.functional.cross_entropy(head(Xa[k]), ya[k], weight=wgt).backward(); opt.step()
        sched.step(); head.eval()
        with torch.no_grad(): f1 = f1_score(ytr[v], head(Xv).argmax(1).cpu().numpy(), average='macro')
        if f1 > best + 1e-9: best, bad, keep = f1, 0, {n: p.detach().clone() for n, p in head.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg['patience']: break
    head.load_state_dict(keep)
    with torch.no_grad(): return head(Xt).argmax(1).cpu().numpy()
def recipe_rows(F, y, grp, folds, data, enc, cfg=PUB_HEAD):
    """One row per (split type, seed): every photo is predicted once, by the head that did not train on its fold."""
    from sklearn.metrics import balanced_accuracy_score, f1_score
    rows = []; n_cls = int(y.max()) + 1
    for proto, fold in folds.items():
        for seed in cfg['seeds']:
            pred = np.full(len(y), -1)
            for f in sorted(set(fold)):
                te = fold == f; pred[te] = linear_head(F[~te], y[~te], grp[~te], F[te], seed, n_cls, cfg)
            rows.append({'data': data, 'encoder': enc, 'proto': proto, 'seed': seed, 'n': len(y), 'acc': float((pred == y).mean()),
                         'balanced_acc': balanced_accuracy_score(y, pred), 'macro_f1': f1_score(y, pred, average='macro')})
    return rows
def recipe_summary(PR):
    """Mean and SD over seeds, and random folds minus grouped folds (the same photos are scored in both)."""
    m = PR.groupby(['data', 'encoder', 'proto'])[['acc', 'balanced_acc', 'macro_f1']].agg(['mean', 'std'])
    m.columns = [c if s == 'mean' else c + '_sd' for c, s in m.columns]; m = m.reset_index()
    w = m.pivot(index=['data', 'encoder'], columns='proto', values=['acc', 'balanced_acc'])
    if {'random', 'grouped'} <= set(m.proto):
        d = pd.DataFrame({'acc_random_minus_grouped': w['acc']['random'] - w['acc']['grouped'],
                          'balanced_acc_random_minus_grouped': w['balanced_acc']['random'] - w['balanced_acc']['grouped']}).reset_index()
        m = m.merge(d, on=['data', 'encoder'])
    return m
try:
    sets = {'internal': (np.where(it)[0], 'random5', 'group5')}
    for s in sorted(set(T.source[real & (T.pub_random5 >= 0).values])): sets[s] = (np.where(real & (T.source == s).values & (T.pub_random5 >= 0).values)[0], 'pub_random5', 'pub_group5')
    need = np.unique(np.concatenate([v[0] for v in sets.values()])); pos = {r: k for k, r in enumerate(need)}; PR = []
    for enc, tag in PUB_ENC.items():
        try:
            t1 = time.time(); F = frozen_features(tag, need)
            for data, (rows, cr, cg) in sets.items():
                k = np.array([pos[r] for r in rows])
                PR += recipe_rows(F[k], T.y.values[rows], T.dup_group.values[rows], {'random': T[cr].values[rows], 'grouped': T[cg].values[rows]}, data, enc)
            print(f'{enc:18s} ({tag}) done | features {F.shape} | {time.time() - t1:.0f} s')
        except Exception as e: print(f'{enc} skipped:', type(e).__name__, str(e)[:200]); SKIPPED.append(f'published recipe: encoder {enc} skipped ({type(e).__name__})')
        if PR: pd.DataFrame(PR).to_csv(f'{TAB}/published_recipe_per_seed.csv', index=False)
    PS = recipe_summary(pd.DataFrame(PR)); PS.to_csv(f'{TAB}/published_recipe.csv', index=False)
    json.dump({'paper': 'Valerio and Ticona 2026, Vet. Sci. 13(9):962, doi 10.3390/vetsci13090962', 'encoders_timm_our_choice': PUB_ENC, 'head': PUB_HEAD,
               'not_as_in_paper': ['encoder checkpoints not named in the paper', 'data: our photos and public sets, not their cleaned 1,277 photos', 'no temperature scaling']},
              open(f'{TAB}/published_recipe_settings.json', 'w'), indent=1)
    print('\n=== PUBLISHED RECIPE (frozen encoder + linear layer): random folds against grouped folds ===\n', PS.round(4).to_string(index=False))
except Exception as e: print('[published recipe] skipped:', type(e).__name__, e); SKIPPED.append(f'published recipe: stopped ({type(e).__name__})')
save_to_hf('published recipe'); print('elapsed', elapsed())

# %% [markdown]
# ## Cell 10: Figures (saved as PNG in `figures/`)

# %% 10. Figures
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FIG = f'{OUT}/figures'; os.makedirs(FIG, exist_ok=True)
COL = ['#b35806', '#1b7837', '#4d4d4d', '#e08214', '#7fbf7b', '#999999', '#8c510a', '#c51b7d']
def done(fig, name): fig.tight_layout(); fig.savefig(f'{FIG}/{name}.png', dpi=160); display(fig); plt.close(fig)
try:
    L = R['main_ladder']; tests = [t for t in L.test.unique() if t.startswith('internal')] + sorted(t for t in L.test.unique() if t.startswith('external'))
    fig, ax = plt.subplots(figsize=(11, 4.5)); w = 0.8 / len(tests)
    for k, t in enumerate(tests):
        d = L[L.test == t].set_index('model').reindex(MODELS)
        ax.bar(np.arange(len(MODELS)) + k * w, d.acc * 100, w, yerr=d.acc_sd.fillna(0) * 100, capsize=2, color=COL[k % len(COL)], label=t)
    ax.set_xticks(np.arange(len(MODELS)) + 0.4 - w / 2); ax.set_xticklabels(MODELS); ax.set_ylabel('accuracy (%)'); ax.set_ylim(0, 100)
    ax.set_title('Same models: random folds, grouped folds, photos from other sources (mean over seeds, bar = SD)', fontsize=9)
    ax.grid(axis='y', alpha=0.3); ax.legend(fontsize=7, ncol=2); done(fig, 'ladder')
except Exception as e: print('ladder figure skipped:', type(e).__name__, e)
try:
    D = R['dose_response']; d = D[D.copy_type == 'mix']; fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, m in enumerate([m for m in MODELS if m in set(d.model)]):
        x = d[d.model == m].sort_values('rate'); c0 = x.clean_acc.iloc[0] if 'clean_acc' in x else np.nan
        ax[0].plot(np.r_[0, x.rate] * 100, np.r_[c0, x.acc] * 100, marker='o', color=COL[k % len(COL)], label=m)
    ax[0].set_xlabel('test photos with a planted copy in training (%)'); ax[0].set_ylabel('test accuracy (%)'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7)
    ax[0].set_title('Test accuracy against the share of test photos copied into training (same test photos)', fontsize=8)
    t = D[D.rate == TYPE_RATE].groupby('copy_type')[['gain_on_photos_with_copy']].mean().reindex(['mix'] + leak.COPY_TYPES).dropna()
    ax[1].bar(t.index, t.gain_on_photos_with_copy * 100, color=COL[1]); ax[1].set_ylabel('gain on the copied photos (points)')
    ax[1].set_title(f'Gain by copy type, mean over models (copies of {int(TYPE_RATE * 100)}% of the test photos)', fontsize=8); ax[1].grid(axis='y', alpha=0.3); done(fig, 'planted_copies')
except Exception as e: print('planted-copies figure skipped:', type(e).__name__, e)
try:
    Ls = R['leaked_subsets']; subs = [s for s in ['not leaked', 'leaked, exact', 'leaked, near', 'leaked, similar', 'leaked, indirect'] if s in set(Ls.subset)]
    fig, ax = plt.subplots(figsize=(9, 4)); w = 0.8 / len(MODELS)
    for k, m in enumerate(MODELS):
        d = Ls[Ls.model == m].set_index('subset').reindex(subs)
        ax.bar(np.arange(len(subs)) + k * w, d.gain * 100, w, color=COL[k % len(COL)], label=m)
    n = Ls.drop_duplicates('subset').set_index('subset').n.reindex(subs)
    ax.set_xticks(np.arange(len(subs)) + 0.4 - w / 2); ax.set_xticklabels([f'{s}\n(n={int(v)})' for s, v in n.items()], fontsize=8)
    ax.axhline(0, color='black', lw=0.8); ax.set_ylabel('accuracy gain from random folds (points)'); ax.grid(axis='y', alpha=0.3); ax.legend(fontsize=7)
    ax.set_title('Accuracy gain from random folds, by the kind of copy a photo has in another fold', fontsize=9); done(fig, 'gain_by_copy_type')
except Exception as e: print('gain figure skipped:', type(e).__name__, e)
try:
    CM = json.load(open(f'{TAB}/confusion_matrices.json')); keys = [f'internal|{p}|{m}' for m in MODELS for p in ['random5', 'group5'] if f'internal|{p}|{m}' in CM]
    fig, axs = plt.subplots(2, len(MODELS), figsize=(3 * len(MODELS), 6), squeeze=False)
    for a in axs.ravel(): a.axis('off')
    for k in keys:
        _, p, m = k.split('|'); a = axs[['random5', 'group5'].index(p), MODELS.index(m)]; a.axis('on'); c = np.array(CM[k], float); c = c / c.sum(1, keepdims=True).clip(1)
        a.imshow(c, cmap='Oranges', vmin=0, vmax=1); a.set_xticks(range(3)); a.set_yticks(range(3)); a.set_xticklabels(CLASSES, fontsize=7); a.set_yticklabels(CLASSES, fontsize=7)
        for i in range(3):
            for j in range(3): a.text(j, i, f'{c[i, j] * 100:.0f}', ha='center', va='center', fontsize=8)
        a.set_title(f'{m}\n{"random" if p == "random5" else "grouped"} folds', fontsize=8)
    done(fig, 'confusion_matrices')
except Exception as e: print('confusion figure skipped:', type(e).__name__, e)

# %% [markdown]
# ## Cell 11: Summary file and final save

# %% 11. Summary
summary = {'tag': TAG, 'models': MODELS, 'seeds': SEEDS, 'folds': K, 'train': CFG, 'gpus': NGPU, 'jobs_total': len(JOBS), 'jobs_done': DONE,
           'jobs_failed': len(ERR), 'internal_photos': int(it.sum()), 'external_test_photos': int(len(S['ext'])),
           'sources': T[real].groupby('source').size().to_dict(), 'hours': (time.time() - T0) / 3600,
           'labels': 'internal = dataset labels; public sets = folder names (UNVERIFIED); vet table = AI-assisted vet diagnosis',
           'selection': 'fixed recipe and epochs, last weights; nothing chosen on test photos',
           'speed': 'measured on the Kaggle machine, not on a phone'}
have = set(T.source[real])
SKIPPED += [f'public set {n} is not in this run (not attached, or TAG was started without it)' for n in EXTRA_SETS if n not in have]
SKIPPED += [f'public set mendeley_{d} is not in this run (download failed?)' for d in NEW_MENDELEY if f'mendeley_{d}' not in have]
if DONE < len(JOBS): SKIPPED.append(f'{len(JOBS) - DONE} of {len(JOBS)} training jobs not done (run the notebook again to continue)')
if ERR: SKIPPED.append(f'{len(ERR)} training jobs failed')
part = pd.Series([f"{j['exp']} seed {j.get('seed')}" for j in JOBS if not os.path.exists(f"{RUNS}/{j['id']}.npz")]).value_counts().to_dict()
if part: SKIPPED.append(f'jobs missing by experiment and seed: {part}')
SKIPPED += [f'table {n} is missing' for n in ['main_ladder', 'inflation', 'leaked_subsets', 'dose_response', 'public_sets_inflation', 'shortcut_baselines'] if n not in R]
if not os.path.exists(f'{TAB}/published_recipe.csv'): SKIPPED.append('table published_recipe is missing')
summary['skipped'] = SKIPPED
print('\n=== MISSING OR SKIPPED IN THIS RUN ===\n' + ('\n'.join('- ' + x for x in SKIPPED) if SKIPPED else 'nothing: every part finished'))
if 'inflation' in R: summary['inflation_points'] = {r.model: round(100 * r.inflation, 2) for r in R['inflation'].itertuples()}
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1, default=float)
open(f'{OUT}/README.md', 'w').write(f'''# Notebook 08: copies and shortcuts in cattle disease classifiers ({TAG})

All numbers here are EXPERIMENTAL RESULTS of this run. Labels of public sets come from folder names (UNVERIFIED).
Jobs done: {DONE} of {len(JOBS)}. Models: {", ".join(MODELS)}. Seeds: {SEEDS}.

- `tables/main_ladder.csv`: every metric for random folds, grouped folds and each external source (mean and SD over seeds).
- `tables/inflation.csv`: random minus grouped accuracy on the same photos, bootstrap interval over copy groups, McNemar with Holm.
- `tables/leaked_subsets.csv`: the gain on photos with a copy in training (by copy type) and on photos with none.
- `tables/leak_rates.csv`, `tables/audit_sources.csv`, `tables/audit_cross_source_pairs.csv`: copies in each split and source.
- `tables/released_vs_clean_split.csv`: the released split against the clean split, all models.
- `tables/dose_response.csv`, `tables/dose_per_seed.csv`: planted copies (rate and copy type).
- `tables/shortcut_baselines.csv`, `tables/class_by_body_part.csv`, `tables/accuracy_by_body_part.csv`,
  `tables/accuracy_usual_vs_unusual_class.csv`, `tables/image_controls.csv`: shortcut tests.
- `tables/public_sets_cv.csv`, `tables/public_sets_inflation.csv`, `tables/public_to_internal.csv`: inside the public sets.
- `tables/vet_confirmed_subset.csv`: accuracy against the vet diagnosis (AI-assisted labels).
- `tables/efficiency.csv`: size and speed (Kaggle machine, not a phone). `gpu_utilisation.csv`: load of each GPU.
- `tables/second_fold_assignment.csv`, `tables/copy_rule_sensitivity.csv`, `tables/planted_copies_control.csv`: the three extra checks (cell 9c).
- `tables/published_recipe.csv`: the frozen-encoder recipe of Valerio and Ticona 2026 under random and grouped folds (cell 9b).
- `tables/per_image_cv.csv.gz`, `tables/confusion_matrices.json`: per-photo predictions and confusion matrices.
- `frozen/`: photos, copy groups, folds, copy pairs, job list and settings. `runs/`: raw output of every job.
- `figures/`: ladder, planted copies, gain by copy type, confusion matrices.
''')
save_to_hf('nb08 final')
print('ALL DONE in', elapsed(), '| jobs', DONE, 'of', len(JOBS), '|', sorted(os.listdir(OUT)))
