# Vet labelling page (phone, tap only)

One link opens the page on the vet's phone. Nothing is typed. Answers save by themselves to a private Hugging Face repo.

- **Mode `check` (used for all photos since 2026-12-03, owner's decision):** the photo opens with the AI suggestion already selected and marked "AI". The vet changes what is wrong and taps what the AI left open (always the photo quality; sometimes a body part or a sign). One tap on "Save & next" accepts the rest.
- **Mode `blind` (still supported, not used now):** no AI answer, nothing pre-selected.
- **Attention checks:** about 5% of the suggestions get a wrong diagnosis on purpose (`private/traps.csv`, never uploaded). The intro screen tells the vet. `pull_labels.py` reports how many were corrected; a photo where the wrong suggestion was accepted must be dropped.
- **What the labels are:** AI-assisted vet labels. Round 1 (Nov 2026) pre-filled the signs and 0 of 2,834 cells were changed, so report the edit rate, seconds per photo and the catch rate with every result. They are not blind labels.
- Answers are sent to Hugging Face every 10 photos, after 20 s without a tap, and when the page is closed.
- **Batches (2026-12-11):** a link with `&b=<number>` shows one batch only. `config.json` -> `batch` sets the size (500), the number of photos shared by all batches (60) and where they come from (spread evenly over the first 224 photos, the test photos). Every vet sees the same 60 shared photos (for an agreement score) and 440 photos of their own. With 2,317 photos: `b=1` to `b=5` hold 500 photos, `b=6` holds 117. A link without `&b` shows every photo, as before.
- **Copies removed (2026-12-11, built, not uploaded yet):** `limit_pack.py` writes a manifest with only the 1,591 photos left after removing copies (`results/vqa_clean_v1/keep.csv`) plus the 4 photos whose copy group has two labels (`vet_check.csv`): 1,595 photos, batches `b=1` to `b=3` hold 500 and `b=4` holds 275. Item numbers do not change, so saved answers stay valid; `doctor1` keeps 55 of 63 answers (the other 8 are on removed copies). The keep rule preferred photos `doctor1` had already confirmed or edited. Photos stay in the HF repo; only `manifest.json` is replaced.
- **Skip (2026-12-11):** the "Skip" button moves on without an answer. The photo is saved with action `skipped` and no labels, is not counted as answered, and can be opened again from the menu ("Look at skipped photos"). `pull_labels.py` lists these photos in `vet_app_<rater>_unverified.csv`.
- **Wording (2026-12-11):** the sign names on the screen are easy English ("Open red wound in the mouth"). The ids (`mouth_erosions`) are the standard names and are what is saved. Only the labels in `config.json` changed, so older answers stay valid. The wording is a DRAFT like the sign list: the vet must still correct it.

## Files

| File | Purpose |
|---|---|
| `index.html`, `manifest.webmanifest`, `sw.js`, `icon.svg` | the page (published by GitHub Pages; holds no photos, labels or key) |
| `config.json` | body parts, signs, diagnoses. DRAFT until the vet corrects it. Copied into the pack |
| `ai_from_round1.py` | turns `_local/vet_pack/ai_suggestions.csv` into the AI answers file for `build_pack.py` |
| `ai_from_dataset.py` | AI answers for photos with no model suggestion (validation and training photos): diagnosis = dataset label, body part = `view`, signs = keyword match on the teacher text. Weaker than a model prediction; say so in any report |
| `build_pack.py` | builds the upload folder: resized photos, `manifest.json`, `config.json` |
| `limit_pack.py` | limits the live manifest to a list of photo ids (keeps item numbers) |
| `pull_labels.py` | copies the answers from Hugging Face into `_local/outputs/vet_labels/*.csv` |
| `test_smoke.mjs` | headless-browser test with made-up photos: `node tools/vet_app/test_smoke.mjs` |
| `ci/vet_page.yml` | copy of the GitHub Pages workflow (the live one is in `.github/workflows/`) |

## Set-up (once)

1. Create a **private dataset repo** on Hugging Face, for example `<user>/smartvet-vet-review`. It holds only the vet photos and answers.
2. Build and upload the pack:
   ```
   python tools/vet_app/ai_from_round1.py --ai _local/vet_pack/ai_suggestions.csv --out _local/outputs/vet_app_pack/ai_answers_round1.csv
   python tools/vet_app/build_pack.py check --ai _local/outputs/vet_app_pack/ai_answers_round1.csv --images _local/vet_pack/images --out _local/outputs/vet_app_pack
   hf upload <user>/smartvet-vet-review _local/outputs/vet_app_pack/upload . --repo-type dataset
   ```
   (`--trap-rate 0` turns the attention checks off. A blind pack: `build_pack.py blind --sheet ... --images ...`.)
3. Create a **fine-grained token** with read and write access to **that repo only**.
4. The link for the vet (one line; `v` = a short name for this vet, letters and digits only):
   ```
   https://zahir-ahmad9897.github.io/SMARTVET/vet/#r=<user>/smartvet-vet-review&k=<token>&v=vet1
   ```
   Anyone who has the link can see those photos and write answers until the token is deleted. Send it privately. Delete the token when labelling ends. A second vet gets the same link with another name and another batch: `&v=doctor2&b=2`. Give every vet their own `v` and their own `b`; two vets with the same `v` overwrite each other.

## During labelling

- The key is removed from the address bar on first open and kept in the phone's browser. On Android, "Add to Home screen" gives an app icon. On iPhone, open the link in Safari each time (a home-screen icon may not keep the key).
- Answers are saved on the phone at once and sent to Hugging Face every few photos and when the page is closed (`answers/<rater>/cNNN.json`, 50 photos per file). Offline answers are sent when the internet is back.
- Get the answers: `python tools/vet_app/pull_labels.py --repo <user>/smartvet-vet-review --traps _local/outputs/vet_app_pack/private/traps.csv`

## Adding more photos later

Make an AI answers file for the new photos (label-blind teacher + the disease model; columns in the `build_pack.py` header), add them to the same pack folder and upload again. Earlier items keep their numbers.
```
python tools/vet_app/build_pack.py check --ai <ai_answers.csv> --images <folder> --out _local/outputs/vet_app_pack
```
Done on 2026-12-03 for the other 2,093 photos (the pack now holds all 2,317):
```
python tools/vet_app/ai_from_dataset.py --split val --out _local/outputs/vet_app_pack
python tools/vet_app/build_pack.py check --ai _local/outputs/vet_app_pack/ai_answers_val.csv --images _local/outputs/vet_app_pack/src_images --out _local/outputs/vet_app_pack
```
and the same two lines with `train`.

Use `v=test` in the link for your own trials and delete `answers/test/` afterwards. Give the vet a name of their own, for example `v=doctor1` (`vet1` holds the owner's two test answers).

## Tests

- `node tools/vet_app/test_smoke.mjs`: made-up photos and a fake Hugging Face. It also checks a batch link, Skip and the skipped list. All checks passed on 2026-12-11 on this computer.
- UNVERIFIED: the batch rule on the real list of 2,317 photos, and Skip on a real phone.
- `HF_TOKEN=<token> node tools/vet_app/test_live.mjs <user>/<repo>`: the published page against the real private repo, as rater "selftest". Passed on 2026-12-03 with `zahir9897/smartvet-vet-review` (list 3.7 s, first photo 3.1 s, save ok, on a computer connection). Delete `answers/selftest/` afterwards.
- UNVERIFIED: use on a real phone, and a link with a fine-grained (one-repo) token. Try the real link on a phone before sending it.
