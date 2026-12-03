# Vet labelling page (phone, tap only)

One link opens the page on the vet's phone. Nothing is typed. Answers save by themselves to a private Hugging Face repo.

- **Part 1, blind (gold test labels):** no AI answer is shown and nothing is pre-selected. The vet taps the parts that are visible, the diagnosis, each sign (present / absent) and the photo quality. Signs of a part that was not marked visible are stored as "not assessable".
- **Part 2, check the AI (training labels only):** the AI answer is shown. The vet taps "All correct" or "Fix it". A small share of AI answers is made wrong on purpose (`private/traps.csv`) to measure how carefully they are checked. These labels are never used as a test set.
- Round 1 (Nov 2026) pre-filled the signs and 0 of 2,834 cells were changed. That is why part 1 is blind.

## Files

| File | Purpose |
|---|---|
| `index.html`, `manifest.webmanifest`, `sw.js`, `icon.svg` | the page (published by GitHub Pages; holds no photos, labels or key) |
| `config.json` | body parts, signs, diagnoses. DRAFT until the vet corrects it. Copied into the pack |
| `build_pack.py` | builds the upload folder: resized photos, `manifest.json`, `config.json` |
| `pull_labels.py` | copies the answers from Hugging Face into `outputs/vet_labels/*.csv` |
| `test_smoke.mjs` | headless-browser test with made-up photos: `node tools/vet_app/test_smoke.mjs` |
| `ci/vet_page.yml` | copy of the GitHub Pages workflow (the live one is in `.github/workflows/`) |

## Set-up (once)

1. Create a **private dataset repo** on Hugging Face, for example `<user>/smartvet-vet-review`. It holds only the vet photos and answers.
2. Build and upload the pack:
   ```
   python tools/vet_app/build_pack.py blind --sheet vet_pack/vet_sheet.csv --images vet_pack/images --order-by vet_pack/ai_suggestions.csv --out outputs/vet_app_pack
   hf upload <user>/smartvet-vet-review outputs/vet_app_pack/upload . --repo-type dataset
   ```
3. Create a **fine-grained token** with read and write access to **that repo only**.
4. The link for the vet (one line; `v` = a short name for this vet, letters and digits only):
   ```
   https://zahir-ahmad9897.github.io/SMARTVET/vet/#r=<user>/smartvet-vet-review&k=<token>&v=vet1
   ```
   Anyone who has the link can see those photos and write answers until the token is deleted. Send it privately. Delete the token when labelling ends. A second vet gets the same link with `v=vet2`.

## During labelling

- The key is removed from the address bar on first open and kept in the phone's browser. On Android, "Add to Home screen" gives an app icon. On iPhone, open the link in Safari each time (a home-screen icon may not keep the key).
- Answers are saved on the phone at once and sent to Hugging Face every few photos and when the page is closed (`answers/<rater>/cNNN.json`, 50 photos per file). Offline answers are sent when the internet is back.
- Get the answers: `python tools/vet_app/pull_labels.py --repo <user>/smartvet-vet-review --traps outputs/vet_app_pack/private/traps.csv`

## Adding part 2 later

When AI answers exist for more photos (label-blind teacher + the disease model), add them to the same pack folder and upload again. Earlier items keep their numbers.
```
python tools/vet_app/build_pack.py check --ai <ai_answers.csv> --images <folder> --out outputs/vet_app_pack
```

## Tests

- `node tools/vet_app/test_smoke.mjs`: made-up photos and a fake Hugging Face (18 checks).
- `HF_TOKEN=<token> node tools/vet_app/test_live.mjs <user>/<repo>`: the published page against the real private repo, as rater "selftest". Passed on 2026-12-03 with `zahir9897/smartvet-vet-review` (list 3.7 s, first photo 3.1 s, save ok, on a computer connection). Delete `answers/selftest/` afterwards.
- UNVERIFIED: use on a real phone, and a link with a fine-grained (one-repo) token. Try the real link on a phone before sending it.
