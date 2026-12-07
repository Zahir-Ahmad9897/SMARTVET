# SmartVet project map

SmartVet is a UET Mardan FYP: offline triage of cattle photos for FMD, LSD and Healthy, with a guided chat for farmers, vets and students.
Models are trained in Kaggle notebooks with the `smartvet` Python package, and the Android app (`phone_app/`) runs the exported ONNX packs on the phone.

> `CLAUDE.md` (Claude Code) and `AGENTS.md` (Codex) hold the same text. Edit both in the same turn and keep them identical.

## Layout

```
smartvet_min/
├── smartvet/                 Python package, imported by the Kaggle notebooks
│   ├── config.py             paths (WORK = /kaggle/working or ./outputs), HF data repo, SEED=42, CLASSES
│   ├── gate.py               species gate decision (pure numpy); mirrored in phone_app SpeciesGate.kt
│   ├── data/                 load (HF -> table), clean (crop, text mask, phone_* steps), dedup, split, external sets, silver signs, cache (uint8 image cache for notebook 08)
│   ├── model/                features, heads, sign bottleneck / PriorHead, training loop, cvtrain (full fine-tuning jobs, one worker process per GPU)
│   ├── eval/                 shortcut baselines, grounding, abstention, stats (bootstrap, McNemar, Holm), safety (recall-first decide);
│   │                         for the CV paper: metrics (all metrics of one test set), leak (copy links, folds, planted copies, job plan), audit (paper tables)
│   ├── device/               ONNX export: disease model (export.py), species gate (gate_export.py)
│   └── review/vet_sheet.py   build and read the vet gold-label sheet
├── configs/
│   ├── cattle/signs.json     clinical signs per class (the species "pack")
│   └── gate/species.json     gate species, routes, false-reject targets, prompts
├── tests/                    pytest: test_core.py (package), test_gate.py (gate), test_paper.py (notebook 08 code, with fake results and one tiny CPU training job)
├── notebooks/
│   ├── v2/                   current Kaggle notebooks 06 -> 07c_A..H -> 07i; 08_cv_leakage_paper (CV evaluation paper: copies, shortcuts, 5 models, both GPUs);
│   │                         each .ipynb has a .py twin with the same cells
│   ├── 01..05_*.ipynb        older experiments (CNN baselines, VLM, notebook 05 dual GPU)
│   └── kernel-metadata.json  Kaggle push metadata (old, points to notebook 03)
├── phone_app/                Android app (Kotlin + llama.cpp JNI); README.md has the history by version (latest 0.7)
│   ├── app/src/main/java/org/smartvet/app/   Pipeline, ImageOps, Scoring, Gate (0.6 detector rule), SpeciesGate (0.7), Chat, Cards, Grounding, Llm, Embedder, Lab, Sessions, Updater
│   ├── app/src/main/assets/  cards.json (fact cards, all DRAFT until the vet checks them), bench_questions.json
│   ├── app/src/test/         JVM unit tests
│   └── ci/phone_app.yml      CI copy; the live one is .github/workflows/ in the GitHub repo
├── tools/vet_review.html     static vet review tool (blind mode by default, ?blind=0 = old mode); reads/writes HF
├── tools/py2nb.py            makes the .ipynb twin of a notebooks/v2 .py file
├── tools/dryrun_nb08.py      runs cells 4-11 of notebook 08 on made-up photos, CPU only (checks the code, not the numbers)
├── tools/vet_app/            phone page for the vet (tap only; AI suggestion pre-selected, vet edits): index.html, config.json (sign list, DRAFT),
│                             build_pack.py, pull_labels.py, test_smoke.mjs, README.md; published by GitHub Pages at /SMARTVET/vet/
├── results/                  small result tables (CSV/JSON) and phone_test/ device reports
├── docs/                     README.md is the index; v2/ = SRS draft, module design, 03_frozen_architecture.md (strict conditions, wins over 02), 04_project_parts.md (8 parts: done / remaining, keep updated),
│                             05_cv_paper_plan.md (the computer-vision evaluation paper: what notebook 08 gives, what is still missing), device protocol;
│                             superpowers/ = app design specs and plans; data/ = archived benchmark tables
├── smartvet-doctor-ui/       older Next.js vet review portal (see docs/Review_Portal.md)
└── README.md                 root readme (out of date: still points to notebook 05 as current)
```

## Never read

- Secrets: `.env`, `kaggle (1).json`, `phone_app/signing/`.
- Data and run output: `cache/`, `outputs/`, `kaggle_out/`, `kaggle_out_zahir/`, `tmp_nb03_out/`, `smartvet_mobile_runs/`, `vet_pack/images/`, `smartvet-doctor-ui/data/`.
- Weights and binaries: `*.pt` (e.g. `results/*.pt`), `*.onnx`, `*.gguf`, `*.safetensors`, `*.zip`, `*.parquet`, images in `assets/`, `phone_app/app/src/main/res/`, `download.jpg`.
- Raw notebook JSON: every `*.ipynb` (read the `.py` twin in `notebooks/v2/`), `smartvet.ipynb` (330 KB).
- Build output and environments: `node_modules/`, `.next/`, `phone_app/build/`, `.gradle/`, `.cxx/`, `third_party/`, `__pycache__/`.
- Office files: `*.docx`, `*.pdf`, `*.pptx`, `docs/archive/`, `docs/presentations/` decks.

## Remote state

- GitHub `Zahir-Ahmad9897/SMARTVET`: this folder lives there as `smartvet_vqa/`. Kaggle notebooks clone it, so push package changes before a Kaggle run. The repo is private (checked 2026-12-07): a Kaggle run needs the secret `GITHUB_TOKEN` (read access to the repo); notebook 08 reads it, notebooks 07* clone without it and fail while the repo is private. The local FYP git repo has no remote. How this folder is copied to GitHub: UNVERIFIED, ask the user.
- GitHub release `smartvet-app`: `SmartVet.apk`, `version.json`, `cards.json`, MiniLM files (built by CI, versionName 0.7.<run>).
- Hugging Face (account `zahir9897`):
  - `cattle-lsd-fmd-vqa`: internal dataset.
  - `smartvet-cnn-baselines`: `results/splits.csv`.
  - `smartvet-vet-review` (dataset repo, private): photos and answers of the phone vet page (`tools/vet_app/`).
  - `smartvet-sg-results` (model repo, private): one folder per notebook (`nb07b/`, `nb07c_D/`, `nb07c_H/phone_pack_v2.zip`, `nb07i_v2/gate_pack_v1.zip`, `nb08_cv_paper_v1/`, ...), plus vet review saves.
- Kaggle (account `zahirahmad1111`): notebooks run there (GPU T4 x2, internet on, secret `HF_TOKEN`); dataset `vet-sheet`.
- Status check (not run while this map was written; needs a Hugging Face login):
  `python -c "from huggingface_hub import HfApi; print(sorted({f.split('/')[0] for f in HfApi().list_repo_files('zahir9897/smartvet-sg-results')}))"`

## Run and test

- Python tests: `python -m pytest -q tests` (from `smartvet_min/`). On 2026-12-03, pytest was not installed locally. Notebooks run these tests on Kaggle after cloning.
- Notebooks: upload the `.ipynb` to Kaggle and run Save Version -> Save & Run All. Results go to HF `smartvet-sg-results/<nb folder>/`.
- Notebook twin: edit the `.py`, then `python tools/py2nb.py notebooks/v2/<name>.py` writes the `.ipynb`.
- Notebook 08 dry run before Kaggle (needs torch and timm, a few minutes): `python tools/dryrun_nb08.py`.
- Notebook 08 (GPU T4 x2): finished jobs are saved to HF and skipped on the next run; change `TAG` in cell 1 only when a training setting changes.
- Android app: nothing is built locally. Push to GitHub, CI runs `gradle testDebugUnitTest` and `assembleDebug`, then publishes the release. On the phone, load the packs from the menu and run Settings -> Self-test.
- Vet review on a computer: open `tools/vet_review.html` in a browser and give it an HF repo, zip and token.
- Vet review on a phone: see `tools/vet_app/README.md`. Test: `node tools/vet_app/test_smoke.mjs`. Answers: `python tools/vet_app/pull_labels.py --repo <repo>` (writes `outputs/vet_labels/`).
- Old portal: `cd smartvet-doctor-ui && pnpm install && pnpm dev`.

## Conventions

- Scope is FMD, LSD and Healthy cattle until the paper. Add species and diseases through config packs (`configs/<species>/`, `species.json`), and do not hard-code cattle.
- Python and the phone use the same decision rules: `smartvet/gate.py` = `SpeciesGate.kt`; `data/clean.py` phone_* and `eval/safety.py` decide = `ImageOps.kt` / `Pipeline.kt`. If you change one, change the other and its tests.
- The app has no OCR. Text masking is only for public training data. The APK carries no model or data; packs come from private HF.
- Edit the `.py` twin and the `.ipynb` of a notebook together, with the same cells. New notebooks use both GPUs (cuda:0 and cuda:1), set seeds, and save to HF after each stage.
- Honesty labels on every claim: VERIFIED FACT, EXPERIMENTAL RESULT, REASONED INFERENCE, UNVERIFIED. Labels taken from folder names are UNVERIFIED. Only the vet diagnosis is gold. Do not call anything mobile-ready without a phone report.
- Fact cards (`cards.json`) contain no drug doses and stay `vet_checked: false` until the vet reviews them.
- Credentials never go into git. The FYP root `.githooks/pre-commit` (core.hooksPath) blocks tokens, `.env` and `kaggle*.json`.
- Make small commits and write simple English. Docs use no blue colours.
