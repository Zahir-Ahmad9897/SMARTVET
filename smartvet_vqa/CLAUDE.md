# SmartVet project map

SmartVet is a UET Mardan FYP: offline triage of cattle photos for FMD, LSD and Healthy, with a guided chat for farmers, vets and students.
Models are trained in Kaggle notebooks with the `smartvet` Python package, and the Android app (`phone_app/`) runs the exported ONNX packs on the phone.

> `CLAUDE.md` (Claude Code) and `AGENTS.md` (Codex) hold the same text. Edit both in the same turn and keep them identical.

## Layout

```
smartvet_min/
├── smartvet/                 Python package, imported by the Kaggle notebooks
│   ├── config.py             paths (WORK = /kaggle/working or ./_local/outputs), HF data repo, SEED=42, CLASSES
│   ├── gate.py               species gate decision (pure numpy); mirrored in phone_app SpeciesGate.kt
│   ├── data/                 load (HF -> table), clean (crop, text mask, phone_* steps), dedup, split, external sets, silver signs, cache (uint8 image cache for notebook 08)
│   ├── model/                features, heads, sign bottleneck / PriorHead, training loop, cvtrain (full fine-tuning jobs, one worker process per GPU)
│   ├── eval/                 shortcut baselines, grounding, abstention, stats (bootstrap, McNemar, Holm), safety (recall-first decide);
│   │                         for the CV paper: metrics (all metrics of one test set), leak (copy links, folds, planted copies, job plan), audit (paper tables)
│   ├── device/               ONNX export: disease model (export.py), species gate (gate_export.py)
│   └── review/vet_sheet.py   build and read the vet gold-label sheet
├── configs/
│   ├── cattle/signs.json     clinical signs per class (the species "pack")
│   ├── cattle/vqa_questions.json   stage 2 VQA format (three layers): one fixed closed question per body region and per sign (present / absent / not assessable), follow-up questions, templates of the "why" text; draft 4 (2026-12-13; saliva question tried on 10 pilot photos, the rest on all 50)
│   ├── cattle/action_sources.json  WOAH / FAO quote and page behind each line of the farmer action cards (`cards.json`: fmd_now, lsd_now); cards stay DRAFT until the vet checks them
│   └── gate/species.json     gate species, routes, false-reject targets, prompts
├── tests/                    pytest: test_core.py (package), test_gate.py (gate), test_paper.py (notebook 08 code, with fake results and one tiny CPU training job)
├── notebooks/
│   ├── v2/                   current Kaggle notebooks 06 -> 07c_A..H -> 07i; 08_cv_leakage_paper (CV evaluation paper: copies, shortcuts, 5 models, both GPUs); 09_cross_check (copy rule of notebook 08 on project photos + new photo sources, no training); 10_text_check (EasyOCR text on the frozen photo list v1, both GPUs, gate 1.3); 11_clean_photos (list v1 written with fix + text blur, then EasyOCR again, gate 1.3); 12_logo_check (EuFMD logo found by picture: SIFT + RANSAC on the clean photos, CPU workers, gate 1.3); 13_source_check (source and border shortcut: frozen DINOv2 linear probes on the clean photos, both GPUs, gates 1.4 and 1.7); 14_background_check (animal masked out by Mask R-CNN, class from background only / animal only / mask shape, DINOv2 probes, both GPUs, gate 1.7); 15_vqa_pilot (gate 2.5: Qwen3-VL-8B answers the fixed sign questions for the 50 pilot photos, label-blind, half precision over both GPUs, no training);
│   │                         each .ipynb has a .py twin with the same cells
│   ├── 01..05_*.ipynb        older experiments (CNN baselines, VLM, notebook 05 dual GPU)
│   └── kernel-metadata.json  Kaggle push metadata (old, points to notebook 03)
├── phone_app/                Android app (Kotlin + llama.cpp JNI); README.md has the history by version (latest 0.7)
│   ├── app/src/main/java/org/smartvet/app/   Pipeline, ImageOps, Scoring, Gate (0.6 detector rule), SpeciesGate (0.7), Chat, Cards, Grounding, Llm, Embedder, Lab, Sessions, Updater
│   ├── app/src/main/assets/  cards.json (fact cards, all DRAFT until the vet checks them), bench_questions.json
│   ├── app/src/test/         JVM unit tests
│   └── ci/phone_app.yml      CI copy; the live one is .github/workflows/ in the GitHub repo
├── tools/                    scripts run on this computer
│   ├── vet_review.html       static vet review tool (blind mode by default, ?blind=0 = old mode); reads/writes HF
│   ├── vet_app/              phone page for the vet (tap only; AI suggestion pre-selected, vet edits): index.html, config.json (sign list, DRAFT),
│   │                         build_pack.py, limit_pack.py (manifest limited to the clean list), pull_labels.py, test_smoke.mjs, README.md; published by GitHub Pages at /SMARTVET/vet/
│   ├── py2nb.py              makes the .ipynb twin of a notebooks/v2 .py file
│   ├── dryrun_nb08.py        runs cells 4-11 of notebook 08 on made-up photos, CPU only (checks the code, not the numbers)
│   ├── pair_review.py        hand check of the copy rule: blind page of photo pairs (make), share judged copies per band (score)
│   ├── paper_figures.py      paper figures from the nb08 tables (600 dpi PNG, MDPI rules, no blue) -> docs/paper/figures
│   ├── paper_numbers.py      prints every number the paper text uses, from the nb08 tables (to check the manuscript)
│   ├── md2docx_paper.py      paper draft Markdown -> Word; text between {{R}} and {{/R}} becomes red (experiment not done yet); needs python-docx
│   ├── vqa_pilot.py          blind check of the Qwen VQA answers (HF `cattle-lsd-fmd-vqa`) on a sample of test photos: make (photos + blind.json in _local/outputs/vqa_pilot), score -> results/vqa_pilot_v1
│   ├── vqa_clean.py          clean photo list for the VQA set: one photo per nb08 copy group (sim >= 0.93), mixed-label groups to the vet, new 80/10/10 split -> results/vqa_clean_v1
│   ├── vqa_gen.py            stage 2 VQA generation: pilot (50 val photos, one per split group, spread over class and source, seed 42 -> results/vqa_gen_v1/pilot_photos.csv), prompt (prints the fixed label-blind prompt built from vqa_questions.json), upload (prompt -> HF, input of notebook 15), pull (Qwen answers of notebook 15), claude --model <id> --paid (PAID Claude API run on the pilot photos, only after the student's go-ahead; needs `pip install anthropic`; `--only p01,p02 --min-side 768` = rerun of some photos sent enlarged -> `<model>_min768_rerun.csv`); review (blind page to check the answers by eye, gate 2.1: one photo at a time, 'Is the AI right?' Y / N / U, class and model hidden, all `*_answers.csv` mixed -> _local/outputs/vqa_gen/review.html + review_key.csv), score --answers <csv> -> results/vqa_gen_v1/review_answers.csv, review_score.json (student judgement, not a vet check); checks --model <id> (gates 2.3 and 2.4 on the pilot answers -> `<model>_gate2_checks.json`); vet --model <id> (gate 2.1: one-file phone page for the vet with the 50 pilot photos and the model's sign list, class and model hidden -> _local/outputs/vqa_gen/vet_check.html + vet_key.csv; `--rerun d4:p17,p11;d3:p39` = answers of the enlarged reruns, photos shown enlarged -> vet_check_rerun.html + vet_rerun_key.csv), vetscore --answers <csv> -> vet_answers.csv, vet_score.json; generator chosen 2026-12-13: Sonnet 5.5; clean pilot photos p00..p49 in _local/outputs/vqa_gen/pilot
│   ├── vqa_subset.py         keeps only the QA of the clean photo list with the new split (same layout as the HF set) -> _local/outputs/vqa_clean/dataset
│   ├── cross_check.py        copy check of new photo folders against the 2,317 project photos, stage 1 (MD5, image hash, mirror; no embeddings) -> results/cross_check_v1
│   ├── cross_check_pack.py   packs the photos kept by cross_check.py for Kaggle notebook 09 (pack.zip + manifest.csv)
│   ├── cross_check_select.py reads the notebook 09 result (embedding copy rule) and lists the new photos to keep -> results/cross_check_v1/final_keep.csv
│   ├── borderline_review.py  hand check of the pairs just below the copy rule (0.90 to 0.93) in the notebook 09 final list: one blind page, one pair at a time, keyboard keys, control pairs (make -> _local/outputs/borderline_review/review.html + img/), count of answers and list of photos marked as not real cattle photos (score) -> results/cross_check_v1/borderline_answers.csv, borderline_bad_photos.csv
│   ├── cross_check_counts.py photos per class and source in the notebook 09 final list -> results/cross_check_v1/class_counts.csv
│   ├── cross_check_final.py  final photo list of notebook 09 with `split_group` (group at similarity 0.90; all photos of one group go to the same split), `drop` (why a photo leaves the list: `not_real.csv`, video frames) flags (`photo_flags.csv`: black corners of rotated pictures, grey blocks) and the fix of each photo (`photo_fix.csv`: `fix`, `fix_angle`, `fix_box`) -> results/cross_check_v1/final_list.csv, final_list_check.json; the photo list is frozen as v1 (2026-12-11): rows with empty `drop` = 4,988 photos
│   ├── photo_fix.py          black corners of rotated pictures and grey blocks (a shortcut: most are FMD): flags (all photos of the final list) -> results/cross_check_v1/photo_flags.csv; crop (turn upright or cut straight, largest clean rectangle) -> photo_fix.csv + pictures in _local/outputs/photo_fix/img; sheet (before / after pictures to check by eye)
│   ├── drawing_check.py      finds pictures that are not real photos (sketch, clip art, cut-out, advert): scan (pixel number + similarity to known drawings, CPU) -> results/cross_check_v1/drawing_scores.csv; page (most suspect pictures, click to mark, in _local/outputs/drawing_check); apply -> drawings_confirmed.csv
│   ├── cross_check_verify.py second look at the final photo list (clean project photos + kept new photos): upright similarity only -> results/cross_check_v1/verify_summary.json, verify_borderline.csv
│   ├── split_v1.py           train / val / test 80/10/10 of the frozen list v1 by `split_group`, stratified by class and source, seed 42 -> column `split` in results/cross_check_v1/final_list.csv + split_v1.json (run it again after cross_check_final.py, which rewrites final_list.csv)
│   ├── split_v2.py           split v2 after the laptop vet check: vet diagnosis as label for vet-kept photos (label_folder, label_by), test = vet-kept photos (gold), train / val 90/10 by split_group stratified by class and source, seed 42, decoy blurs drawn again -> final_list.csv (split, split_v1), mask_plan.csv, split_v2.json; notebook 11 must run again after it
│   ├── split_v3.py           split v3 (current, literature form): external test = held-out sources zenodo_fmd + rf_lsdv (photos with a near-copy elsewhere dropped); internal: test = the vet-kept photos only (frozen 2026-12-12, 288 photos), val 10 % by split_group per class and source, rest train, seed 42; decoy blurs drawn again (a decoy box covers at most 10 % of the animal; needs `_local/cache/nb14/nb14_background_check_v1/masks_64.npz` from HF `nb14_background_check_v1/`) -> final_list.csv (split; old split_v1, split_v2), mask_plan.csv, split_v3.json; run again after each vet round; notebook 11 must run again after it; frozen split (2026-12-13): `freeze` wrote results/cross_check_v1/split_frozen.csv (id, split_group, split of the 3,988 photos); while that file exists the script draws nothing and every photo keeps its split, also after a vet label on a val or train photo; a photo not in the file stops the script; `check` compares final_list.csv with the file; `--redraw` = new draw = new dataset version
│   ├── lumpy_unbal.py        source `lumpy_unbal` (folder label LSD, not vet-checked in train and val): apply --keep <ids> = the photos the student picked as LSD stay, all other train and val photos of the source are dropped in final_list.csv (student decision 2026-12-13: 14 kept, 365 dropped; not a vet check) -> results/cross_check_v1/lumpy_unbal_decision.csv; the frozen split is not drawn again
│   ├── train_clean.py        gate 1.5: hand cleaning of the train and val photos by the student (not good for training: too far, many cattle, unclear, sign not seen): page (one-file pages of 100 photos per class, tap = bad, Copy answers; `--class LSD` = one class -> _local/outputs/train_clean/<class>_NN.html, page of each photo in results/cross_check_v1/train_clean_pages.csv), site (one page for all classes, class buttons on top, "Done, next page" at the bottom -> _local/outputs/train_clean/site/, published as a private claude.ai artifact), apply --answers <txt of the pasted Copy texts> -> train_clean_decision.csv, drops in final_list.csv; student check, not blind, not a vet check; the frozen split is not drawn again
│   ├── text_check.py         gate 1.3 (text, logos, watermarks): upload (frozen list + fixes for notebook 10), pull (Kaggle OCR result -> results/cross_check_v1/text_scan.csv), report (text per class and source, text-only shortcut test -> text_report.json), page (photos with text for a hand check), apply -> text_confirmed.csv, sort (one photo at a time: K keep and mask, L drop), decide -> text_decision.csv; no OCR runs on this computer
│   ├── logo_check.py         gate 1.3, last check: EuFMD logo by picture (OCR missed it on img00356): templates (3 logo cuts), upload (input of notebook 12), pull -> results/cross_check_v1/logo_scan.csv, page (K no logo / L logo), apply -> logo_decision.csv + drops in final_list.csv
│   ├── source_check.py       gates 1.4 and 1.7: upload (ids of the collage photos -> HF nb13_source_check_v2/input/collage_ids.csv, read by notebooks 13 and 14), pull (notebook 13 tables -> results/source_check_v2/; run 1 on the old list = results/source_check_v1/), dryrun (cells 5-6 of notebook 13 on random features, CPU)
│   ├── background_check.py   gate 1.7: pull (notebook 14 tables + mask sheet -> results/background_check_v2/; run 1 on the old list = results/background_check_v1/), dryrun (cells 5-6 of notebook 14 on random features, CPU)
│   ├── bad_photo_check.py    gate 1.5, part 1: suspect photos from the notebook 14 detector (Healthy with no animal found, any photo called horse or sheep): page (one at a time, K keep / N not cattle / C collage / D not a photo / W label looks wrong / U unsure -> _local/outputs/bad_photo_check/bad.html), apply -> results/cross_check_v1/bad_photo_decision.csv, drops in final_list.csv, W and U -> bad_photo_vet.csv (for the vet)
│   ├── vet_laptop.py         gate 1.5: vet check on the student's laptop (vet sitting with the student): page -> _local/outputs/vet_laptop/vet.html + img/ + photos.csv; 545 photos (test split + bad_photo_vet + mixed split groups), random order, blind diagnosis (nothing pre-selected); Healthy turns the signs off; answers -> vet_answers.csv by the Download button; apply -> results/cross_check_v1/vet_laptop_answers.csv, rejected photos dropped, vet_laptop_disagree.csv, hand blur boxes into mask_plan.csv; --round 2: test and external photos not yet seen by the vet -> _local/outputs/vet_laptop_r2, apply -> vet_laptop_answers_r2.csv, vet labels into final_list.csv
│   ├── vet_laptop_onefile.py one-file copy of the round-2 vet page to send to the vet (photos inside the HTML, neutral ids r2_NNNN) -> _local/outputs/vet_laptop_r2/vet_round2.html; unmap --answers <csv> puts the real ids back before vet_laptop.py apply --round 2
│   ├── view_tag.py           body part (view) of every FMD photo, to check the split and report results per view: page (train and val FMD photos, keys M mouth / F foot / B both / T teat / W whole / O other -> _local/outputs/view_tag/view.html), apply (student tags + the body part the vet tapped for test and external -> results/cross_check_v1/fmd_view.csv)
│   ├── collage_check.py      gate 1.5: pictures made of several photos in one (collage, panels): scan (straight seam score of every photo, numpy + PIL, CPU -> results/cross_check_v1/collage_scores.csv), page (800 most suspect photos, keys K one photo / C collage / T text or logo / U unsure -> _local/outputs/collage_check/collage.html), apply -> collage_decision.csv (collages stay in the list by the student's decision; the file is the tag to report results with and without them), drop-text (photos marked text with no blur yet are dropped in final_list.csv; run split_v3.py after it)
│   └── text_clean.py         acts on text_decision.csv: drops into final_list.csv (split cleared), blur plan for the kept text photos + random decoy blurs so every class has the same blurred share per split -> results/cross_check_v1/mask_plan.csv, text_clean_v1.json; preview, check (page: K text gone / L still readable); upload (input of notebook 11), pull + report (text shortcut test on the clean photos -> text_scan_clean.csv, text_report_clean.json); recheck (unblurred photos where notebook 11 found text: K keep and blur / L drop), apply-recheck (drops + hand blur boxes -> text_recheck.csv; do not run the plan again, it draws new decoys); the blur = smartvet/data/textmask.py (copied in notebook 11: keep both the same)
├── results/                  small result tables (CSV/JSON) and phone_test/ device reports; `nb08_cv_paper_v1/` and `nb08_cv_paper_v2/` (used by the paper) = tables, figures and summary of the two notebook 08 runs (per-photo files stay on HF); `vqa_pilot_v1/` = Claude verdicts on 249 Qwen image answers of 50 test photos (model judgement, not a vet check); `vqa_clean_v1/` = kept and dropped photos of the clean VQA list; `nb08_cv_paper_v2/pair_review/` = blind hand check of the copy rule (answers, key, score)
├── docs/
│   ├── paper/                CV paper: manuscript_pvm.md + title_page_pvm.md + highlights_pvm.md (draft 3 for Preventive Veterinary Medicine, v2 numbers, blind manuscript),
│   │                         manuscript_vetsci.md (old draft 2, v1 numbers), literature_table.md, figures/ (v1), figures_v2/,
│   │                         cv_paper_plan.md (what notebook 08 gives, what is still missing, writing status)
│   ├── design/               01 SRS draft, 02 module design, 03_frozen_architecture.md (strict conditions, wins over 02), 04_project_parts.md (8 parts: done / remaining, keep updated),
│   │                         05_stage_gates.md (checks that must pass before the next stage starts; keep the Status column updated),
│   │                         device_protocol.md, future_diseases.md; v1/ = older design documents (UNVERIFIED: not re-read after the move, links inside may be stale)
│   ├── admin/                HEC GPU request files, proposal PDF, SRS Word files
│   ├── archive/              old drafts and loose files (old smartvet.ipynb, extract_image.py, PROJECT_INSTRUCTIONS)
│   └── superpowers/, data/, presentations/   app design specs and plans; archived benchmark tables; slide builders
└── _local/                   NOT in git: cache/, outputs/ (vet_app_pack, pair_review, nb08_frozen), kaggle_out*/, tmp_nb03_out/, vet_pack/
```

## Never read

- Secrets: `.env`, `kaggle (1).json`, `phone_app/signing/`.
- Data and run output: everything in `_local/` (`cache/`, `outputs/`, `kaggle_out*/`, `tmp_nb03_out/`, `vet_pack/images/`), `smartvet_mobile_runs/`, `smartvet-doctor-ui/data/`.
- Weights and binaries: `*.pt` (e.g. `results/*.pt`), `*.onnx`, `*.gguf`, `*.safetensors`, `*.zip`, `*.parquet`, images in `assets/`, `phone_app/app/src/main/res/`, `_local/download.jpg`.
- Raw notebook JSON: every `*.ipynb` (read the `.py` twin in `notebooks/v2/`), `docs/archive/smartvet.ipynb` (330 KB).
- Build output and environments: `node_modules/`, `.next/`, `phone_app/build/`, `.gradle/`, `.cxx/`, `third_party/`, `__pycache__/`.
- Office files: `*.docx`, `*.pdf`, `*.pptx`, `docs/archive/`, `docs/presentations/` decks.

## Remote state

- GitHub `Zahir-Ahmad9897/SMARTVET`: this folder lives there as `smartvet_vqa/`. Kaggle notebooks clone it, so push package changes before a Kaggle run. The repo is public (checked 2026-12-11 with `gh api`; it was private on 2026-12-07). If it is made private again, a Kaggle run needs the secret `GITHUB_TOKEN` (read access to the repo): notebook 08 reads it, notebooks 07* clone without it and fail while the repo is private. The local FYP git repo has no remote. How this folder is copied to GitHub: clone `SMARTVET` to a temporary folder, copy the changed files into `smartvet_vqa/`, commit and push (done this way on 2026-12-11 for `tools/vet_app/`; a push under `smartvet_vqa/tools/vet_app/` rebuilds the vet page).
- GitHub release `smartvet-app`: `SmartVet.apk`, `version.json`, `cards.json`, MiniLM files (built by CI, versionName 0.7.<run>).
- Hugging Face (account `zahir9897`):
  - `cattle-lsd-fmd-vqa`: internal dataset.
  - `smartvet-cnn-baselines`: `results/splits.csv`.
  - `smartvet-vet-review` (dataset repo, private): photos and answers of the phone vet page (`tools/vet_app/`).
  - `smartvet-sg-results` (model repo, private): one folder per notebook (`nb07b/`, `nb07c_D/`, `nb07c_H/phone_pack_v2.zip`, `nb07i_v2/gate_pack_v1.zip`, `nb08_cv_paper_v1/`, `nb08_cv_paper_v2/`, `nb09_cross_check_v1/` (input packs in `input/`, copy check tables, `downloaded_new.zip` = kept Roboflow photos), `nb10_text_check_v1/` (`input/photos.csv`, `text_scan_raw.csv`), `nb11_clean_photos_v1/` (`input/photos.csv`, `clean_photos_v1.zip` = the clean photo list v1 as `<split>/<label>/<id>.jpg`, `manifest.csv`, `text_scan_raw.csv`), `nb12_logo_check_v1/` (`input/positives.csv`, `input/templates/`, `logo_scan_raw.csv`), `nb13_source_check_v2/` and `nb14_background_check_v2/` (run 2 of notebooks 13 and 14 on the final list, split v3; `nb13_source_check_v2/input/collage_ids.csv`), `nb13_source_check_v1/` (`features.npz`, `probe_results.csv`, `per_source.csv`, `loso.csv`), `nb15_vqa_pilot_v1/` (`input/pilot.zip` = 50 clean pilot photos with neutral names, `input/prompt.txt`; after the run `qwen_answers.csv`, `summary.json`), `nb14_background_check_v1/` (`masks.csv`, `masks_64.npz`, `features.npz`, `probe_results.csv`, `mask_sheet.jpg`), ...), plus vet review saves.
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
- Stage gates: the order is dataset -> VQA generation -> vet check -> encoder -> MLP / sign head -> decoder. Do not start a stage while the gate of the stage before it is open in `docs/design/05_stage_gates.md`. Write the date, number and result file there when a check is done.
- Honesty labels on every claim: VERIFIED FACT, EXPERIMENTAL RESULT, REASONED INFERENCE, UNVERIFIED. Labels taken from folder names are UNVERIFIED. Only the vet diagnosis is gold. Do not call anything mobile-ready without a phone report.
- Fact cards (`cards.json`) contain no drug doses and stay `vet_checked: false` until the vet reviews them.
- Credentials never go into git. The FYP root `.githooks/pre-commit` (core.hooksPath) blocks tokens, `.env` and `kaggle*.json`.
- Make small commits and write simple English. Docs use no blue colours.
