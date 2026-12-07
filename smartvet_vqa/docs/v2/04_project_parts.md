# SmartVet project in 8 parts: done and remaining

Date: 2026-12-03. Design: `03_frozen_architecture.md` (IDs A.., D.., E.., G.. below refer to it).
"Done" means run and measured (EXPERIMENTAL RESULT) unless marked otherwise. Update this file when a part changes.

## Overview

| # | Part | State |
|---|---|---|
| 1 | Data and splits | mostly done |
| 2 | Labels (silver and vet gold) | diagnosis done; signs and visibility not done. **Blocker** |
| 3 | Encoder, diagnosis head and triage rule | done for known sources; analysis remaining |
| 4 | Species gate | provisional |
| 5 | Visibility and sign heads | code partly there; not trained on proper labels |
| 6 | Projector and language decoder | not started |
| 7 | Phone app and device measurement | vision part done; decoder path not done |
| 8 | Evaluation, baselines and paper | tools partly done; experiments E1-E10 mostly open |

## Part 1: Data and splits

Done:
- Internal dataset on HF (`cattle-lsd-fmd-vqa`), loader, per-photo table.
- Near-duplicate removal, also rotated and mirrored copies (07c-C).
- Fixed external splits, 5 repeats (HF `nb07c_D/splits_external.csv`).
- External sources added: Zenodo 7779246, Zenodo 11003967, Mendeley w36hpf86j2.
- Cleaning steps (crop, text mask) and the finding that text masking changes almost nothing (07c-G).
- Leak and shortcut tables (`results/leak_groups_original_split.csv`, `shortcut_baselines.csv`).

Remaining:
- Hand-check the new Mendeley FMD-LSD field set (1,683 photos) and add it as a source (D7).
- Choose and lock the held-out source (D5).
- Count confirmed FMD and LSD photos per split; collect more FMD photos if under about 100 for calibration (G8).

## Part 2: Labels

Done:
- Vet diagnosis on 224 photos (218 usable, 199 confirmed). Anchored: the vet saw the AI answer.
- Blind review tool (`tools/vet_review.html`, blind mode by default).
- Silver signs from text (`smartvet/data/signs.py`), label-conditioned, so weak.

Remaining:
- Vet fixes the sign list and the region list (mouth, feet, skin) before any labelling.
- AI-assisted vet labels (suggestion pre-selected, vet edits; D2): signs, visibility, quality, diagnosis on the 224 photos, later the other photos.
- Second vet on about 60 photos for an agreement score.
- Label-blind teacher notebook for silver sign and visibility labels (D1). Does not wait for the vet.

## Part 3: Encoder, diagnosis head and triage rule

Done:
- Distilled MobileNetV4-M pair, frozen (07c-D).
- Conformal recall-first rule (`smartvet/eval/safety.py`): external miss 1.4 +/- 0.9% at the 3% target, held on 5 of 5 splits (07c-H).
- Unseen-source result measured: Zenodo miss 9.7% (limitation).
- ONNX export, same decisions as the notebook.

Remaining:
- Retrain as one shared encoder with the new heads (stage 1, A3).
- Rule A5: no "likely healthy" when a needed region is hidden.
- Calibration size curve (E4) and new-source recalibration protocol (E5, stage 5).

## Part 4: Species gate

Done:
- Open-set gate logic and config (`smartvet/gate.py`, `configs/gate/species.json`), tests.
- Provisional gate pack (MobileCLIP2-S0 + head, 44 MB ONNX), in app 0.7; 380 ms on the phone, 22/22 same labels as the notebook.

Remaining:
- Gate G3 not met: external cattle wrongly rejected 4.9% (limit 3%).
- Gate as a head on the shared encoder (A3), compared with the separate pack.
- Near-unknown test and end-to-end miss rate (E7).

## Part 5: Visibility and sign heads

Done:
- Sign bottleneck and PriorHead code (`smartvet/model/signs.py`), sign config (`configs/cattle/signs.json`).
- Grounding controls code (`smartvet/eval/grounding.py`).

Remaining:
- Visibility head (new) and the three-state rule A4.
- Train both heads on silver labels (after Part 2 teacher run).
- Gold test of sign and visibility accuracy (G4, waits for the vet).
- Region removal test (E2).

## Part 6: Projector and language decoder

Done:
- Nothing usable. The notebook 03 attempt had the gradient bug and label-conditioned answers.

Remaining:
- Spike: can the phone runtime take projector vectors (llama.cpp, else ExecuTorch).
- Gradient-path unit test (A9).
- Training text: label-blind, built from sign states (D1).
- Stage 2 (projector) and stage 3 (decoder with flipped-token batches, A8).
- Decoder choice by phone timing: 360M or 0.6B (A7).
- Flip test (E1) and contradiction audit (E3).

## Part 7: Phone app and device measurement

Done:
- Android app 0.7: photo pipeline, gate, chat screen, history, in-app update, self-test, CI build and signed release.
- Measured on Redmi 12C: disease model 978 ms (XNNPACK), 96/96 same decisions, peak memory 285-325 MB.
- Guardrail checks on generated text (`Grounding.kt`).

Remaining:
- Time a stock small VLM (SmolVLM-256M / 500M) on the phone, to learn what is possible (do this early).
- New model path in the app: heads + projector + decoder, decision first, explanation streamed (A14).
- Check [C] with the template fallback (A12).
- Full device table (E6). Field photos from real farms through the app.
- The current chat (MiniLM + cards) becomes baseline E10(c).

## Part 8: Evaluation, baselines and paper

Done:
- Statistics code: group bootstrap, McNemar, Holm, risk-coverage (`smartvet/eval/stats.py`).
- Shortcut baselines and abstention code.
- Literature report with prior work and open gaps (2026-12-03).
- Frozen design with fixed experiments (`03_frozen_architecture.md`).

Remaining:
- Citation walk (PromptMRG, CB-LLM, WeNLEX, ConfGuide) and direct Scholar searches before any "new" claim.
- Baselines E10 (template text, stock small VLM, retrieval chat).
- Image controls (E8) and ablations (E9).
- Update SRS and the out-of-date root README.
- Computer-vision evaluation paper (classifiers only): notebook 08 written and tested on CPU 2026-12-07, not yet run on Kaggle. Plan and open items: `05_cv_paper_plan.md`.
- Write the paper.

## Steps to the finished architecture (22 steps, 6 phases)

"You" = Zahir runs it (phone or Kaggle); the code is written first. Mark a step DONE here with the date when it is finished.

### Phase A: labels and data

| # | Step | Produces | Waits for vet |
|---|---|---|---|
| 1 | Draft the sign and region list; the vet corrects it | Fixed list of 6-8 signs and the regions (mouth, feet, skin) | no |
| 2 | Mobile vet link (tap only). Built, published and live-tested 2026-12-03 (`tools/vet_app/`); private HF repo `zahir9897/smartvet-vet-review` holds all 2,317 photos with the AI suggestion pre-selected (owner's decision; 5% planted wrong diagnoses; the 2,093 validation and training photos were added 2026-12-03 with `ai_from_dataset.py`); the owner's phone loaded a photo and saved an answer with the one-repo token. Still to do: vet corrects the sign list, then send the link | AI-assisted labelling started | no |
| 3 | Save the phone timing of 2026-12-02 in `results/phone_test/`; correct the design file (Qwen3-0.6B, phone reports 3.6 GB RAM) | Decoder choice recorded | no |
| 4 | Check the new Mendeley FMD-LSD set (1,683 photos): duplicates, wrong labels, non-cattle | More FMD photos, clean count per class | no |
| 5 | Lock the splits; choose one source to hold out completely | Final split file | no |
| 6 | Label-blind teacher notebook (Kaggle) | Silver sign and visibility labels | no |

### Phase B: vision side

| # | Step | Produces | Waits for vet |
|---|---|---|---|
| 7 | Stage 1 training (Kaggle): shared encoder with visibility, sign and diagnosis heads | The vision model | no |
| 8 | Three-state rule (A4) and "no healthy when a needed region is hidden" (A5) | Decision logic of the new design | no |
| 9 | Gate as a head on the same encoder, compared with the 07i gate pack | One encoder, or a measured reason for two | no |
| 10 | Calibration size curve and triage thresholds (Kaggle, E4) | How tight the 3% miss bound is | no |

### Phase C: language side

| # | Step | Produces | Waits for vet |
|---|---|---|---|
| 11 | Runtime test (phone): feed about 80 random vectors to Qwen3-0.6B in the app | llama.cpp works, or ExecuTorch is needed | no |
| 12 | Training text from sign states and label-blind descriptions | Question-answer data with no label leak | no |
| 13 | Gradient-path unit test (A9), then stage 2 (Kaggle): projector, 64 visual tokens | Decoder reads the encoder features | no |
| 14 | Stage 3 (Kaggle): decoder with flipped-token batches (A8) | Decoder follows the sign tokens | no |
| 15 | Consistency check with template fallback (A12) | No shown answer contradicts the decision | no |

### Phase D: on the phone

| # | Step | Produces | Waits for vet |
|---|---|---|---|
| 16 | Quantise, export, calibrate thresholds on the exported model (D6) | Phone pack of the new model | no |
| 17 | New model path in the app: decision first, explanation streamed (A14) | App with the full architecture | no |
| 18 | Device table (phone, E6) | Measured phone numbers | no |

### Phase E: proof

| # | Step | Produces | Waits for vet |
|---|---|---|---|
| 19 | Gold evaluation: sign and visibility accuracy, region removal test (E2) | Evidence for the "not assessable" state | **yes** |
| 20 | Flip test (E1) and contradiction audit (E3) | Evidence that text follows the tokens and never overrides | no for the run; the vet checks a sample of the automatic scoring |
| 21 | Baselines and ablations (E9, E10), image controls (E8), unseen-source recalibration (E5) | Comparison tables | no for the runs; final sign numbers need gold |

### Phase F: paper

| # | Step | Produces | Waits for vet |
|---|---|---|---|
| 22 | Citation walk and direct Scholar searches, then the paper | Claims checked against the literature | search: no; final numbers: yes |

Dependencies: 7 needs 6; 13 needs 7 and 12; 14 needs 13; 17 needs 11 and 16. Steps 10, 11 and the search in 22 can run at any time.

Two points where the plan may change:
- Step 11 fails (llama.cpp does not take the vectors): the decoder moves to ExecuTorch; steps 16 and 17 take longer.
- Step 20 fails (text follows the image, not the tokens): fallback is a decoder that sees the tokens only.
