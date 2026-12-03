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
- Blind vet labels: signs, visibility, quality, diagnosis on the 218 photos plus fresh photos (D2).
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
- Write the paper.

## Suggested order

1. Part 2: send the blind pack to the vet; write the label-blind teacher notebook.
2. Part 7: time a stock small VLM on the phone. Part 6: runtime spike.
3. Parts 3 and 5: stage 1 (shared encoder, visibility and sign heads) on silver labels.
4. Part 6: stages 2 and 3.
5. Parts 3, 4, 7: export, calibration, device table.
6. Part 8: experiments E1-E10 on gold labels, then the paper.
