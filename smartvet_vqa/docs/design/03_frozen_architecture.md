# SmartVet-SG: frozen architecture and strict conditions

Date: 2026-12-03 (version 2, after the literature search of the same day). Status: FROZEN DRAFT, in force once Zahir Ahmad approves it.
This file wins over `02_module_design.md` where the two disagree.
Evidence: `D:\Research\FYP\reports\Novel offline livestock VLM architecture.md`. Project status by part: `04_project_parts.md`.
Honesty labels: EXPERIMENTAL RESULT (run and measured), REASONED INFERENCE, UNVERIFIED (not yet measured or checked).

## 1. What the system is

One multimodal model for cattle photos that runs offline on a low-cost phone:
deep-learning encoder -> MLP projector -> small language decoder. No retrieval.

```
Photo
  |
Shared CNN encoder (phone size, frozen after stage 2)
  |-- [G] Gate head          cattle / other animal / unknown
  |-- [V] Visibility head    is each body region in the photo: mouth, feet, skin
  |-- [S] Sign heads         one per sign: present / absent / not assessable
  |-- [D] Diagnosis head + conformal triage rule --> DECISION
  |                          possible FMD / possible LSD / likely healthy / refer / retake
  |-- [P] MLP projector (2 layers) --> 64 visual tokens
          |
  decision token + visibility tokens + sign tokens + 64 visual tokens
          |
  [L] Small language decoder --> short "why" sentences
          |
  [C] Consistency check against [S] and [D]
```

## 2. Strict conditions on the architecture

A change needs a dated line in section 9, written before the run that uses it.

| ID | Condition |
|---|---|
| A1 | The model is encoder -> MLP projector -> decoder. No retrieval step. No fact card or looked-up text enters the decoder. |
| A2 | The DECISION comes only from [D]. The app prints it directly. The decoder never writes the diagnosis and cannot change it. |
| A3 | One encoder is shared by [G], [V], [S], [D] and [P]: one forward pass per photo. Until the shared gate head is trained and measured, the separate 07i gate pack may stay in front, labelled provisional. |
| A4 | A sign is "not assessable" when [V] says its body region is not in the photo. It is never set by low confidence alone. |
| A5 | "Likely healthy" is not released when a region needed for FMD or LSD signs is not visible. The output is then "refer, or take a photo of the mouth / feet / skin". |
| A6 | The projector is an MLP of at most 2 linear layers with pooling. It gives 64 visual tokens (16, 36 and 144 are ablations only). |
| A7 | The decoder is under 1B parameters. Two candidates: SmolLM2-360M and Qwen3-0.6B. Both are timed on the target phone; the larger one is used only if a full answer stays within the limit of gate G6. This choice is made once, on phone timing and validation data, before any test result is seen. |
| A8 | The decoder is trained with flipped-token batches: in a fixed share of batches some sign tokens are flipped and the target text follows the tokens, not the image. |
| A9 | The sign loss has a gradient path to every trainable part the decoder reads. A unit test proves this before any training run. |
| A10 | The decoder writes only the "why" sentences (signs, body region, what was not visible). Advice (isolation, call a vet, reporting) is fixed vet-checked text chosen by the DECISION. No drug names and no doses, anywhere. |
| A11 | If the gate says "not cattle", or the DECISION is retake, the decoder is not called. |
| A12 | Every answer passes the check [C]. A text that names a sign [S] marks absent or not assessable, or implies a different diagnosis, is not shown. A fixed template sentence built from the sign states is shown instead. |
| A13 | Nothing in `smartvet/model` is hard-coded to cattle. Signs, regions, classes and routes come from `configs/`. |
| A14 | The app has no OCR and needs no internet to answer. The DECISION is shown as soon as the vision part finishes; the explanation streams after it. |

## 3. Strict conditions on data and labels

| ID | Condition |
|---|---|
| D1 | Training sign and visibility labels are silver: a label-blind teacher sees only the photo and one fixed question per sign or region, never the folder label. |
| D2 | Test sign and visibility labels are **AI-assisted vet labels** (decision of Zahir Ahmad, 2026-12-03, to save the veterinarian's time): the page opens with the AI suggestion pre-selected and the veterinarian changes what is wrong. They are always reported under that name, never as blind or independent labels. Every table that uses them also reports: the share of photos the vet edited, the median seconds per photo, and the share of planted wrong suggestions the vet corrected. A photo where a planted wrong suggestion was accepted is dropped. The sheet of 2026-11-29 stays unusable for signs (0 of 2,834 sign cells differ from the pre-fill, EXPERIMENTAL RESULT). |
| D3 | No test photo, external test photo or gold label is used for any choice: model, thresholds, prompts or early stopping. |
| D4 | Near-duplicates (also rotated and mirrored copies) stay in one split. External splits are the fixed ones in HF `nb07c_D/splits_external.csv`. |
| D5 | One whole source is held out and never used for training or calibration. It is used only for the unseen-source rows. |
| D6 | Thresholds (gate, triage) are calibrated on the final quantised, frozen model, with photos never used for training. Photos used to recalibrate on a new source are never used to tune the model. |
| D7 | Labels taken from folder names are reported as UNVERIFIED. A new public set (for example Mendeley FMD-LSD, 1,683 photos) is hand-checked before it is used as a test set. |

## 4. Training stages

| Stage | What happens | Frozen after |
|---|---|---|
| 0 | Data: duplicates, splits, held-out source, silver labels, blind vet labels | splits |
| 1 | Encoder with [V], [S], [D] heads (start from the 07c-D encoder) | |
| 2 | Projector [P]: decoder learns to read encoder features; encoder at a low learning rate, head losses kept on | encoder and all heads |
| 3 | Decoder adaptation (LoRA or full) with flipped-token batches (A8) | decoder |
| 4 | Quantise, export, then calibrate gate and triage thresholds (D6) | everything |
| 5 | New-source protocol: frozen model, recalibrate with 20 / 50 / 100 / 200 local labelled photos | |

Every run records seed, split file, config and per-photo predictions, uses both Kaggle GPUs, and saves to HF after each stage.

## 5. Experiments fixed before any result

| ID | Experiment | What is reported |
|---|---|---|
| E1 | Flip test: keep the photo, flip one sign token, generate again | share of answers where that sign's sentence changes to match; share where other sentences change; with and without A8 |
| E2 | Region removal: cover a visible region | share of signs that wrongly become "absent"; number of "likely healthy" releases with a needed region hidden (target 0) |
| E3 | Contradiction audit on the test set and on a conflict set | number of texts that state or imply another diagnosis, with an exact upper confidence bound |
| E4 | Calibration size curve: 10 / 20 / 50 / 100 / 200 confirmed sick photos per disease, many random draws | spread of the real miss rate and of the refer rate |
| E5 | Leave-one-source-out, then stage 5 | miss rate and refer rate before and after recalibration |
| E6 | Device table on the target phone | time to decision, time to first word, words per second, peak memory, with a pinned runtime version |
| E7 | Gate on near-unknown photos (buffalo, other animals, people, objects) | false accept, false reject, and the end-to-end miss rate counting gate rejections as referrals |
| E8 | Image controls: grey, shuffled, text-masked photo | change in accuracy and in the text |
| E9 | Ablations: visual tokens 16 / 36 / 64 / 144; tokens only, image only, both; 360M vs 0.6B decoder | accuracy, E1 scores, phone time |
| E10 | Baselines in every table: (a) the same heads with template text and no decoder, (b) a stock small VLM (SmolVLM-256M / 500M), (c) the retrieval chat of app 0.7 | same metrics |

A claim about the decoder is allowed only if the full model beats baseline (a) on something measured (for example lesion location or follow-up questions) with a confidence interval that excludes zero. If not, the paper is about the sign interface and the safety chain, and the decoder is an optional layer.

## 6. Pass / fail gates

| Gate | Rule | Status on 2026-12-03 |
|---|---|---|
| G1 | Disease -> healthy miss <= 3% on internal and external test, 5 splits | EXPERIMENTAL RESULT: external 1.4 +/- 0.9%, held 5/5 (07c-H, old heads) |
| G2 | Unseen-source miss always reported next to G1 | EXPERIMENTAL RESULT: unseen Zenodo 9.7%. Limitation |
| G3 | Gate: cattle wrongly rejected <= 2% internal, <= 3% external | Not met: 1.8% / 4.9% (07i v2, separate gate pack) |
| G4 | Sign and visibility accuracy on the AI-assisted vet labels reported, with the three checks of D2 | Blocked: waits for the vet |
| G5 | 0 shown answers contradict the DECISION (after A12) | UNVERIFIED |
| G6 | Target phone (Redmi 12C class, 6 GB): decision <= 2 s, full answer <= 20 s, measured | Decision part: 978 ms + gate 380 ms EXPERIMENTAL RESULT. Decoder UNVERIFIED |
| G7 | Phone output = notebook output on the check photos (>= 98% same decision) | EXPERIMENTAL RESULT for the vision part. UNVERIFIED for [P] and [L] |
| G8 | Miss-rate claim states the number of confirmed sick calibration photos per disease; under about 50 the bound is called "loose" | Not yet reported |

A failed gate does not stop the release of a part. The part ships labelled "provisional" with its measured number.

## 7. Claims

Already published, so not claimed as new (sources in the report):
- encoder -> MLP -> language model (LLaVA pattern);
- finding-state tokens from a classifier into a decoder (PromptMRG, 2024);
- classifier decides, language model only words it (MedCBR, RadAlign);
- conformal miss-rate control for triage, and a conformal decision with text that cannot change it (ConfGuide, weak form).

Looks unpublished in the sources searched (REASONED INFERENCE, medium evidence; a citation walk and direct Scholar searches are still needed):
1. the visibility-gated "not assessable" state linked to the release decision (A4, A5, E2);
2. the flip test on an image-conditioned decoder (A8, E1);
3. a hard no-override rule with a measured contradiction rate (A2, E3);
4. all of it under 1B parameters, offline, measured on a low-cost phone (E6);
5. an honest small-sample miss-rate analysis and new-source protocol for livestock (E4, E5).

The words "novel" and "first" are not used before that extra search is done.

## 8. Open risks

- "Why a language model, when a template can restate the tokens?" Baseline E10(a) must answer this.
- The decoder may follow the image and ignore the tokens (E1 fails). Fallback: a decoder that sees tokens only.
- Too few confirmed FMD photos for training, calibration and test at once. Then the bound is reported as loose (G8).
- On a new source the system may refer most photos: safe but not useful.
- llama.cpp may not accept projector vectors directly (UNVERIFIED). Fallback: the whole model in ExecuTorch. Test in a small spike before stage 3.
- No published phone number exists for this class of phone; all speed targets are targets.
- One veterinarian: no agreement score unless a second vet labels about 60 photos.
- The test labels are AI-assisted (D2). A reviewer can say the vet only agreed with the AI, which makes sign accuracy look better than it is. Answer: the planted-error catch rate and the edit rate. Stronger answer, optional: a blind subset of about 60 photos (the page supports it, mode `blind`).

## 9. Change log

- 2026-12-03 v1: file created. No-retrieval rule replaces the template bank of `02_module_design.md` 5.2.
- 2026-12-03 v2: after the literature search. Added the visibility head and A4/A5, flipped-token training (A8), shared encoder (A3), 64 visual tokens (A6), decoder chosen by phone timing between 360M and 0.6B (A7), advice as fixed vet-checked text (A10, replaces "decoder generates knowledge answers" of v1), experiments E1-E10, gate G8. The old ablation ladder is replaced by E9 and E10.
- 2026-12-03 v3: D2 changed from blind vet labels to AI-assisted vet labels with attention checks (owner's decision, to save the vet's time). G4 and the risk list follow.
