# Stage gates

Written 2026-12-11. This file is an instruction for every person and every tool that works on SmartVet.

## The rule

- The work goes in this order: dataset -> VQA generation -> vet check -> encoder -> MLP / sign head -> decoder.
- Each stage ends with a **gate**: a list of checks.
- Do not start a stage while the gate of the stage before it is open.
- When a check is done, write the date, the number and the result file in the "Status" column. Do not tick a check without a result file.
- If a later stage shows a problem of an earlier stage, reopen that gate here and say why.

## Where the problems come from

- "Found here" = seen in this project (EXPERIMENTAL RESULT; see `docs/paper/cv_paper_plan.md` and `results/`).
- "Common" = often reported for medical image and VQA work (REASONED INFERENCE; the papers were not re-read when this file was written. Check `docs/paper/literature_table.md` before citing).

## Before any training

| # | Check | Status |
|---|---|---|
| 0.1 | The test set is frozen: one whole source held out, labelled by the vet, never used for any choice | open |
| 0.2 | A validation set exists for all choices (models, settings, thresholds) | open |
| 0.3 | The shortcut baselines of gate 1 were run on the clean dataset | open |

## Gate 1: dataset

| # | Problem | Check that closes it | Status |
|---|---|---|---|
| 1.1 | Copies across train and test (found here) | Notebook 09: no pair at similarity 0.93 or above in the final list | **Done 2026-12-11 (photo list frozen as v1).** Kaggle run 2026-12-11 (full rule, 7,779 photos: project + both packs + Roboflow FMD + Roboflow LSDV) gave 0 pairs in the final list of 5,472 photos (1,555 project + 3,917 new; HF `nb09_cross_check_v1/summary.json` -> `final_list_check`; `results/cross_check_v1/final_summary.json`). Open: Roboflow `cattle_disease-detection` did not download (version still generating); of the 397 kept LSDV photos, 256 are video frames (`ezgif-frame`) with no class and 141 have a class only from the file name (139 LSD, 2 Healthy). Count per class in the final list (2026-12-11, `tools/cross_check_counts.py` -> `results/cross_check_v1/class_counts.csv`, all names UNVERIFIED): FMD 806, Healthy 2,216, LSD 2,193, mixed 1, no class 256. Drawings were seen in the final list during the hand check (stock sketches of cows), so a check of all photos for drawings is needed: `tools/drawing_check.py` scanned 6,234 photos on 2026-12-11 (`results/cross_check_v1/drawing_scores.csv`); the 600 most suspect are on a page for the student to confirm (open). Seen by eye in the top of the list: drawings, clip art, toy cows, cut-outs on white, adverts, and also augmented pictures (rotated with black corners, grey padding). Result 2026-12-11: `results/cross_check_v1/not_real.csv` lists 168 pictures (92 marked by the student on the page, 17 in the pair check, 66 by Claude by eye in the 175 most suspect; model and student judgement, not a vet check); with the 256 video frames, 411 photos of the final list have a `drop` reason in `final_list.csv` and 5,061 are left (FMD 798, Healthy 2,134, LSD 2,129). **Shortcut found and fixed (2026-12-11):** many FMD photos are rotated pictures with black corners, which almost no other photo has, so a model could read "black corners = FMD". `tools/photo_fix.py flags` counts on all 5,472 photos (`photo_flags.csv`): of the 5,061 left, 281 have 3 or 4 black corners (FMD 187, Healthy 34, LSD 60) and 17 have a large grey block (FMD 7, Healthy 10). The earlier count of 144 FMD came from a one-time script with a stricter rule. `tools/photo_fix.py crop` (`photo_fix.csv`, columns `fix`, `fix_angle`, `fix_box` in `final_list.csv`) cuts 296 of these 298 photos: 202 by a straight cut, 94 turned upright first; median 77% of the content is kept (min 52%); after the fix no photo has 3 or more black corners or a grey block (EXPERIMENTAL RESULT; checked by eye by Claude on the before/after sheets, not by the student). Not fixed (less than half would stay): img00591 (FMD), img03381 (LSD). Night photos with a black background are also cut (the cut stays inside the lit part). No photo file is changed; a later step applies `fix_angle` and `fix_box`. **Freeze (student decision 2026-12-11):** dropped also 48 stretched strips after the fix (47 FMD; probably augmented copies), the 2 photos the fix cannot save, and 23 cut-outs on a plain background (31 in `drawing_eye.csv`, 8 already dropped); kept the 89 small cuts. Frozen list v1: `results/cross_check_v1/final_list.csv` rows with empty `drop` = **4,988 photos: FMD 750, Healthy 2,117, LSD 2,121** (class names UNVERIFIED); 484 dropped (256 video frames, 155 not real photos, 48 strips, 23 cut-outs, 2 unfixable); 248 photos left carry a fix; `final_list_check.json` -> `frozen`. Not in v1: Roboflow `cattle_disease-detection` (did not download); adding it later needs a new copy check and a list v2. |
| 1.2 | Pairs just below the rule may still be copies | The pairs from 0.90 to 0.93 are checked by hand (631 pairs, 801 photos in the Kaggle run: HF `nb09_cross_check_v1/verify_borderline.csv`) | open: hand check started 2026-12-11 by the student (`tools/borderline_review.py`, 631 pairs + 40 control pairs; keys 1, 2, 3 mark photos that are not real cattle photos). Result 2026-12-11 (`results/cross_check_v1/borderline_answers.csv`): 499 of 631 borderline pairs answered "same photo", 31 "same animal or scene", 101 "different"; but 4 of 40 control pairs (random, not linked) were also answered "same photo", and in a spot check by Claude of 20 pairs answered "same photo" about half showed different animals. So the answers are NOT used to remove photos or to change the rule. Decision (student, 2026-12-11): keep 0.93 for removal and keep every pair from 0.90 to 0.93 in one split, no photo removed. **Done 2026-12-11:** `tools/cross_check_final.py` -> `results/cross_check_v1/final_list.csv` (5,472 photos, column `split_group` = group at 0.90; 4,809 split groups, largest 97 photos) and `final_list_check.json`: 0 of the 631 pairs lie in two split groups. Every later split must split by `split_group`. Left open for the vet stage: 15 split groups hold two class names |
| 1.3 | Text, logos and watermarks leak the class (found here) | Text is masked or cropped; a model that sees only the text area scores near chance | passed (2026-12-12). 2026-12-11: Kaggle notebook 10 (`notebooks/v2/10_text_check.py`, EasyOCR on the frozen list v1 after each photo's fix) and `tools/text_check.py` (upload, pull, report with a text-only shortcut test, hand-check page) are built. **Kaggle run 2026-12-11** (HF `nb10_text_check_v1/summary.json`; 4,988 photos read, 0 errors, 250 s on 2 GPUs). `tools/text_check.py pull` + `report` (`results/cross_check_v1/text_scan.csv`, `text_report.json`; EasyOCR boxes with confidence >= 0.5, EXPERIMENTAL RESULT): text on 219 photos: FMD 107 of 750 (14.3%), Healthy 68 of 2,117 (3.2%), LSD 44 of 2,121 (2.1%); a class or disease word on 92 (FMD 70, Healthy 8, LSD 14). 105 of the FMD photos with text are project photos (`internal`), about 62 of them with the EuFMD logo text ("European Commission for the Control of Foot-and-Mouth Disease"); other text: captions ("lumpy skin disease", "healthy cows") and stock-photo watermarks (Getty, Alamy, iStock, Shutterstock). Text-only shortcut test (logistic regression on has_text, text_frac, n_boxes, class_word; 5-fold grouped by `split_group`): balanced accuracy 0.375 vs chance 0.333 over all photos, so the text alone helps on the 219 photos only. Hand check 2026-12-11: the student looked at all 219 photos on the page and said every one has added text, so all 219 are marked (`results/cross_check_v1/text_answers.csv` -> `text_confirmed.csv`). Seen on the page (REASONED INFERENCE, not checked by the vet): some EuFMD-logo photos may show pigs, not cattle (gate 1.5). Sort 2026-12-11 (`tools/text_check.py sort` + `decide`, `results/cross_check_v1/text_decision.csv`; the student saw all 219, K keep / L drop): drop 126 (FMD 24, Healthy 68, LSD 34), keep 93 (FMD 83, LSD 10, Healthy 0). After the drops the list would be 4,862 photos (FMD 726, Healthy 2,049, LSD 2,087); the drops are train 103, val 11, test 12. Risk (REASONED INFERENCE): the kept photos with a mask are 89% FMD, so a visible mask patch could itself become an FMD shortcut; cut the text off at the photo edge where possible instead of painting over it. `tools/text_clean.py` 2026-12-11 (`results/cross_check_v1/mask_plan.csv`, `text_clean_v1.json`): the 126 drops are in `final_list.csv` (split cleared, other photos keep their split v1 part); 12 kept photos are also dropped because the blur box would cover over 30% of the photo (big captions); list now 4,850 photos. 81 kept photos get a strong blur over the text (one box around all OCR boxes, higher above EuFMD logos). Student decision: random photos of every class get a decoy blur of a real shape (450 decoys, seed 42), so the blurred share is equal per class in each split (train 11.5%, val 12.8-13.3%, test 4.1-4.3%). Student check of the 81 blurred photos (`results/cross_check_v1/mask_check.csv`): 13 still readable (mostly EuFMD logos where OCR read only part). Fix: text in the bottom-right corner is blurred from the text to the edges, at least the last 36% of the width and 30% of the height (74 of 80 text photos); img02616 (paper figure with caption) dropped. The 12 fixed photos were checked by eye (Claude, 2026-12-11): no letters left. Now 4,849 photos, 80 text blurs + 451 decoys. Kaggle notebook 11 built 2026-12-11 (`notebooks/v2/11_clean_photos.py`): writes the clean photos (fix + blur, JPEG 95, longest side at most 1024) to HF `nb11_clean_photos_v1/clean_photos_v1.zip` and reads their text again; input uploaded (`python tools/text_clean.py upload`: 4,849 photos, 245 with a fix). Its fix + blur code gave the same pixels as the plan code on 20 test photos (6 text, 6 decoy, 8 others; EXPERIMENTAL RESULT, run on the computer). **Kaggle run 2026-12-11** (HF `nb11_clean_photos_v1/summary.json`, `clean_photos_v1.zip` 221 MB, 288 s on 2 GPUs): 4,849 clean photos written, 0 OCR errors. `python tools/text_clean.py pull` + `report` (`results/cross_check_v1/text_scan_clean.csv`, `text_report_clean.json`; EXPERIMENTAL RESULT): text left on 0 of the 80 text-blurred and 0 of the 451 decoy photos; 12 photos without a blur now show short text that notebook 10 did not read (FMD 2, Healthy 5, LSD 5; no class word; e.g. a part of the EuFMD logo on img00356, a Shutterstock mark on img04129, a farm name and phone number on x00216). Text-only shortcut test on the clean photos (has_text, text_frac, n_boxes, class_word + blurred yes / no; 5-fold grouped by `split_group`): balanced accuracy **0.331 vs chance 0.333**. Recheck 2026-12-12 (`python tools/text_clean.py recheck` + `apply-recheck`, student K/L on all 12, `results/cross_check_v1/text_recheck.csv`): 9 dropped by the student (FMD 1, Healthy 5, LSD 3; img00356 has a full EuFMD logo that notebook 10 missed); of the 3 kept, OCR had found only part of the text, so the blur boxes were set by hand and checked by eye (Claude): img04167 (YouTube channel banner + logo) and img00205 (P.I.A.D.C. logo, corner rule) are blurred; x01095 (caption panel "Lumpy skin disease ...") is dropped because its blur would cover 32% (over the 30% rule). List now **4,839 photos** (FMD 721, Healthy 2,044, LSD 2,074), 82 text blurs + 451 decoys; blurred share per class still about equal (train 11.6-11.7%, val 12.8-13.3%, test 4.1-4.3%; `text_clean_v1.json` -> `recheck_2026_12_12`). New notebook 11 input uploaded. **Kaggle run 2 of notebook 11, 2026-12-12** (HF `nb11_clean_photos_v1/`, 289 s on 2 GPUs, 4,839 photos, 0 OCR errors): `pull` + `report` (EXPERIMENTAL RESULT): 0 photos with text after the filter (confidence >= 0.5 and 2+ letters or digits; 5 single-character boxes below it), text-only shortcut test with blurred yes / no: balanced accuracy **0.334 vs chance 0.333** (`results/cross_check_v1/text_scan_clean.csv`, `text_report_clean.json`). Risk (REASONED INFERENCE): more EuFMD logos may be missed by OCR. **Logo by picture (built 2026-12-12):** `tools/logo_check.py` + notebook 12 (SIFT + RANSAC, 3 logo templates, positive control = 82 known logo photos, 79 without the templates). **Kaggle run of notebook 12, 2026-12-12** (HF `nb12_logo_check_v1/`, 420 s, 4 CPU workers), EXPERIMENTAL RESULT: positive control **75 of 79** known logo photos found at score >= 8; clean photos at score >= 8: 8 (FMD 6, LSD 2; none of them blurred), >= 6: 38 (`results/cross_check_v1/logo_scan.csv`). By eye (Claude, not the student): 5 of the top 8 show the full EuFMD logo, all FMD (img00702, img00734, img00728, img00720, img00133). **Student decision 2026-12-12:** of the 40 page photos, 1 2 3 4 8 have the logo, 6 (img00137) a date stamp, 12 (x02234) no logo or text (kept as is); the others no logo. The logos were also in the OCR output below confidence 0.5 (0.15 to 0.46), so the 0.5 filter hid them; a search of the logo words at any confidence found 2 more faint logos the picture search missed (img00134, img00704; boxes by hand, checked by eye). `apply`: 8 photos blurred (match box at score >= 8 + OCR boxes at any confidence + hand boxes, one rectangle, 2 to 8% of the photo, checked by eye), 0 dropped, 51 decoys added; blurred share per class: train 12.6%, val 17.4 to 17.6%, test 4.1 to 4.3% (`results/cross_check_v1/logo_answers.csv`, `logo_decision.csv`, `mask_plan.csv`: 90 text + 502 decoy). New notebook 11 input uploaded. 2026-12-12, notebook 11 run 3 (finished 07:03 UTC, 237 s, both GPUs, 8 logo blurs and 51 new decoys included: 90 text + 502 decoy blurs, 4,839 photos): 0 photos with text after the report filter (EXPERIMENTAL RESULT; the 5 OCR hits at confidence 0.5 or more are single characters: 0, 3, e, 3, 2); no EuFMD logo words at any confidence; text shortcut test balanced accuracy 0.331 vs chance 0.333 (`results/cross_check_v1/text_report_clean.json`). Limit: OCR and the SIFT check find only text and the 3 known logo shapes; other logos without letters are not checked (REASONED INFERENCE). |
| 1.4 | Each class comes from a different source, so a model can learn the source (common) | A model trained to predict the source is tested and reported | open |
| 1.5 | Wrong folder labels and non-cattle photos (found here in Healthy) | Bad photos are removed; the vet has labelled the test set | open |
| 1.6 | Class imbalance, FMD is the smallest class | Counts per class and per source are written down; splits are made by copy group | part: counts per class and per source of the frozen list v1 are in `final_list_check.json` (`left_per_class`, `left_per_source_and_class`; 2026-12-11; FMD 750 of 4,988 = 15%). **Split v1 done 2026-12-11** (`tools/split_v1.py` -> column `split` in `final_list.csv`, `results/cross_check_v1/split_v1.json`): StratifiedGroupKFold on class and source together, groups = `split_group`, seed 42; the 2 groups over 30 photos (97 Healthy mendeley_field near-copies, 33 Healthy/LSD) forced to train. train 4,022 / val 478 / test 488; FMD share 15.0% / 14.4% / 15.6%. Check with the notebook 09 embeddings: highest similarity between two parts 0.8985, 0 pairs at 0.90 or above cross two parts (EXPERIMENTAL RESULT). 15 mixed-label groups (69 photos) wait for the vet (gate 3.3). Test labels are folder names (UNVERIFIED) until the vet check (gate 1.5). New split: does not match the old `cattle-lsd-fmd-vqa` split. |
| 1.7 | The background leaks the class (common) | A model trained on photo borders only is tested and reported | open |

## Gate 2: VQA generation

| # | Problem | Check that closes it | Status |
|---|---|---|---|
| 2.1 | Answers describe signs that are not in the photo (common) | A blind judge model and a human sample check the answers | open |
| 2.2 | Answers take the class from the folder name, not from the photo | The generator does not see the label, or answers with and without the label are compared | open |
| 2.3 | Questions can be answered without the photo (common) | A text-only baseline scores near chance | open |
| 2.4 | The same template answer for every photo of one class | Answer variety is measured per class | open |
| 2.5 | Cost | A pilot of 50 photos gives the real cost before the full run; the student approves each paid run | open |

## Gate 3: vet check

| # | Problem | Check that closes it | Status |
|---|---|---|---|
| 3.1 | The vet only agrees with the AI suggestion (the suggestion is pre-selected by the student's decision) | These labels are never called blind or independent; attention checks stay on; the edit rate is reported | open |
| 3.2 | One vet only, so no agreement number | A second rater labels a sample (about 300) and kappa is reported | open |
| 3.3 | Photos with mixed labels in one copy group | The vet decides the 4 open photos (img01934, img02480, img02969, img03957) | open |

## Gate 4: encoder

| # | Problem | Check that closes it | Status |
|---|---|---|---|
| 4.1 | High score on the internal test, low on the external test (found here: external FMD miss) | The encoder is chosen by the external score | open |
| 4.2 | The test set is used many times | All choices use the validation set; the test set is opened once | open |
| 4.3 | One lucky seed | At least five seeds, with confidence intervals | open |
| 4.4 | Not tested on the phone | Latency, memory and size are measured on the phone before any "mobile-ready" claim | open |

## Gate 5: MLP / sign head

| # | Problem | Check that closes it | Status |
|---|---|---|---|
| 5.1 | Signs are predicted from the class, not seen in the photo | Sign labels come from the vet on a subset; sign accuracy is tested inside one class | open |
| 5.2 | Over-confident scores | Calibration is measured; the model abstains when unsure | open |

## Gate 6: decoder

| # | Problem | Check that closes it | Status |
|---|---|---|---|
| 6.1 | Fluent text that ignores the photo | The swap test and the blank photo test below | open |
| 6.2 | Unsafe advice | No drug doses; the answer says to call a vet; the model abstains when unsure | open |

## Does the model really look at the disease?

No single test proves it. Run all of these and report all of them, also the bad results.

| Test | What to do | Good result |
|---|---|---|
| Swap | Give the decoder the photo of another animal | The answer changes |
| Blank photo | Grey or strongly blurred photo | The score falls to chance |
| Mask lesion | Hide the lesion area | The score falls |
| Mask background | Hide everything except the animal | The score holds |
| Background only | Train on photo borders only | The score is near chance |
| Heat map | The vet marks the lesion on about 100 photos | The heat map falls inside the mark in most photos |
| External source | Test on a source never seen in training | The score stays close to the internal score |
| Counter examples | Healthy cattle with mud, scars or ticks; diseased cattle with a mild sign | Few mistakes on both |

## Limits

- The gates lower the risk of going back to an earlier stage. They do not remove it.
- With a few hundred FMD photos, some results will have wide error bars.
- Model-made answers are never "clinically validated". Only the vet diagnosis is gold.
