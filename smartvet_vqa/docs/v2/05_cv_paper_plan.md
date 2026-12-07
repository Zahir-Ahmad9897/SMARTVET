# Computer-vision paper: plan and status

Date: 2026-12-07. This paper is about image classifiers only (FMD, LSD, Healthy). The sign layer, the decoder and the chat app are not in it.
Honesty labels: EXPERIMENTAL RESULT (run and measured), REASONED INFERENCE, UNVERIFIED.

## Question

How much do copied photos and shortcuts inflate the reported accuracy of cattle disease classifiers, and what is left on photos from other sources?

It is an evaluation paper. It does not claim a new model. The words "novel" and "first" are not used before the literature table (item 1 below) is done.

## What existed before notebook 08 (EXPERIMENTAL RESULT)

| Finding | Number | Limit |
|---|---|---|
| Released split against clean split | EfficientNet-B0: 89.7% clean, 95.8% leaky | one model, 224 test photos |
| Body part shown predicts the class | 94.2% on the internal test | one split |
| 4x4 thumbnail | 68% internal, about chance on other sources | one split |
| Other sources | about 90% internal, 74-78% external, 45-54% on Zenodo | from the 07c models, not the baselines |
| Vet check of the test labels | 190 of 199 agree; 6 Healthy photos are not cattle | the vet saw the AI answer |

## What notebook 08 adds (`notebooks/v2/08_cv_leakage_paper`, GPU T4 x2)

Status on 2026-12-07: written and tested on CPU with fake results. NOT yet run on Kaggle, so there are no numbers.

| # | Experiment | Output table (`smartvet-sg-results/nb08_cv_paper_v1/tables/`) |
|---|---|---|
| 1 | Copies by type (exact, near, similar) in our set and in each public set, and between sets | `audit_sources`, `audit_cross_source_pairs`, `leak_rates` |
| 2 | 5 models x 3 seeds: random 5-fold, grouped 5-fold, other sources. All internal photos are tested | `main_ladder`, `inflation` |
| 3 | The gain on photos with a copy in training against photos with none | `leaked_subsets` |
| 4 | Released split against clean split, all models | `released_vs_clean_split` |
| 5 | Planted copies: rate 10 / 25 / 50 / 100% and copy type | `dose_response` |
| 6 | Shortcuts: body part, thumbnails, colours, unusual class for the body part, changed test photos | `shortcut_baselines`, `accuracy_by_body_part`, `accuracy_usual_vs_unusual_class`, `image_controls` |
| 7 | Random against grouped folds inside each public set | `public_sets_inflation` |
| 8 | Size and speed of the models (Kaggle machine) | `efficiency` |

Models: EfficientNet-B0, ResNet50, ConvNeXt-T, MobileNetV4-M, DeiT-S. Fixed recipe, 12 epochs, last weights, nothing chosen on test photos.
Metrics per test: accuracy, balanced accuracy, macro-F1, per-class precision / recall / F1, MCC, kappa, AUROC, miss rate (sick called Healthy), healthy cleared, ECE, Brier, NLL.

## Still missing after notebook 08

1. Literature table: for each earlier FMD / LSD classifier paper, the split type, copies removed or not, external test or not, shortcut check or not. Read Valerio and Ticona (thumbnail shortcut on cattle images) first.
2. One published recipe re-run on its own data under both splits (item 7 gives the same test with our recipe, not theirs).
3. Hand check of the new Mendeley set (1,683 photos) before it is used as a test set (D7 of `03_frozen_architecture.md`).
4. Lesion masks. The "centre hidden" control is a rough stand-in (REASONED INFERENCE that lesions are mostly near the centre).
5. A number for the Grad-CAM maps (pictures alone are weak evidence).
6. Phone timing of the five models (notebook 08 measures the Kaggle machine only).
7. Release: split files, copy groups and code (`frozen/` on HF already holds the first two).

## Risks

- The inflation may be small with all photos tested (the old +6.1 points had a wide interval). The paper then reports the small number.
- The similar-copy rule (similarity 0.93) may join different photos of one scene. `frozen/threshold_sensitivity.csv` shows 0.90 and 0.96 too.
- Labels of public sets come from folder names (UNVERIFIED).
- One veterinarian, AI-assisted labels.
