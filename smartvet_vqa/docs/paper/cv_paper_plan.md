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

Status on 2026-12-08: run once on Kaggle (T4 x2), 300 of 300 jobs, 207 min, 0 failed. Results in HF `smartvet-sg-results/nb08_cv_paper_v1/`. Headline (EXPERIMENTAL RESULT, mean of 3 seeds, all 2,317 internal photos):
- Random 5-fold 92-96%, grouped 5-fold 87-93%; inflation +3.2 to +5.5 points, CI above 0 for all 5 models, McNemar significant after Holm.
- 45% of internal photos have a copy in another random fold (24% exact). On those photos the gain is +6.6 to +12 points; on photos with no copy it is about 0.
- Released split: 54% of its test photos have a copy in training.
- Planted copies: inflation rises with the copy rate for all 5 models (100% copied -> 98-100%).
- External: only Zenodo (FMD only, 232 photos after removing 109 copies of internal photos): 53-60%. Weak external test.
- Gaps of this run: both Mendeley downloads returned 403, so the new Mendeley set and the public-set experiment (item 7) did not run; the external test has one class only.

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

## Run v2: public sets added (started 2026-12-08, about 23:00 PKT; result NOT read yet)

- Kaggle notebook `zahirahmad1111/notebook697bbc657b`, version 6. It is a launcher: it clones GitHub and runs `notebooks/v2/08_cv_leakage_paper.py` with `TAG = 'v2'`. Output on HF: `smartvet-sg-results/nb08_cv_paper_v2/`.
- Added inputs: `drtawfikrrahman/cowhealth-6k-cow-disease-detection` (the full collection, 4,180 photos in the three classes by the folder listing; Mastitis folder left out) and `warcoder/lumpy-skin-images-dataset` (LSD 324, normal skin 700). Labels from folder names: UNVERIFIED.
- It gives: copies between the full collection and our 2,317 photos; random against grouped folds inside each public set; external rows for LSD and Healthy photos that are not linked to our photos.
- v2 has new copy groups and folds (the public photos join the groups), so its numbers are a second run, not the v1 numbers of the draft.
- 2026-12-08: the notebook now holds every step that needs no own data in one file: `TAG = 'v2'`, `SEEDS = [42, 43, 44, 45, 46]`, the two public sets, and the table `group_counted_once.csv` in cell 9. About 600 jobs; estimated 7 to 8 hours on T4 x2 (not measured). If the 10-hour budget ends first, run the same file again: it resumes. Not run yet.
- 2026-12-08: cell 9b added: the recipe of Valerio and Ticona 2026 (six frozen encoders, standardised features, one linear layer, AdamW 1e-3, weight decay 0.01, cosine, batch 64, at most 100 epochs, early stop 10 on inner grouped macro-F1, 5 start seeds) under random and grouped folds, on our photos and on each public set with folds. Output `tables/published_recipe.csv`. Not as in the paper: encoder checkpoints (the paper does not name them; timm names are our choice), data (their cleaned 1,277-photo list is not available), no temperature scaling. Checked on this computer: head training and summary on made-up features; the six timm names exist. Not checked: feature extraction on GPU. Estimated 0.5 to 1.5 hours extra (not measured).
- 2026-12-08, after an outside review of the results: the group-counted-once table now uses only seeds finished under both split types, gives photo and group counts per row, the paired gap per seed, and a 95% bootstrap interval over copy groups (v1: gap 1.6 to 2.8 points, every interval above zero; `results/nb08_cv_paper_v1/tables/group_counted_once.csv`). Cell 11 prints and saves a list of missing or skipped parts (`summary.json`, key `skipped`). Review points left as stated limits: planted copies use grouped fold 0 only; copy groups are not animals or farms; in cell 9b one seed sets both the head start and the inner split. Still open and needs a person: hand check of copy pairs (`tools/pair_review.py`).
- 2026-12-08, second outside review: three extra checks added to the same run (`leak.extra_plan`, cell 9c; two models: EfficientNet-B0 and DeiT-S; 64 more jobs). (1) Second fold assignment, fold seed 7, training seed 42 -> `second_fold_assignment.csv`. (2) Grouped folds under a stricter (0.96) and a looser (0.90) similarity rule, training seed 42 -> `copy_rule_sensitivity.csv`; the 0.90 rule is left out if it gives more than 3 million pairs. (3) Size control for planted copies: the same number, classes and types of copies, but of training photos, 4 rates, 3 seeds -> `planted_copies_control.csv`. Checked on this computer: unit test `test_extra_plan`, and cell 9c on a toy set with made-up job results. Not run on Kaggle yet. Still not done: planted copies on a second fold; the full five-model run under another copy rule. HF has no `nb08_cv_paper_v2` folder yet (checked 2026-12-08), so the earlier Kaggle start (version 6) never ran.
- Done without training: `results/nb08_cv_paper_v1/tables/group_counted_once.csv` (each copy group counted once) and its paragraph in section 4.2 of the draft.

## Status on 2026-12-11: v2 run finished, draft 3 written for Preventive Veterinary Medicine

- **v2 run:** finished on Kaggle, 664 of 664 jobs, 0 failed, 7.8 h, five seeds. Small tables, figures and summary copied to `results/nb08_cv_paper_v2/` (per-photo files stay on HF). The lines above that say "not run yet" are history.
- **Headline v2 (EXPERIMENTAL RESULT):** random 91.8-96.0%, grouped 86.6-92.9%, inflation 3.0-5.2 points, all intervals above zero, 5 of 5 seeds significant; 53.0% of photos in a copy group, 47.1% leaked under random folds; +6.1 to +10.7 points on leaked photos, about 0 on the rest; each group counted once: 1.6-3.1 points; planted copies up to 98.1-99.6%.
- **Finding to state in the paper:** the "external" photos are not all independent. Of 2,615 photos with no copy link to ours, 1,608 come from the full release of the same collection (only 1 FMD photo), 776 from the Kaggle lumpy set, 231 from Zenodo FMD. 248 of 1,024 lumpy photos and 110 of 341 Zenodo photos were linked to our photos and removed.
- **Venue (owner's choice, 2026-12-11): Preventive Veterinary Medicine (Elsevier).** Free by the subscription route. Rules read from the guide for authors on 2026-12-11: double anonymized review (separate title page), abstract at most 250 words, 1 to 7 keywords, highlights 3 to 5 bullets of at most 85 characters, author-year references, AI declaration in its own section before the references, data statement (Option B). Venue comparison (10 venues, fees, limits) was done by a search agent the same day.
- **Scope risk (REASONED INFERENCE):** the journal says it does not publish experimental development of diagnostic assays without field evaluation. The paper is framed as a methods study on how such tools are evaluated, not as a new assay. A short pre-submission question to the editor is advised. Not yet checked: whether HEC recognises the journal.
- **Files:** `manuscript_pvm.md` (anonymised), `title_page_pvm.md`, `highlights_pvm.md`, each with a `.docx` made by `tools/md2docx_paper.py`; figures in `figures_v2/`. `manuscript_vetsci.md` is the old draft 2 (v1 numbers). `python tools/paper_numbers.py` prints every number of the text from the v2 tables.
- **Checked:** abstract 238 words; highlights at most 83 characters; the numbers in the text were typed from the output of `paper_numbers.py`. **Not checked:** a second reading of every number against the tables by a person; reference details; a similarity check.
- **Open before submission:** all [TODO] marks (authors, addresses, veterinary references, dataset citations, reference author lists); hand check of copy pairs (`tools/pair_review.py`), the only red text left that needs new work; citation search before the "no earlier study" sentence is kept; supplementary tables S1 to S4 as files; public link for data and code; authors revise the text in their own words and run a similarity check.

## Still missing after notebook 08

1. Literature table: for each earlier FMD / LSD classifier paper, the split type, copies removed or not, external test or not, shortcut check or not. Read Valerio and Ticona (thumbnail shortcut on cattle images) first.
2. One published recipe re-run under both splits: built as cell 9b of notebook 08 (not run yet).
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

## Writing status (2026-12-08)

- Target journal: Veterinary Sciences (MDPI), chosen by Zahir. Rules checked on the journal page: abstract about 200 words, Simple Summary, 600 dpi figures, AI use disclosed in Acknowledgments, iThenticate check.
- Draft 1: `docs/paper/manuscript_vetsci.md`. Figures: `docs/paper/figures/` from `tools/paper_figures.py`. Literature table (18 papers, 11 read in full by search agents): `docs/paper/literature_table.md`.
- Key finding of the literature search (VERIFIED from full text by the search agent): Valerio and Ticona 2026 (Vet. Sci. 13:962) already did a copy audit, grouped folds, external test and thumbnail baselines on FMD/LSD. Our paper is positioned on what they did not do: the paired random-vs-grouped number, gain by copy type, planted copies, fine-tuned models, overlap of the external set.
- Open before submission: all [TODO] marks in the draft; reference details (entries 18-27 written from memory); hand check of copy pairs (`tools/pair_review.py`, page in `outputs/pair_review/`); external data with LSD and Healthy; authors rewrite the text in their own words and run a similarity check.
