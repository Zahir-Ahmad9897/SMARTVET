# SmartVet research review of the final Kaggle notebook

**Decision on 25 November 2026 — major revisions before a research submission.** The archived experiments support a credible final-year engineering project and an internal three-label benchmark. The current evidence for an original architecture is weak. The most promising paper asks whether a compact model can describe **signs actually visible in a farmer’s photo**, handle inadequate photos, and do so within a measured phone memory and latency budget. A finding that a CNN with approved answers suffices would also answer this question.

## What I could verify

| Evidence | Result | Interpretation |
| --- | --- | --- |
| Executable notebook | All 78 code cells compiled. I ran the image-loading and duplicate-audit functions on the three local Parquet files and exercised the veterinary scoring function with synthetic ratings. The saved notebook has zero cells with outputs. | The CPU results below are reproducible. This review did not execute GPU training, inspect live private Hub runs or benchmark a phone. [Final notebook](../notebooks/05_smartvet_final_kaggle_dual_gpu.ipynb) |
| Data | 1,859 train, 234 validation and 224 test photos. Cell 17 found zero cross-split exact pixel groups and ten unresolved perceptual matches at distance ≤6. Without a manifest, Cell 14 sets the group to the image ID. | The files establish a pixel-duplicate count. Animal, farm and original-source independence still require provenance. |
| Earlier models | The CNN run records give ConvNeXt test accuracy of 95.09%, 94.64% and 94.64% across seeds 42–44. Earlier tables report 96.43% for tuned Qwen3-VL-2B and 93.75% for ConvNeXt–Qwen. Notebooks 02 and 03 parse the earliest disease keyword, whereas notebook 05 uses an exact-label parser. | These are historical classification results. A common endpoint and per-case predictions are needed to rank models under the new protocol. [CNN run records](data/runs_cnn.jsonl) · [Qwen results](data/table_E_vlm_zeroshot_vs_lora.csv) · [Custom model results](data/table_I_encoders.csv) |
| Veterinary review | The local portal contains one decision, for a training image. The separate progress record reports 2,317 thumbnails screened and 247 CSV answers changed, with clinical validation recorded as pending. | You report further doctor verification. Its scope cannot be reconstructed from these files. Import the existing decisions before asking anyone to repeat work. [Review progress](../outputs/smartvet_vqa_validation/review_progress.json) |

## What the literature already covers

- A 2026 *Veterinary Sciences* paper studied the **same three labels**, compared six CNN/ViT encoders, used grouped folds and five seeds, and evaluated 985 external images. A 4 × 4 thumbnail still achieved 52.7% balanced accuracy. This directly weakens novelty claims based on encoder comparisons or the observation that shortcuts exist. Its external balanced accuracy and SmartVet’s internal accuracy measure different things. [Original cattle study](https://www.mdpi.com/2306-7381/13/9/962)
- MultiGraph-Vet evaluated bovine multimodal decision support on 338 curated cases, including 132 image-associated cases and 63 safety challenges. Bovine multimodal assessment and handling inadequate evidence already have published precedents. [Authors’ abstract](https://pubmed.ncbi.nlm.nih.gov/42407432/)
- FastVLM compared convolutional, transformer and hybrid visual encoders for accuracy and latency and released an iOS demo. SmartVet’s potential contribution lies in the **field cases, image-specific veterinary endpoint and measured resource trade-off** for this particular use. These three primary sources are a targeted comparison. They do not establish a worldwide first. [FastVLM, CVPR 2025](https://machinelearning.apple.com/research/fast-vision-language-models)

## Changes required, in order

### 1. Establish what the veterinarian verified and lock an independent cohort

Cells 14–21 accept a review source string and approved rows. Cell 21 checks whether two question types occur anywhere in the internal test split. An empty external split passes. A doctor approving a disease label, correcting a teacher answer and independently describing a photo are three different forms of evidence.

**Fix.** Export a dated, de-identified manifest from the existing review. Record the case, animal or source group, reviewer, review scope, reference basis, accepted/held decision and usable questions. Have held-out visible signs annotated from the photos before reviewers see teacher text or model output. Treat record-confirmed disease and a veterinarian’s photo impression as different reference standards. Freeze a new source-disjoint cohort from the intended setting if claiming field use in Pakistan. Record exclusions, hard negatives, unclear photos and missing IDs. Require the prespecified cases, groups and questions before producing a confirmatory result.

### 2. Separate the view shortcut from actual leakage

I fitted a rule on the training Parquet that predicts the most frequent disease for the stored region string, with the overall training majority for unseen strings. It classified **212/224 test photos (94.64%)** without pixels. These strings are annotations and may themselves encode label information. This demonstrates a dataset association. It does not establish which cues the vision model used. The ten perceptual matches likewise require inspection.

**Fix.** Review all ten pairs side by side. Put accepted matches and other derivatives of one animal or source photo in one split, or hold them out. Retain the reason for each decision. Collect the same views across classes and report the region-only baseline, a low-resolution image baseline and within-view results with support counts. Notebook 01 draws a new test set for its deliberately leaky split, so the archived **+6.1 percentage points** mixes contamination with test composition. For a leakage-effect claim, use Cells 18, 56 and 77 with identical test IDs, matched training replacements, common seeds and a paired group-level interval for the accuracy difference. Show exposed and untouched groups separately. [Historical leakage table](data/table_B_leakage.csv) · [Original split implementation](../notebooks/01_cnn_baselines_and_leakage.ipynb)

### 3. Make the grounding comparison capable of detecting a wrong answer

Cell 53 sorts case IDs and rotates them by one. Applied to all archived test IDs, **221/224 replacement photos have the original disease label**. The actual subset with curated visible-sign questions may differ. Same-disease swaps can be valuable when the signs differ, but the code never checks that difference. Cell 81 exports the original case ID to the reviewer and omits the donor ID.

**Fix.** Freeze a pair manifest with original and donor photo IDs, animal group, view and vet-verified sign differences. Include same-view pairs where the decisive finding changes, including within-disease pairs. Blind model identity. For the swap test, state which photo the reviewer should see and whether the answer should follow the replacement or be scored against the original. Report paired changes on identical cases with the blank-image control. Compare the compact model with **both** tuned Qwen3-VL-2B and CNN + approved templates. Cell 41’s CNN always emits one of three labels for diagnosis. Fit a rejection threshold on validation cases with insufficient evidence so the baseline can abstain fairly.

### 4. Fix the auxiliary-loss experiment before spending GPU hours on it

In Cells 37–40 the vision grid is frozen under `torch.no_grad()`. The auxiliary head consumes `visual.mean(dim=1)` while the decoder consumes `projector(visual)`. The auxiliary loss has **no gradient path to the projector or decoder**. The two branches can still interact through global gradient clipping. An accuracy difference between runs cannot establish that auxiliary supervision taught the generator better visual features. The hybrid also concatenates a center-crop CNN grid with a full-frame ViT grid by position, so corresponding cells cover different areas.

**Fix.** If the head is intended to shape the generator, feed it the pooled **projected** tokens, adjust its input dimension, and check that auxiliary loss alone gives the shared projector a nonzero gradient. Otherwise report it as a separate classifier. Run the corrected auxiliary-on/off pair with identical initial shared weights, examples and seeds. For the hybrid, align both input views or keep their token streams separate. Compare full-frame CNN, crop-only CNN and hybrid on the same cases before attributing a gain to fusion. Only these changed training paths require retraining for this issue.

### 5. Prevent a nearly empty review from yielding a publication statistic

I ran Cells 82–83 with a synthetic sheet containing 20 expected primary answers across ten groups. Returning just two ratings from one group produced **10% coverage and a paired 95% interval of [1.0, 1.0]**. That interval describes one resampled group. The function currently permits it. Cell 83 also selects only seed 42 for its primary comparison.

**Fix.** Freeze the primary model, comparator, seed policy, target precision and eligible paired cases in advance. Plan the number of independent animals or farms from pilot disagreement and the desired interval width. Require paired coverage and enough independent groups before emitting the primary estimate. Report missingness by model and reason. Keep individual blinded ratings, agreement and adjudication on a prespecified overlap. Report the paired difference in correct-and-grounded visible-sign answers, with separate unsafe-answer and abstention rates and their denominators. Label a single-seed primary analysis explicitly and show the remaining seeds as a sensitivity analysis.

### 6. Demonstrate the trade-off on the deployed artifact

Cell 41 exports adapters and weights. Cells 86–88 summarize a supplied mobile-trials CSV. Those operations leave model conversion, mobile inference and instrumentation to a separate implementation. The notebook’s T4 memory and latency figures cannot establish a minimum phone RAM requirement.

**Fix.** Package a named, versioned artifact and run the complete image-to-answer path offline on a specified Android phone and iPhone. Replay the same locked photos and questions on desktop and each phone. Report answer agreement or quality loss after conversion, peak app memory, cold start, warm p50/p95 full-answer latency, answer length, successes and failures. Run CNN + templates under the same conditions. If Qwen cannot load on a device, record that outcome. Only claim support for measured devices and configurations.

## Publication judgment

**One applied paper is a realistic target after independent evidence and device trials.** Lead with the paired veterinary result and the cost of obtaining it on a phone. A second dataset/leakage paper is defensible only if it delivers a distinct, reusable contribution, such as a rights-cleared, independently annotated benchmark or reproducible split protocol with a controlled estimate of contamination. Splitting the existing accuracy tables across two manuscripts would make both weak.

**Priority for the next week:** reconcile the doctor’s records, adjudicate the ten pairs, then freeze the external cases and sign-changing swaps. Those steps need no training GPU. Extra epochs cannot repair an ambiguous reference or a biased test set.
