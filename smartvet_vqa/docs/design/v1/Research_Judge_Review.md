# SmartVet research judge review

For the subsequent inspection of executable notebook 05, reproduced audit results and comparison with published work, read the [final notebook research review](Final_Notebook_Research_Review.md).

**Review date:** 25 November 2026  
**Verdict:** Major revisions. The evidence supports a final-year project prototype and an internal three-class image benchmark. The farmer-facing VQA, field generalization, and offline deployment claims need separate evidence.

The strongest parts are the archived zero-shot and LoRA comparisons, the explicit duplicate audit, and the custom model's encoder and auxiliary-loss experiments. The most important question for the defense is whether the system recognizes disease evidence across comparable photos or learns patterns tied to how the dataset was assembled. [Model experiments](Models.md) · [Dataset audit](../outputs/smartvet_vqa_validation/validation_audit.json)

## What the evidence supports

| Result | Judge's interpretation |
| --- | --- |
| Qwen3-VL-2B rose from **69.64% zero-shot** to **96.43%** after two LoRA epochs | Strong internal result for a fixed three-class prompt. The FP16 accuracy interval reported by the notebook is **93.75–98.66%** using image-level resampling. |
| Custom ConvNeXt–Qwen decoder achieved **93.75%** after one projector-training epoch and two epochs with decoder LoRA | The corresponding auxiliary classifier achieved **95.54%** and the standalone ConvNeXt CNN averaged **94.8%** across three seeds. The decoder's contribution to this task remains unproven. |
| Auxiliary loss changed decoder accuracy from **93.30% to 93.75%** | A net gain of one correct prediction on 224 images, with a mixed effect on class recall. Treat this as an exploratory ablation. |
| Custom ConvNeXt–Qwen retained **93.75%** in NF4, with estimated model memory falling from **1.207 to 0.591 GiB** | A candidate for a deployment experiment. On the T4, median latency rose from **259.8 to 379.7 ms**. The measurement covers one-label generation. |

[Zero-shot and LoRA results](data/table_E_vlm_zeroshot_vs_lora.csv) · [Quantization results](data/table_F_vlm_quantisation.csv) · [CNN results](data/table_A_baselines_clean.csv) · [Encoder results](data/table_I_encoders.csv) · [Custom quantization results](data/table_J_quantisation.csv) · [Ablation results](data/table_K_ablation_aux.csv)

Kaggle run logs confirm two epochs for LLaVA and Qwen3-VL-2B, two for SmolVLM on the leaky split, and three for each custom variant. The earlier clean SmolVLM result was restored from Hugging Face. Its notebook specifies two epochs, and its original training history remains unverified. The workspace credential returned HTTP 401 during the Hugging Face audit. [Kaggle comparison run](https://www.kaggle.com/code/zahirahmad1111/smartvet-vlm-edge-comparison) · [Kaggle custom-model run](https://www.kaggle.com/code/zahirahmad1111/smartvet-vl-novel)

## Recommended fixes in priority order

### P0 — Test whether the models use disease evidence

**Finding.** I fitted a simple lookup from the training metadata. For each exact `region` string, it predicts the most frequent training class, with the global training majority as the fallback for unseen strings. It matched **212 of 224 test labels (94.64%)** using the CSV alone. The global majority matched **76 of 224 (33.93%)**. The stored region field can reflect the label-conditioned generator and class-specific region hints, so this measures how predictive the metadata is. It cannot establish which cues the image models use. [Image metadata](../cache/per_image.csv) · [Data generation notebook](../smartvet.ipynb) · [Existing view results](data/table_C_view_accuracy.csv)

**Fix.** Have reviewers annotate coarse views and visible findings independently of the folder labels and generated answers. Publish class-by-view counts for every partition. Run a blind view-only baseline and compare full-image, lesion-crop, and background-only inputs where independent crop annotations are available. Add photos from a separate source with overlapping views across classes, and group by animal, herd, or source wherever identifiers are available.

**Acceptance.** Report per-class and per-view performance with denominators, uncertainty, and a clear description of the independent reference labels. The defense should be able to show the models' performance on comparable views and on separately collected photographs. [Shortcut learning](https://www.nature.com/articles/s42256-020-00257-z) · [CLAIM 2024 reporting checklist](https://rsna.github.io/claim/checklist.html)

### P0 — Establish VQA performance with independent answers

**Finding.** Notebooks 02 and 03 select image and disease fields and train a fixed three-class response. The 33,068 QA rows are a dataset deliverable. The diagnosis experiments provide no measurements of question following, evidence grounding, or free-form answer quality. Thumbnail screening covered all 2,317 images and led to 247 answer edits. The correction log records 434 images with hold flags, and detailed clinical review is pending. [Baseline training inputs](../notebooks/build/nb02_part2.py) · [Custom training inputs](../notebooks/build/nb03_part2.py) · [Screening and corrections](Dataset.md)

**Fix.** Freeze a curated training export with explicit decisions for held records. Create a separate reference test set with independently written or adjudicated answers. Cover diagnosis, visual grounding, closed questions, and free-form answers, alongside ambiguous, ungradable, and out-of-scope images. Compare the base VLM, the VQA-fine-tuned VLM, and a classifier with approved text templates. Include image-swapped or image-withheld controls for image-grounded questions. Use the SRS's 200-item expert sample as the first defined review deliverable. Record rater agreement, adjudication, and source verification.

**Acceptance.** Publish held-out results by question type, reviewer-scored factual and visual grounding, uncertainty behavior, and the frequency of each safety failure. Preserve case-level outputs and the rubric. Apply the SRS's separate 90% image-answer and 95% knowledge-answer targets to the expert-reviewed sample with transparent denominators. [Acceptance criteria](Verification.md)

### P0 — Repair diagnosis scoring and the headline table

**Finding.** I ran both prediction parsers against synthetic responses. They classify “No FMD visible” and “Foot in frame” as FMD, “Abnormal coat” as Healthy, and “LSD or FMD” as LSD. The confusion plots also map unparsed predictions to class 0, which is LSD, while scalar accuracy counts them as wrong. The archived Table L omits all six LLaVA and Qwen3-VL-2B precision rows present in Table F, including the highest recorded VLM accuracy. [Baseline parser and plotting](../notebooks/build/nb02_part2.py) · [Baseline confusion matrix](../notebooks/build/nb02_part3.py) · [Custom parser and matrix](../notebooks/build/nb03_part3.py) · [Table F](data/table_F_vlm_quantisation.csv) · [Table L](data/table_L_final_comparison.csv)

**Fix.** Use a shared strict parser for the exact-label experiment, or compare scores for the three allowed label continuations under a defined scoring rule. Preserve raw answers and an explicit invalid or abstain outcome in both prediction exports and confusion matrices. Re-score prior predictions when the raw answers are available. Build Table L from complete, version-matched result manifests and assert the expected rows before generating figures and slides.

**Acceptance.** Test exact labels, formatting normalization, negated and multi-label answers, out-of-scope text, and empty output. Confirm agreement between plots and scalar metrics. The final comparison should contain all **nine** Notebook 02 clean LoRA rows, or identify missing rows and their reason. [Current table builder](../notebooks/build/nb03_part4.py)

### P0 — Make the result package reproducible

**Finding.** The VLM notebooks read an unpinned hosted dataset, permit split fallbacks, and resume using short run IDs. Notebook 03 can fall back to ImageNet CNN weights. A completed result can therefore have a different data or checkpoint history than its name implies. The archived clean split reports **0 of 224** test images flagged by the near-duplicate train-overlap check. Preserve the inputs behind that result. [Baseline data loading](../notebooks/build/nb02_part2.py) · [Custom data and encoder loading](../notebooks/build/nb03_part2.py) · [Resume logic](../notebooks/build/nb03_part1.py) · [Leakage summary](data/leak_summary.json)

**Fix.** Require pinned dataset and base-model revisions, the exact split manifest hash, and encoder checkpoint hashes for benchmark runs. Store the seed, code revision or source hash, configuration, package versions, hardware, epoch histories, and per-image predictions. Include these inputs in run identity. Treat fallback as an explicitly named run condition and refuse to combine incompatible outputs.

**Acceptance.** A reviewer can rebuild the main tables from a frozen artifact bundle and trace each headline row to its predictions, checkpoint, and training history. A changed split or encoder checkpoint produces a distinct run identity.

### P1 — Isolate leakage and quantify comparison uncertainty

**Finding.** Notebook 01 changes the held-out images when it creates the leaky split. EfficientNet gains **6.1 percentage points** and SmolVLM drops **4.01 points** under that protocol. These comparisons combine test-set composition and train–test overlap. The VLM scripts also resample individual images for intervals, while multiple related photographs can share a duplicate group. [Split construction](../notebooks/01_cnn_baselines_and_leakage.ipynb) · [CNN comparison](data/table_B_leakage.csv) · [VLM comparison](data/table_G_vlm_leakage.csv) · [Bootstrap implementation](../notebooks/build/nb03_part3.py)

**Fix.** Freeze validation and test images. For a deliberately contaminated diagnostic experiment, swap matched training examples for near-duplicates of a predefined subset of test cases. Keep training-set size and class counts matched, and repeat with multiple seeds. For the main clean benchmark, align predictions by test ID, compare paired differences with group-level bootstrap intervals, and use the same seed budget for the main comparisons where feasible.

**Acceptance.** Report clean versus contaminated differences on identical test cases, including the contaminated and untouched subsets. Report uncertainty on the differences between models and between ablation variants.

### P1 — Test what the custom architecture adds

**Finding.** The CNN encoders can start from disease-fine-tuned weights while SigLIP starts as a general pretrained encoder. The current comparison therefore changes architecture and supervision history together. The custom decoder also trails its own auxiliary classifier on the fixed-label task. [Encoder construction](../notebooks/build/nb03_part2.py) · [Encoder results](data/table_I_encoders.csv)

**Fix.** Run the same ConvNeXt encoder with its original classifier, a matched linear probe, the projector-plus-decoder, and a classifier with approved templates for QA. For the encoder study, vary disease-aware initialization within the same backbone and record a matched SigLIP control. Select models and precision on validation against predeclared criteria, then evaluate on the frozen test set.

**Acceptance.** Identify which component produces a measurable gain and on which outcome. A defensible contribution could be better question answering at a measured memory cost, supported by the independent VQA test and the simpler controls.

### P1 — Match timing methods and verify the offline workload

**Finding.** The combined latency tables place CNN forward-only timing alongside VLM preprocessing-plus-generation timing. The custom auxiliary latency is measured after calling a head that computes both projection and classification. The reported model sizes are estimates of model memory, while the latency measurements use a T4 and short diagnosis outputs. [CNN timing notebook](../notebooks/01_cnn_baselines_and_leakage.ipynb) · [Custom timing code](../notebooks/build/nb03_part3.py) · [Comparison chart code](../notebooks/build/nb03_part4.py)

**Fix.** Use a common boundary from image bytes to response for the headline benchmark. Record forward-only times separately and benchmark an actual classifier-only path. Report cold and warm p50/p95, peak system memory and VRAM where applicable, installed artifact size, output token counts, and failures. Run the packaged offline build on a named reference device using representative consultations.

**Acceptance.** Show the complete consultation with networking disabled and verify the SRS's 30-second offline target on the named device. Use the workload and device next to every latency claim. [System requirements](SRS.md)

### P2 — Make expert judgments auditable

**Finding.** The local review store keys decisions by image ID. Saving a second decision for the same image replaces the first, which prevents independent ratings and adjudication from being reconstructed from that file. [Review API](../smartvet-doctor-ui/src/app/api/reviews/route.ts) · [Review storage](../smartvet-doctor-ui/src/lib/reviews.ts)

**Fix.** Store ratings by dataset revision, item ID, reviewer ID, and rubric version. Keep original ratings and adjudicated decisions as distinct records. Validate verdicts and item IDs and export a frozen sample manifest together with the ratings.

**Acceptance.** Two independent ratings for one item survive export, and the sample selection, agreement statistics, and final decisions can be reproduced.

## Recommendation for the defense

Present SmartVet as **a curated cattle VQA dataset and an internal benchmark of compact cattle image classifiers**. Lead with the complete benchmark table, explain what the region-text audit measures, and show which tests would support the farmer-facing claim. The strongest next submission would include a pinned reproducibility bundle, an independently reviewed held-out VQA set, and a blind comparison against a classifier with approved response templates. For reporting, use the CLAIM guidance on partitioning, reference labels, and external testing. [CLAIM 2024](https://pubs.rsna.org/doi/10.1148/ryai.240300)

This review checked source code, archived metrics, and available Kaggle logs. It independently reproduced the metadata lookup, parser behavior, and comparison-table omissions. Fresh training reproduction, clinical scoring, and the current private Hugging Face contents remain unverified.
