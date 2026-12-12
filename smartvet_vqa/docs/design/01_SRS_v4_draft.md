# SmartVet v2 Software Requirements Specification (SRS v4, draft for clarification)

**Project:** SmartVet, photo-based triage of visible livestock disease with a compact, hardware-friendly vision-language model
**Authors:** Zahir Ahmad, Mehran Ullah (UET Mardan, Department of Software Engineering). Supervisor: Prof. Dr. Sadaqat Jan
**Date:** 28 November 2026
**Status:** Draft v4.0 for clarification. Supersedes SRS v3 (Word) for the research platform. The farmer-facing product requirements of SRS v3 (FR-API, FR-WEB) remain valid as future product scope and are not repeated here.
**Structure:** follows ISO/IEC/IEEE 29148 (purpose, scope, stakeholders, system overview, functional and non-functional requirements, constraints, verification, traceability).

Claim labels used in this document: VERIFIED (checked in a file or source), EXPERIMENTAL (an actual run), INFERENCE (reasoned from evidence), TARGET (a goal, not yet shown), OPEN (needs a decision from the study team).

---

## 1. Purpose

This SRS specifies the software, data and evaluation platform needed to turn the SmartVet prototype into a publishable research result. It covers two linked deliverables:

1. **Platform fixes.** Remove every defect found in the 25 November 2026 reviews and in the 28 November 2026 workspace audit (Section 3), so that any result produced afterwards is reproducible, leakage-controlled and independently labelled.
2. **Research architecture.** Specify the requirements a compact "hardware-friendly encoder, clinical-sign bottleneck, small text decoder" model must meet, and how its novelty claims will be tested. The design itself is in a separate document (`02_module_design.md`), written after the literature analysis.

The intended first paper is an applied methods paper for a Q1 journal in agricultural or veterinary informatics. The platform is designed so the same code adapts to further diseases and species (pink eye in cattle; diseases of sheep, goats, camels, horses, dogs and cats) by changing data and a small set of adapters, not by rewriting the system.

## 2. Scope

### 2.1 In scope (this SRS)

- Data engine: manifest, provenance, duplicate and near-duplicate control, label-blind image QA regeneration, group-aware and source-disjoint splits, view annotation, review manifests.
- Veterinary review workflow and portal changes needed for independent reference labels.
- Model framework: swappable encoder, sign (concept) head, projector, decoder, abstention and photo-quality gates, adapter mechanism for new domains.
- Training framework on free Kaggle hardware with pinned revisions and full run identity.
- Evaluation harness: strict parsing, grounding controls, group bootstrap, paired tests, human-rating protocol, result-table builder.
- Device benchmark: export, quantisation and measurement on a laptop CPU and named phones.
- Documentation, folder structure and reporting-checklist compliance.

### 2.2 Out of scope (this SRS)

- Farmer mobile or web application, user accounts, cloud API (SRS v3 FR-API, FR-WEB, kept as future product requirements).
- Urdu or Pashto output (future work; see SRS v3).
- Drug dosing, definitive diagnosis, video input, government reporting integration.
- Any claim about species or diseases for which no reviewed data exists at the time of writing.

## 3. Problem statement and evidence

The current workspace supports an internal three-class benchmark but not a research claim. Each issue below has an identifier used in the traceability table (Section 10).

| ID | Issue | Evidence (VERIFIED unless marked) |
|---|---|---|
| ISS-D1 | View shortcut: photographic views differ by class | `cache/per_image.csv`: FMD 0 body/skin photos, LSD 13% mouth/head, Healthy 62% mouth/head. Coarse view alone predicts 61.6% of test labels; the generator's region string predicts 94.6% (28 Nov audit). |
| ISS-D2 | Label-conditioned answers | Teacher (Qwen3-VL-8B) received the folder label before writing image answers (`smartvet.ipynb` step 7); reviews record rationalised evidence such as normal features described as signs. |
| ISS-D3 | No independent reference labels | Labels are folder names. Portal store holds 1 decision; 247 answer edits; `review_progress.json` says clinical validation pending. |
| ISS-D4 | Duplicates inside splits and unresolved pairs | `validation_audit.json`: 350 exact-pixel duplicate groups within splits; notebook 05 audit: 10 unresolved perceptual pairs at Hamming distance 6 or less. |
| ISS-D5 | No external or source-disjoint test set | All archived results are on 224 internal CowHealth-6K images. The Kaggle "Cows FMD datasets" folder (devang03mgr) is **not** external: its FMD (746) and lumpy (1,207) folders match CowHealth-6K's `Foot-and-mouth` and `Lumpycows-2` folders exactly (dataset survey, 28 Nov 2026). |
| ISS-D6 | Unaudited raw data | `VQA Datasets/`: about 7,700 files, including a 2,091-image "lumpy_balanced" folder built by duplicating minority images (Pal 2025, Zenodo 11003967), and `.jpg~` backup files in `FMD_Cattle/1`. The 2026 Vet Sci paper removed 51% of devang03mgr images as near-duplicates. |
| ISS-D7 | Hold flags not enforced | 434 images with hold flags and 1,037 review flags remain in training exports. |
| ISS-M1 | Auxiliary loss has no gradient path to projector or decoder | `nb03_part2.py` `Head.forward` uses `feats.mean(1)` from frozen encoder features; notebook 05 cell "compact_batch" does the same. |
| ISS-M2 | Decoder shows no measurable benefit on the one-label task | Table I: ConvNeXt-Qwen3 93.75% vs its auxiliary head 95.54% vs plain ConvNeXt 94.8% (Table A). |
| ISS-M3 | Encoder comparison confounds initialisation | CNN encoders load disease-tuned Notebook 01 weights; SigLIP loads generic weights. |
| ISS-M4 | Hybrid fuses misaligned grids | Centre-crop CNN grid concatenated position-wise with full-frame SigLIP grid. |
| ISS-M5 | Architecture novelty not established | Both 25 Nov reviews: "evidence for an original architecture is weak". |
| ISS-E1 | Lenient parsers mis-score answers | "No FMD visible" scored as FMD; unparsed predictions plotted as LSD (`nb02_part2.py`, `nb03_part3.py`). |
| ISS-E2 | Leakage experiment changes the test set | Notebook 01 draws a new test set for the leaky split; +6.1 points mixes contamination with composition. |
| ISS-E3 | Headline table incomplete | Table L omits six LLaVA and Qwen3-VL-2B rows present in Table F, including the best VLM (96.43%). |
| ISS-E4 | Image-level bootstrap on grouped data | `nb03_part3.py` resamples images, not duplicate groups. |
| ISS-E5 | No grounding controls | No blank-image, image-swap or text-only baseline in any archived run. |
| ISS-E6 | No human-rating protocol | No rubric, rater count, blinding, agreement statistic or sample-size plan. |
| ISS-E7 | Unequal seed budgets | CNNs 3 seeds; VLMs 1 seed. |
| ISS-H1 | Latency measured only on a T4 GPU | Tables D, F, J. No CPU VLM, phone, peak RAM or cold-start numbers. |
| ISS-H2 | Mismatched timing boundaries | CNN forward-only times tabulated beside VLM preprocess-plus-generate times (Table H, L). |
| ISS-R1 | Unpinned data and model revisions, silent fallbacks | Notebooks load the Hub dataset by branch; fall back to the official split and ImageNet weights without changing run identity. |
| ISS-R2 | Two sources of truth for notebooks | Notebooks 02 and 03 are generated from `notebooks/build/*.py`; notebook 05 (167 cells) has no saved outputs. |
| ISS-R3 | Credentials inside the shared folder | `.env` with a Hub token and `kaggle (1).json` in the repo root (git-ignored, still shared on disk). |
| ISS-F1 | Folder hygiene | Two paper folders with duplicates and off-topic PDFs; three SRS versions without a current marker; failed-run logs beside valid results; promotional wording in `comparison.md`. |
| ISS-S1 | Unsupported scope claims | Offline 30 s CPU target, Pashto, farmer app and multi-species appear in results-style text without any artifact. |

## 4. Research questions and hypotheses

These drive the architecture requirements in Section 7.3. Each hypothesis names the measurement that would falsify it.

| ID | Research question | Hypothesis (TARGET) | Falsified if |
|---|---|---|---|
| RQ1 | Can a compact model (encoder under 30 M parameters, decoder under 1 B parameters) answer image-grounded questions about livestock photos with veterinarian-rated quality close to a 2 B general VLM? | Paired vet-rated "correct and grounded" rate within 5 points of fine-tuned Qwen3-VL-2B. | Paired difference worse than 5 points with a 95% group-bootstrap interval excluding zero. |
| RQ2 | Does an explicit, supervised clinical-sign bottleneck between encoder and decoder reduce unsupported findings in generated answers? | Visual hallucination rate and image-swap answer-change failures lower than the same model without the bottleneck. | No reduction, or sign accuracy below the standalone classifier by more than 3 points. |
| RQ3 | Can the model abstain or request a better photo on unusable or out-of-scope images? | Selective-risk curve dominates a confidence-thresholded classifier; at least 80% of constructed unanswerable items receive an abstention. | Abstention rate on unanswerable items below 60%. |
| RQ4 | What does the architecture cost on real devices? | Full image-to-answer path under 30 s p95 and under 2.5 GB peak RAM on a named 6 GB Android phone; under 10 s on a 4-core laptop CPU. | Measured p95 above target on the named devices. |
| RQ5 | Can the same decoder and code adapt to a second disease or species with a few hundred images by training only the sign head, projector adapter and a LoRA, with the decoder frozen? | Second-domain macro-F1 within 5 points of a from-scratch CNN trained on the same images, with no drop above 2 points on the first domain. | Forgetting above 2 points or transfer gap above 5 points. |

RQ5 decision (28 Nov 2026): no public dataset outside cattle LSD/FMD reaches 300 images per class with a verified licence (see `future_diseases.md`). RQ5 is therefore **design and code only** in the first paper: the adapter mechanism (FR-MOD-08, FR-DAT-12) is built and tested on a held-out cattle sub-domain, and the retraining on further diseases is future work listed in `future_diseases.md`.

## 5. Stakeholders and users

| Stakeholder | Role in this SRS |
|---|---|
| Study team (Zahir Ahmad, Mehran Ullah) | Build and run the platform; own all code. |
| Supervisor | Approves scope and reviews claims. |
| Veterinary reviewers (at least one, ideally two) | Write independent visible-sign annotations and rate model answers under a fixed rubric, blinded to model identity. |
| Journal reviewers | Consumers of the reproducibility bundle; the acceptance criteria in Section 9 are written for them. |
| Future adopters (other species or diseases) | Consumers of the adapter mechanism and documentation. |
| Farmers and field veterinarians | End users of the eventual product; not users of this platform. |

## 6. System overview

The platform has six modules. Each is a Python package with its own tests; notebooks become thin runners.

```
smartvet/                 (installable package)
  data/        manifest, hashing, dedup, view labels, splits, label-blind QA, review manifests
  review/      review-manifest export/import, rating store (append-only), agreement statistics
  model/       encoder registry, sign head, projector, decoder wrapper, abstention and quality gates, adapters
  train/       stage schedules, pinned revisions, run identity, checkpoint and resume
  eval/        strict parsers, grounding controls, group bootstrap, paired tests, rater protocol, table builder
  device/      export (ONNX, GGUF), quantisation, benchmark harness, result schema
docs/design/       SRS, design, plan, reporting checklist
notebooks/v2/  one Kaggle runner per stage, each importing smartvet
```

Data flow: raw sources → manifest and audit → curated release (versioned, hashed) → review manifests → vet annotations → frozen splits → training runs (pinned) → predictions and raw answers → evaluation tables and figures → device artifacts → device measurements → paper tables. Every arrow writes a file with a hash recorded in the run identity.

## 7. Functional requirements

Priority: **M** must, **S** should, **C** could. Status: **New** or **Change** (modifies existing code).

### 7.1 Data engine (FR-DAT)

| ID | Pri | Requirement | Addresses |
|---|---|---|---|
| FR-DAT-01 | M | Build a single image manifest over all sources (CowHealth-6K, Kaggle Cattle Diseases, Zenodo FMD, Mendeley LSD, Zenodo LSD DataHub, any later source) with: stable ID, source, version, original path, source label, normalised label, SHA-256, decoded-pixel hash, pHash and dHash, dimensions, EXIF orientation, licence, redistribution status, parent ID for derived files, augmentation-family ID. | ISS-D6 |
| FR-DAT-02 | M | Detect exact, decoded-pixel and near-duplicates across all sources (pHash Hamming 6 or less plus an embedding cosine check above 0.95), including flips, crops and resized copies; write a duplicate-group ID and a split-group ID. Quarantine cross-label groups; never resolve by majority vote. | ISS-D4, ISS-D6 |
| FR-DAT-03 | M | Produce a contact sheet and a CSV for every ambiguous pair; accept adjudication decisions from a CSV and record the reason per decision. | ISS-D4 |
| FR-DAT-04 | M | Flag non-photographs (collages, illustrations, screenshots), embedded text or watermarks, non-cattle species, blur and tiny images; flags are review candidates, not deletions. | ISS-D6 |
| FR-DAT-05 | M | Assign a coarse view label (body/skin, mouth/head, foot/leg, udder/teat, eye, whole animal, other) to every image. The label must come from a vet or trained annotator who sees only the image, never from the generated region string. Publish class-by-view counts for every split. | ISS-D1 |
| FR-DAT-06 | M | Build splits that are group-aware (duplicate and augmentation families never cross splits) and stratified by class and view; write a split manifest with a hash. Provide a **source-disjoint external test split**. Decision (28 Nov 2026): train on CowHealth-6K only; the external test is the union of Zenodo 7779246 (FMD, about 380), Mendeley w36hpf86j2 (324 LSD / 700 normal) and Zenodo 11003967 (1,019 LSD-graded), after cross-source de-duplication against the training set. This is the same external set used by Valerio and Ticona 2026 (Vet Sci 13(9):962), so results are directly comparable. The devang03mgr Kaggle set is excluded from the external test because it overlaps CowHealth-6K. | ISS-D1, ISS-D5 |
| FR-DAT-07 | M | Regenerate image-grounded QA (diagnosis, visible signs, location, morphology, severity, image quality) **label-blind**: the teacher sees the image and the question only. Keep the label-conditioned v1 answers for comparison but mark them `conditioned=true`. Knowledge QA keeps its KB source IDs. | ISS-D2 |
| FR-DAT-08 | M | Provide a sign vocabulary file (JSON) per domain listing visible clinical signs (for cattle LSD/FMD/Healthy: skin nodules, scabs or sit-fasts, oral vesicles or erosions, drooling, foot lesions, lameness posture, nasal discharge, ocular discharge, swelling, no visible lesion, image unusable) with a definition and KB source each; the vet reviews and signs off the vocabulary before annotation starts. | ISS-M5, RQ2 |
| FR-DAT-09 | M | Exclude held and quarantined images from every curated training export; record the exclusion count and reason list in the release notes. | ISS-D7 |
| FR-DAT-10 | M | Version each curated release (`release_id`, content hash, counts per class, view and split, licence summary, exclusion list) and refuse training on an unversioned release. | ISS-R1 |
| FR-DAT-11 | S | Construct an **unanswerable and out-of-scope** evaluation set: blank and grey images, pixel-shuffled images, non-cattle animals, heavily blurred copies, cropped backgrounds with no animal; each carries the expected abstention answer. | RQ3 |
| FR-DAT-12 | S | Support a second domain (new species or disease) by adding a source folder, a label map and a sign vocabulary file only; no code change. | RQ5 |

### 7.2 Veterinary review (FR-REV)

| ID | Pri | Requirement | Addresses |
|---|---|---|---|
| FR-REV-01 | M | Export a dated, de-identified review manifest: item ID, image, view, questions to answer, blinded model answers where applicable, and nothing that reveals the folder label or model identity. | ISS-D3, ISS-E6 |
| FR-REV-02 | M | Collect **independent visible-sign annotations** on the frozen test sets: the vet ticks signs from the vocabulary and writes a one-line impression before seeing any teacher or model text. | ISS-D3 |
| FR-REV-03 | M | Store every rating as an append-only record keyed by release ID, item ID, reviewer ID, rubric version and timestamp; a second rating never overwrites the first. Export agreement statistics (Cohen's kappa for two raters, Krippendorff's alpha for more) and an adjudication record. | ISS-E6 (judge P2) |
| FR-REV-04 | M | Implement the answer-quality rubric as data: correct, grounded in the image, complete, safe (no dose, has veterinary referral), abstained appropriately; each 0/1 with a free-text reason. | ISS-E6 |
| FR-REV-05 | M | Refuse to compute a primary statistic unless prespecified paired coverage (at least 90% of eligible items) and a minimum number of independent groups are met; otherwise emit a coverage report. | Final review item 5 |
| FR-REV-06 | S | Import the existing 247 answer edits and the one portal decision into the new store with scope "thumbnail screening", so no work is repeated. | ISS-D3 |

### 7.3 Model framework (FR-MOD)

| ID | Pri | Requirement | Addresses |
|---|---|---|---|
| FR-MOD-01 | M | Encoder registry: any backbone that returns a spatial grid can be plugged in by name (candidates fixed in the design document after the literature review; at least one CNN, one hybrid conv-attention, one ViT control). All encoders use the **same initialisation policy** within a comparison (either all ImageNet-pretrained or all domain-tuned by the same recipe). | ISS-M3 |
| FR-MOD-02 | M | Fixed visual token budget per model, configurable (16, 36, 49 or 64 tokens), produced by adaptive pooling of the grid; the budget is part of the run identity. | RQ4 |
| FR-MOD-03 | M | **Sign head**: multi-label classifier over the domain sign vocabulary plus the class head, attached to **trainable shared features** (the projected tokens or a shared adapter), so the sign loss has a gradient path to the projector. A unit test asserts a non-zero projector gradient from the sign loss alone. | ISS-M1, RQ2 |
| FR-MOD-04 | M | **Sign tokens**: predicted sign states (present, absent, uncertain) are converted to learned embeddings and prepended to the visual tokens as decoder input, so the decoder is conditioned on both pixels and explicit signs. A configuration switch removes the sign tokens for the ablation. | RQ2 |
| FR-MOD-05 | M | Decoder wrapper for a small causal LM (under 1 B parameters, candidate list fixed in the design document) accepting `inputs_embeds`, with LoRA on attention and MLP projections only; the decoder weights are never fully fine-tuned. | RQ1, RQ5 |
| FR-MOD-06 | M | **Abstention gate**: a selective-prediction score (maximum softmax plus energy score on the class head, and the image-quality head) that maps to one of three outputs: answer, answer with low-confidence warning, or abstain with a retake or veterinary-referral message. Thresholds are fit on validation only. | RQ3 |
| FR-MOD-07 | M | **Photo-quality head**: predicts usable, poor, unusable from the image, trained on the existing `image_quality` labels after vet confirmation and on constructed degradations. | RQ3 |
| FR-MOD-08 | M | **Domain adapter**: a new domain adds a sign vocabulary, a sign head, a projector adapter and a LoRA set; the encoder and decoder base weights are frozen and shared. A router is not required for v2 (the user selects species). | RQ5 |
| FR-MOD-09 | M | Hybrid encoders, if used, fuse grids computed on the **same image view** at the same resolution, or keep separate token streams. Centre-crop fusion is a named control, not the default. | ISS-M4 |
| FR-MOD-10 | S | Template-grounded safety layer: knowledge answers (treatment, prevention, farmer action) are produced from the KB template bank indexed by predicted class and signs, not generated freely; the generator handles image-grounded answers only. A configuration switch allows free generation for comparison. | ISS-S1, safety rules |
| FR-MOD-11 | C | Multiple-choice and yes/no answers are scored by comparing the log-likelihood of the allowed continuations, not by parsing free text. | ISS-E1 |

### 7.4 Training (FR-TRN)

| ID | Pri | Requirement | Addresses |
|---|---|---|---|
| FR-TRN-01 | M | Every run pins: dataset release hash, split manifest hash, base model revisions (full commit SHAs), encoder checkpoint hash, code version (git commit or source hash), configuration, seed, package versions, hardware. The run ID is a hash of these; a change to any produces a new run ID. | ISS-R1 |
| FR-TRN-02 | M | No silent fallback. A missing split manifest or encoder checkpoint stops the run with an error unless `allow_fallback=<name>` is set, in which case the fallback name becomes part of the run ID. | ISS-R1 |
| FR-TRN-03 | M | Stage schedule: stage A sign head and projector; stage B projector plus decoder LoRA; stage C optional encoder last-block unfreeze. Each stage writes a checkpoint, curves, and the trainable parameter count. | ISS-M1 |
| FR-TRN-04 | M | Ablation pairs (with and without sign tokens, with and without sign loss, encoder swaps, token budgets) start from identical shared weights, data order and seeds. | ISS-M1, ISS-E7 |
| FR-TRN-05 | M | Same seed budget for every model in a headline comparison (three seeds), or the table labels single-seed rows. | ISS-E7 |
| FR-TRN-06 | M | Fits one Kaggle T4 (16 GB) per job: fp16 or NF4 base, SDPA attention, gradient checkpointing, micro-batch 1 with accumulation; checkpoints pushed to a private Hub repo at least every 30 minutes; resumable. | Constraint C1 |
| FR-TRN-07 | M | Paired leakage experiment: fixed test IDs; a contaminated training set swaps in near-duplicates of a prespecified test subset with matched size and class counts; report clean versus contaminated accuracy on identical test cases, split into exposed and untouched subsets. | ISS-E2 |

### 7.5 Evaluation (FR-EVL)

| ID | Pri | Requirement | Addresses |
|---|---|---|---|
| FR-EVL-01 | M | One strict parser shared by all models: exact label match after normalisation; negations, multi-label and out-of-scope text map to `invalid`; `invalid` is a separate row in confusion matrices and counts as wrong in accuracy. Unit tests cover negation, multi-label, empty, and out-of-scope strings. | ISS-E1 |
| FR-EVL-02 | M | Raw answers, parsed outcome, confidence score and abstention flag are stored per item per model per seed. | ISS-E3 |
| FR-EVL-03 | M | Grounding controls run for every generative model on the same items: real image, blank or grey image, pixel-shuffled image, text-only (no image), within-dataset image swap with a **different-sign** donor (manifest with original and donor IDs, view, and sign difference), and a hard-negative swap. Report accuracy drop, answer-change rate, and visual hallucination rate (right on real, right on shuffled) with intervals. | ISS-E5 |
| FR-EVL-04 | M | Sign-level grounding: sign-head accuracy and sign mentions in generated text compared on real versus swapped images. | RQ2 |
| FR-EVL-05 | M | Uncertainty: bootstrap by duplicate or animal group (not image), 2,000 resamples, 95% intervals; paired differences between models by paired group bootstrap and McNemar's test for classification. | ISS-E4 |
| FR-EVL-06 | M | Subgroups: per class, per view, per image-quality level, per source dataset, each with denominators. | ISS-D1 |
| FR-EVL-07 | M | Selective prediction: risk-coverage curves and area under them for every model with an abstention score; abstention rate on the unanswerable set. | RQ3 |
| FR-EVL-08 | M | Human rating protocol executed from data: blinded, randomised order, two raters on a prespecified overlap, agreement statistics, adjudication, prespecified primary comparison and seed policy; sample size planned from pilot disagreement before the final run. | ISS-E6 |
| FR-EVL-09 | M | Table and figure builder reads only result manifests, asserts the expected row set (every model, precision and seed), and fails on missing rows. | ISS-E3 |
| FR-EVL-10 | S | Automatic text metrics (ROUGE-L, BERTScore) reported as secondary only, with a validation of any LLM-judge against human ratings on the overlap. | ISS-E6 |

### 7.6 Device benchmark (FR-DEV)

| ID | Pri | Requirement | Addresses |
|---|---|---|---|
| FR-DEV-01 | M | Export path for the compact model: encoder plus sign head plus projector to ONNX (INT8 after calibration), decoder plus LoRA merged to GGUF (Q4_K_M and Q8_0), with a script that verifies output agreement against the PyTorch model on a fixed set of 50 images (sign-head F1 and exact-answer agreement). | ISS-H1 |
| FR-DEV-02 | M | Same boundary for every system: image bytes in, final text out, including preprocessing and decoding, fixed answer-length cap and greedy decoding. Forward-only encoder times reported separately. | ISS-H2 |
| FR-DEV-03 | M | Measure on named devices: Kaggle 4-vCPU CPU, the team's laptop CPU, and at least one Android phone (model, RAM, OS, runtime version named); report cold and warm p50 and p95, peak RSS, artifact size on disk, tokens per second, failures and thermal notes, after 5 warm-up runs and at least 50 images. | ISS-H1 |
| FR-DEV-04 | M | Run the CNN-plus-templates baseline and, where it loads, the quantised Qwen3-VL-2B under the identical protocol; record "did not load" as a result. | ISS-H1 |
| FR-DEV-05 | S | Accuracy of the quantised artifacts re-evaluated on the frozen test set (not only on the GPU model). | ISS-H1 |

### 7.7 Reproducibility, documentation and hygiene (FR-REP, FR-DOC)

| ID | Pri | Requirement | Addresses |
|---|---|---|---|
| FR-REP-01 | M | `smartvet` installable package with unit tests (pytest) for parsers, hashing, splits, gradient path, bootstrap, table assertions; continuous test run before any Kaggle submission. | ISS-R2 |
| FR-REP-02 | M | Notebooks are thin runners (configuration plus `smartvet` calls); no model or metric code lives only in a notebook. The `notebooks/build` generator is retired. | ISS-R2 |
| FR-REP-03 | M | Reproducibility bundle per paper table: manifests, run IDs, predictions, checkpoints or adapter hashes, environment lock file, and a script that rebuilds every table and figure. | ISS-R1, ISS-E3 |
| FR-REP-04 | M | Credentials only in environment variables or Kaggle secrets; `.env` and `kaggle*.json` moved out of the shared folder; a pre-commit check blocks them. | ISS-R3 |
| FR-DOC-01 | M | One current SRS and design document in `docs/v2`; v1 to v3 documents moved to `docs/archive` with a one-line index. | ISS-F1 |
| FR-DOC-02 | M | One `papers/` folder with a reading-list CSV (title, venue, year, DOI, why it matters); duplicates and off-topic PDFs removed. | ISS-F1 |
| FR-DOC-03 | M | Neutral wording in all documents; no promotional phrases, no emojis, no colours in generated figures other than greyscale plus one accent; claims labelled VERIFIED, EXPERIMENTAL, INFERENCE, TARGET. | ISS-F1, ISS-S1 |
| FR-DOC-04 | M | CLAIM 2024 and TRIPOD+AI checklist filled per paper draft and stored with the bundle. | Reviewer expectation |
| FR-DOC-05 | S | Dataset card (datasheet) and model card for every released artifact, including licence per source and known biases (view distribution, web-scraped origin). | ISS-D6 |

## 8. Non-functional requirements

| ID | Requirement | Type |
|---|---|---|
| NFR-01 | Any headline result can be rebuilt from the bundle by a third party without contacting the authors. | Reproducibility |
| NFR-02 | Training fits free Kaggle (2 T4, 30 GPU-hours per week, 12-hour sessions). Total GPU budget for the full experiment plan under 60 GPU-hours. | Constraint |
| NFR-03 | TARGET: full image-to-answer path under 30 s p95 and under 2.5 GB peak RSS on the named 6 GB Android phone; under 10 s p95 on the 4-core laptop CPU. | Performance |
| NFR-04 | TARGET: compact model within 5 points of fine-tuned Qwen3-VL-2B on vet-rated grounded correctness; sign-head macro-F1 within 3 points of the standalone classifier. | Quality |
| NFR-05 | Every generated answer carries the veterinary-confirmation disclaimer; suspected LSD or FMD answers include isolation, movement-stop and reporting guidance; no drug doses. Enforced by a validator with tests. | Safety |
| NFR-06 | Image and QA data are released only with per-source licence compliance; reviewer identities are pseudonymised. | Legal, privacy |
| NFR-07 | Adding a domain requires only data files, a sign vocabulary and a configuration entry; verified by adding the second domain without a code change to `smartvet/model`. | Extensibility |

## 9. Verification and acceptance

Each requirement is accepted by one of: **T** unit or integration test, **A** artifact inspection, **R** run record, **H** human-review record, **D** device log.

| Requirement group | Acceptance evidence |
|---|---|
| FR-DAT-01 to 04, 09, 10 | T on hashing and grouping; A: manifest, audit report, release notes with counts and exclusion list. |
| FR-DAT-05, 06 | A: class-by-view table for every split; zero cross-split duplicate groups; external split from a named source. |
| FR-DAT-07 | A: regenerated QA with `conditioned=false`; sample of 100 compared by a vet against v1. |
| FR-DAT-08, FR-REV-01 to 06 | H: signed vocabulary, review manifests, append-only ratings with two raters on the overlap, agreement statistics. |
| FR-MOD-03 | T: projector gradient norm from sign loss alone is greater than zero. |
| FR-MOD-01 to 11 | T on shapes and switches; R: run records for each configuration. |
| FR-TRN-01 to 07 | R: run ID changes when any pinned input changes; fallback appears in run ID; paired leakage report. |
| FR-EVL-01 | T: negation, multi-label, empty and out-of-scope strings map to `invalid`. |
| FR-EVL-02 to 10 | A: results tables with intervals, grounding-control table, risk-coverage figures, rating protocol record. |
| FR-DEV-01 to 05 | D: device logs with device, OS, runtime, precision, p50, p95, RSS, failures; agreement report between PyTorch and exported artifacts. |
| FR-REP, FR-DOC | A: test run log, bundle contents, folder index, filled checklists. |

## 10. Traceability (issue to requirement)

| Issue | Requirements |
|---|---|
| ISS-D1 | FR-DAT-05, FR-DAT-06, FR-EVL-06 |
| ISS-D2 | FR-DAT-07 |
| ISS-D3 | FR-REV-01, 02, 06 |
| ISS-D4 | FR-DAT-02, 03 |
| ISS-D5 | FR-DAT-06 |
| ISS-D6 | FR-DAT-01, 04, FR-DOC-05 |
| ISS-D7 | FR-DAT-09 |
| ISS-M1 | FR-MOD-03, FR-TRN-03, 04 |
| ISS-M2 | RQ1, RQ2, FR-EVL-03, 04, 08 |
| ISS-M3 | FR-MOD-01 |
| ISS-M4 | FR-MOD-09 |
| ISS-M5 | FR-MOD-03, 04, 06, 08; design document |
| ISS-E1 | FR-EVL-01, FR-MOD-11 |
| ISS-E2 | FR-TRN-07 |
| ISS-E3 | FR-EVL-02, 09 |
| ISS-E4 | FR-EVL-05 |
| ISS-E5 | FR-EVL-03, 04 |
| ISS-E6 | FR-REV-03, 04, 05, FR-EVL-08 |
| ISS-E7 | FR-TRN-05 |
| ISS-H1 | FR-DEV-01, 03, 04, 05 |
| ISS-H2 | FR-DEV-02 |
| ISS-R1 | FR-DAT-10, FR-TRN-01, 02, FR-REP-03 |
| ISS-R2 | FR-REP-01, 02 |
| ISS-R3 | FR-REP-04 |
| ISS-F1 | FR-DOC-01, 02, 03 |
| ISS-S1 | FR-MOD-10, FR-DOC-03 |

## 11. Constraints, assumptions and open items

Constraints (VERIFIED): C1 free Kaggle T4 only, no local GPU; C2 local machine is Windows 10 with Python 3.10 and no torch; C3 the four raw datasets are web-sourced with licences still to be recorded; C4 vet time is limited and unpaid.

Clarification round, 28 November 2026. Decisions recorded from the study lead:

| ID | Question | Decision |
|---|---|---|
| OPEN-1 | Veterinary reviewer capacity | **One veterinarian, about 10 to 20 hours.** Consequence: independent sign annotation of about 300 test images plus blinded rating of about 200 paired answers is feasible; inter-rater agreement is not. The paper must state single-rater reference labels as a limitation. FR-REV-03 keeps the append-only two-rater design so a second rater can be added later. |
| OPEN-2 | Measurement devices | **Android phone with 6 GB RAM or more, a laptop or desktop CPU, and an iPhone.** Exact models, RAM and OS versions to be recorded in the device benchmark configuration before the first measurement (FR-DEV-03). |
| OPEN-3 | Data strategy | **Train on CowHealth-6K only; hold the other sources out as the external test** (see FR-DAT-06 for the corrected source list). |
| OPEN-4 | Second domain for RQ5 | **Deferred.** The study lead will retrain the architecture on further diseases later; `future_diseases.md` catalogues camera-detectable diseases of cattle, sheep, goats, horses, camels, dogs and cats with data availability. RQ5 becomes a code-and-design requirement in the first paper. |
| OPEN-5 | Timeline and venue | Not yet answered. Assumption until answered: one applied methods paper for a Q1 agricultural or veterinary informatics journal; all M requirements in scope, S requirements if GPU budget allows, C requirements deferred. |
| OPEN-6 | Label-blind regeneration with the same teacher | Not yet answered. Assumption until answered: yes, about 10 GPU-hours on Kaggle, run once on the frozen curated release. |

## 12. Definitions

- **Group**: a set of images judged to derive from the same animal, photo or augmentation family; the unit of splitting and bootstrapping.
- **Sign**: a visible clinical finding from the domain vocabulary; not a diagnosis.
- **Grounded**: an answer whose stated findings are visible in the image according to the vet reference.
- **Abstain**: the model declines to answer and requests a better photo or veterinary examination.
- **Run identity**: the hash of every pinned input of a training or evaluation run.
