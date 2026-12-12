# SmartVet v2 module design: SmartVet-SG (sign-grounded compact vision-language model)

**Date:** 28 November 2026
**Status:** Design for approval. Implements `01_SRS_v4_draft.md`. Nothing in this document has been run; every number about SmartVet-SG is a TARGET or a design value, never a result.
**Evidence base:** `reports/Hardware friendly veterinary VLM design.md` and the five note files in `research_notes/Hardware friendly veterinary VLM design/`.

---

## 1. Intent

Build a small model that looks at a livestock photo and answers questions about **what is visibly there**, says when the photo cannot answer the question, and runs offline on a phone or a laptop CPU. Build it so that the same code and the same frozen encoder and decoder can later be retrained for other diseases and species by changing data and small adapters.

Why this and not the earlier ConvNeXt-to-Qwen design: the earlier model produced one disease word, its decoder added nothing a classifier could not do, and the dataset lets a model reach about 60% accuracy from the photo view alone. A publishable contribution has to show something a classifier with templates cannot do, and it has to survive shortcut controls.

## 2. Goals, non-goals, anti-goals

**Goals**
1. A model whose text output is conditioned on an explicit, supervised list of visible clinical signs, so every stated finding can be checked against a sign prediction.
2. View-aware honesty: a sign whose body region is not in the photo is reported as "not assessable", not "absent".
3. Abstention on unusable and out-of-scope photos.
4. Measured cost on named devices (laptop CPU, Android phone with 6 GB or more, iPhone if a Mac is available for the build).
5. A platform (data, review, evaluation, reproducibility) that removes all 25 issues listed in the SRS.
6. Adding a domain needs data files, a sign vocabulary and a configuration entry only.

**Non-goals (first paper)**: farmer app, cloud API, Urdu or Pashto output, video, training on a second species, lesion segmentation.

**Anti-goals (would make the work fail even if it runs)**
- Reporting any accuracy without the view-only, thumbnail and text-only controls beside it.
- Any training or evaluation label that came from a generator that was shown the folder label.
- A latency number without device, runtime, precision and measurement boundary.
- The words "novel", "first" or "clinically validated" without the evidence the SRS requires.

## 3. Constraints

- Free Kaggle only (2 T4 16 GB, about 30 GPU-hours per week, 12-hour sessions); local machine is Windows 10, Python 3.10, no GPU.
- One veterinarian, 10 to 20 hours in total.
- Training data: CowHealth-6K (2,317 curated images, about 1,300 to 1,900 unique after stricter de-duplication, to be measured). External test: Zenodo 7779246, Mendeley w36hpf86j2, Zenodo 11003967.
- Sub-1B decoders lose accuracy at 4-bit weights (Qwen2.5-0.5B loses 38% relative on GSM8K at W4, about lossless at W8; edge notes KQ6), so 8-bit is the default decoder precision and 4-bit is an ablation.
- Hybrid conv-attention encoders are fast on Apple Neural Engine but 10 to 40 times slower on a Pixel 6 CPU and fail on some Android DSPs (MobileNetV4 paper Table 6; edge notes KQ1), so the primary encoder must be pure convolution.

## 4. Approaches considered

All three use the same encoder, heads and decoder; they differ in what the decoder is allowed to see.

| | A. Sign-text bottleneck | B. Visual tokens only | C. Signs plus visual tokens (chosen) |
|---|---|---|---|
| Decoder input | Text listing sign states, view, quality, class scores. No image embeddings. | Projected image tokens only (the earlier SmartVet-VL Lite idea). | Sign-state tokens followed by a small number of projected image tokens. |
| Hardware cost | Lowest: plain text LLM in llama.cpp, no embedding injection, zero visual prefill tokens. | Needs custom embedding injection; 16 to 64 prefill tokens. | Same as B plus about 20 sign tokens. |
| Grounding | Strongest by construction: the decoder cannot see anything the sign head did not report. | Weakest: nothing ties the text to checked findings. | Strong if the decoder follows the sign tokens; measured by the intervention test. |
| Risk | Information loss: details outside the vocabulary (colour, count, exact location) are invisible to the decoder. Typical bottleneck cost is 0 to 7 points (Koh 2020; Label-free CBM). | Hallucination; already shown to add nothing on the label task. | Leakage: the decoder may ignore sign tokens and read pixels (Mahinpei 2021). |
| Nearest prior work | Patricio et al. two-step dermatology pipeline (frozen 7 to 8 B LLM, no training) | MobileVLM, FastVLM, earlier SmartVet-VL | PromptMRG (AAAI 2024): disease-state tokens prepended to a BERT-size decoder, CE-F1 0.370 to 0.444 |

**Decision.** Build C as the full model with two switches (`use_sign_tokens`, `use_visual_tokens`), so A and B are ablations of the same code and weights. The paper's central experiment is this three-way ladder plus the CNN-with-templates baseline: how much pixel access does a small decoder need once the signs are explicit, and what does each step cost on a phone. If A matches C on vet-rated quality, the recommended deployment is A, which is the cheapest model, and that is a publishable finding either way.

Why not the alternatives as the main design: A alone cannot answer location or morphology questions outside the vocabulary; B alone repeats the earlier result that reviewers rejected.

## 5. Architecture

```mermaid
flowchart LR
    IMG["Photo, 320 px"] --> ENC["Encoder (frozen, pure conv)<br/>MobileNetV4-Conv-M"]
    ENC --> POOL["Adaptive pool to N tokens<br/>N = 36 default"]
    POOL --> P1["Shared trunk P1 (trainable)<br/>LayerNorm, Linear, GELU"]
    P1 --> SQ["Sign queries<br/>one learned query per sign,<br/>one cross-attention layer"]
    P1 --> RH["Region-visibility head"]
    P1 --> QH["Photo-quality head"]
    SQ --> SH["Sign logits"]
    SH --> CH["Class head<br/>linear on sign logits (+ optional residual)"]
    RH --> ST["Sign states:<br/>present / absent / not assessable"]
    SH --> ST
    QH --> GATE["Abstention gate"]
    CH --> GATE
    ST --> SE["Sign-state embeddings"]
    P1 --> P2["Projector P2 to decoder width"]
    SE --> DEC["Decoder (frozen + LoRA)<br/>Qwen3-0.6B"]
    P2 --> DEC
    Q["Question"] --> DEC
    GATE --> OUT["Answer, warning, or abstain"]
    DEC --> OUT
    ST --> TPL["KB template bank<br/>(knowledge answers)"]
    TPL --> OUT
```

### 5.1 Perception stack (`smartvet/model/perception.py`)

| Part | Design | Why |
|---|---|---|
| Encoder | `timm` backbone returning the stride-32 feature map. Registry entries (all verified to exist on the Hub, 28 Nov 2026): `mobilenetv4_conv_medium.e500_r256_in1k` (9.8 M, primary), `convnext_tiny.fb_in1k` (28.6 M, accuracy reference and link to earlier results), `efficientnet_lite0.ra_in1k` (4.7 M, smallest, quantisation-friendly), `repvit_m1_1.dist_450e_in1k` (8.9 M, alternative pure conv), `fastvit_sa12.apple_in1k` (11.6 M, hybrid, Apple licence, iPhone comparison only), `vit_base_patch16_siglip_224.v2_webli` (92.9 M, ViT control). All start from the published ImageNet or WebLI weights; no encoder starts from disease-tuned weights (fixes ISS-M3). | MobileNetV4-Conv-M: 79.9% ImageNet, 11.4 ms on a Pixel 6 CPU at INT8, runs on every Android target (edge notes KQ2). |
| Input size | 320 px default, longest side resized, aspect preserved with padding (no centre crop, so lesions at the frame edge are kept). 224 and 448 are ablations. | Conv encoders scale linearly with pixels; lesions are small textures. |
| Token budget | Adaptive average pool of the feature map to a g by g grid; N = g squared in {16, 36, 64}; default 36. | Natural-image VQA loses about 2 points at 16 tokens; documents collapse, but this task has no text (compact notes KQ2). |
| Shared trunk P1 | `LayerNorm(C) → Linear(C, 512) → GELU`; output `H` of shape N by 512. Trainable in every stage. | Every head and the decoder path read `H`, so perception losses shape what the decoder sees (fixes ISS-M1). |
| Sign queries | K learned queries (one per sign in the vocabulary), one multi-head cross-attention layer over `H` (4 heads), then a per-sign linear layer to one logit. Attention weights are saved as a g by g map per sign. | Per-sign evidence maps for the failure analysis; multi-label design that scales with vocabulary size. |
| Region-visibility head | Mean-pooled `H` → Linear → R sigmoid outputs (cattle: mouth, feet, skin or body, eye, udder). | Enables "not assessable". |
| Photo-quality head | Mean-pooled `H` → Linear → 3 classes (usable, poor, unusable). | Abstention and retake request. |
| Class head | `Linear(K, C)` on sign logits (the bottleneck). Switch `class_residual=true` adds `Linear(512, C)` on pooled `H`; default off. | With the residual off, the class is explained by the signs; the residual measures what the bottleneck costs. |
| Sign state | For sign k with required region r(k): `not_assessable` if the region probability is below its threshold; else `present` or `absent` by the sign threshold. Thresholds fit on validation. The sign-to-region map is part of the vocabulary file. | Stops the model from turning "mouth not in photo" into "no mouth lesions". |

### 5.2 Language stack (`smartvet/model/language.py`)

| Part | Design |
|---|---|
| Decoder | `Qwen/Qwen3-0.6B` (751.6 M parameters, Apache 2.0, thinking disabled), frozen, LoRA rank 16, alpha 32, dropout 0.05 on attention and MLP projections. Alternative for the size ablation: `HuggingFaceTB/SmolLM2-360M-Instruct` (361.8 M, Apache 2.0). |
| Sign-state embeddings | A table of K by 3 learned vectors of decoder width, initialised from the mean decoder embedding of the sign's text name plus the state word. One vector per sign is placed before the visual tokens. In ablation A the same information is given as plain text instead (`skin nodules: present; mouth lesions: not assessable; ...`). |
| Projector P2 | `Linear(512, d_decoder)` on `H`, giving N visual tokens. Skipped when `use_visual_tokens=false`. |
| Prompt layout | `system` (fixed safety instruction) → `user`: `[sign tokens][visual tokens]` + question → `assistant`: answer. Loss on answer tokens only. |
| Training signal for faithfulness | Sign states fed to the decoder are the reference states with probability 0.5 and the head's own predictions otherwise, so the decoder learns to follow the tokens and to tolerate head errors. |
| Knowledge answers | Not generated. Treatment, prevention and farmer-action answers come from the KB template bank keyed by predicted class and sign states, with the source ID attached, and pass the safety validator (no dose, veterinary referral, isolation and reporting text for suspected LSD or FMD). A switch enables free generation only for the comparison experiment. |

### 5.3 Abstention gate (`smartvet/model/gate.py`)

Inputs: quality probabilities, class logits (energy score and maximum softmax), number of assessable signs. Output is one of:
- **abstain**: quality is unusable, or energy score is beyond the out-of-scope threshold, or no relevant region is visible → fixed retake or referral message; the decoder is not called (saves the whole decode cost).
- **answer with warning**: quality is poor or confidence is below the validation threshold.
- **answer**.

Thresholds are chosen on validation to meet a target risk at a stated coverage and reported with risk-coverage curves, never as a single operating point only.

### 5.4 Domain pack (`smartvet/model/domain.py`, `configs/domains/*.yaml`)

A domain is a folder with: `signs.json` (signs, definitions, required region, KB source), `classes.json`, `templates.json`, and trained weights for P1, sign queries, heads, sign-state embeddings, P2 and the decoder LoRA. The encoder and decoder base weights are shared and frozen. Adding a domain does not touch `smartvet/model` code (NFR-07). The first paper tests the mechanism inside cattle: train domain "skin" (LSD versus healthy on body and head views), then add domain "mouth and foot" (FMD versus healthy) as a new pack, and measure that the first pack's results are unchanged (they must be identical, since nothing shared is updated) and how the second pack performs against joint training.

## 6. Data design

### 6.1 Sign vocabulary v0 for cattle (to be reviewed and signed by the veterinarian before any annotation)

| Sign | Required region |
|---|---|
| skin nodules | skin or body |
| skin scabs or sit-fasts | skin or body |
| open skin wound or ulcer | skin or body |
| swelling of limb, brisket or dewlap | skin or body |
| oral vesicle or blister | mouth |
| oral erosion or ulcer (tongue, gums, dental pad, lips) | mouth |
| drooling or ropey saliva | mouth |
| nasal discharge | mouth (muzzle) |
| ocular discharge | eye |
| foot lesion at coronary band or interdigital space | feet |
| hoof wall separation | feet |
| teat or udder lesion | udder |
| no visible lesion in the assessable regions | any |

Thirteen signs; the vocabulary is data, so the veterinarian may add, merge or remove signs.

### 6.2 Label sources

| Label | Training and validation | Test (internal and external) |
|---|---|---|
| Disease class | Folder label (stated as unverified source label) | Folder label, plus the veterinarian's photo impression recorded separately |
| Region visibility, signs, quality | **Silver**: label-blind checklist from the teacher (Qwen3-VL-8B sees only the image and a fixed yes / no / cannot tell question per region and sign; never the folder label) | **Gold**: the veterinarian ticks the same checklist on the photo before seeing any model or teacher output |
| Image-grounded QA text | Silver: label-blind teacher answers, filtered to drop answers that mention a sign the silver checklist marks absent or not assessable | Gold: veterinarian rating of model answers under the rubric |
| Yes/no sign questions | Generated from the checklist, balanced between present and absent (POPE-style negatives) | Generated from the gold checklist |
| Unanswerable set | Constructed: grey, pixel-shuffled, heavy blur, non-cattle photos, background crops | Same construction on held-out images |

The teacher's silver checklist is scored against the gold checklist on the test set; that agreement is reported as the label-noise estimate for training.

### 6.3 Gold set and the veterinarian's hours

- 300 images: 150 from the internal test split and 150 from the external sources, stratified by class and by view so that every class has every available view. About 1 minute per image: 5 hours.
- Answer rating: 200 items (model identity hidden, order randomised), each a question with the answers of the primary model and its comparators. About 1.5 minutes per item: 5 hours.
- Vocabulary sign-off and a 20-image calibration round: 1.5 hours.
- Total about 11.5 hours, inside the 10 to 20 hour budget. With n = 300, a proportion near 0.85 has a 95% interval half-width of about 4 points. Single-rater reference labels are stated as a limitation; the store keeps room for a second rater.

### 6.4 Splits

Group = connected component of the near-duplicate graph (exact hash, decoded-pixel hash, pHash and dHash at Hamming distance 6 or less including mirrored copies, and an embedding cosine check above 0.95 using the frozen primary encoder). Train, validation and internal test are stratified by class and coarse view at group level. External test images that match any training group are removed and counted. The ten unresolved pairs and all 350 exact-duplicate groups are resolved by the same code, with the veterinarian or study lead adjudicating only the ambiguous sheet.

## 7. Training design (`smartvet/train/`)

| Stage | Trainable | Loss | Data | Notes |
|---|---|---|---|---|
| A. Perception | P1, sign queries, region, quality and class heads (encoder frozen; features cached) | masked BCE(signs, only where assessable) + BCE(regions) + CE(quality) + CE(class) | train images with silver labels, plus constructed unusable images | Minutes per run on one T4. Three seeds. Also yields the "CNN with templates" baseline: the same heads with a template text generator. |
| B. Language | P1, P2, sign-state embeddings, decoder LoRA; heads kept training at a lower weight | LM loss on answer tokens + 0.5 × stage-A loss | image-grounded QA, yes/no sign questions, unanswerable items with abstention answers | One to two epochs; early stop on validation LM loss (LoRA on small models over-fits within about one epoch; compact notes KQ6). |
| C. Optional | last encoder stage unfrozen at learning rate 1e-5 | as B | as B | Only if stage A sign F1 is below target; recorded as a separate run. |

Every run records the identity hash of: data release, split manifest, base model revisions (full SHAs), configuration, seed, code hash, package versions. No fallback without a named flag that enters the hash.

Ablation pairs share initial weights, data order and seeds: sign tokens on or off; visual tokens on or off; sign loss on or off; class residual on or off; token budget 16, 36, 64; input 224, 320, 448; encoder swaps; decoder 0.6 B versus 360 M; decoder 8-bit versus 4-bit.

**GPU budget (planning estimate, to be replaced by timings from the pilot):** stage A all encoders and seeds about 3 GPU-hours; stage B primary model, three seeds, about 6; ablations (about 14 single-seed runs) about 14; baselines (Qwen3-VL-2B LoRA, SmolVLM-500M LoRA, zero-shot) about 10; label-blind teacher run about 8; grounding controls and evaluation about 6. Total about 47 GPU-hours, under the 60-hour cap.

## 8. Evaluation design (`smartvet/eval/`)

**Systems compared on identical items**
1. Shortcut controls: view-only rule, region-string rule, 4 by 4 and 8 by 8 thumbnail classifier, colour histogram, permuted labels (the control set used by Valerio and Ticona 2026, so numbers are comparable).
2. Classifier with templates: stage-A heads on MobileNetV4-Conv-M and on ConvNeXt-Tiny.
3. General small VLMs: Qwen3-VL-2B zero-shot and LoRA; SmolVLM-500M LoRA.
4. SmartVet-SG: A (sign text), B (visual only), C (full).

**Primary endpoint (prespecified):** paired difference in the veterinarian-rated "correct and grounded" rate between SmartVet-SG C and fine-tuned Qwen3-VL-2B on the gold answer-rating set, with a group-bootstrap 95% interval. Seed policy: the seed with median validation loss is rated; the other seeds appear in a sensitivity table.

**Secondary endpoints**
- Sign-level: per-sign and macro F1 of sign states against the gold checklist; region-visibility F1; teacher silver versus gold agreement.
- Class-level: accuracy, macro F1, balanced accuracy, calibration (Brier score, reliability curve), all per view, per quality level and per source, internal and external, with `invalid` kept as its own outcome.
- Grounding controls on every generative system: real, grey, pixel-shuffled, text-only, different-sign swap from a frozen pair manifest, hard-negative swap; accuracy drop, answer-change rate, visual hallucination rate.
- **Sign-intervention test (specific to this design):** flip one sign state fed to the decoder; measure how often the answer changes to match the flipped state. A decoder that ignores sign tokens scores near zero; a random-sign baseline gives the floor.
- Unsupported-finding rate: findings named in the answer that the gold checklist marks absent or not assessable.
- Abstention: risk-coverage curves; abstention rate on the unanswerable set; false-abstention rate on gold usable images.
- Paired leakage experiment with fixed test IDs (FR-TRN-07).
- Automatic text metrics as secondary only.

**Statistics:** group bootstrap with 2,000 resamples reused across paired comparisons; exact McNemar when discordant pairs are fewer than 25; Holm correction across the prespecified secondary comparisons.

**Scoring rules:** one strict parser; multiple-choice and yes/no questions scored by comparing the log-likelihood of the allowed continuations where the model exposes logits, otherwise by the strict parser.

## 9. Device design (`smartvet/device/`)

| Artifact | Format | Precision |
|---|---|---|
| Perception (encoder, P1, sign queries, heads, P2) | ONNX, one graph with named outputs | FP32 and INT8 static post-training quantisation, calibrated on 300 training images |
| Decoder with merged LoRA | GGUF via the llama.cpp converter | Q8_0 default, Q4_K_M ablation |
| Sign-state embedding table and domain files | `.npy` and JSON | FP16 |

Runtime path: ONNX Runtime for perception; llama.cpp for the decoder. Ablation A needs only a text prompt. For B and C the visual and sign embeddings are passed to llama.cpp through the batch embedding input; this is the one integration that is not yet verified and is the first device spike. If it fails, B and C are measured with the decoder exported to ONNX (inputs_embeds) and the paper says so.

Measurement: one boundary for every system (image bytes in, final text out, fixed 64-token answer cap, greedy decoding), plus the split into preprocess, perception, prefill and decode. Batch 1, five warm-up runs, at least 50 images, cold and warm p50 and p95, peak resident memory, artifact size, tokens per second, failures, device temperature note, cool-down between systems. Devices: Kaggle 4-vCPU, the team's laptop, the Android phone (model, RAM and OS recorded), and the iPhone only if a Mac is available to build the benchmark binary. "Did not load" is a recorded result. Quantised artifacts are re-scored on the frozen test set.

## 10. Code layout and interfaces

```
smartvet_min/
  pyproject.toml
  smartvet/
    config.py          dataclass configs, YAML loading, run-identity hash
    data/
      manifest.py      scan sources → manifest rows (hashes, size, licence)
      hashing.py       sha256, decoded-pixel hash, pHash, dHash (Pillow + numpy only)
      dedup.py         candidate pairs, union-find groups, cross-label quarantine, contact sheets
      views.py         coarse-view labels, class-by-view tables
      splits.py        group-aware stratified split, external split, split manifest hash
      signs.py         sign vocabulary schema, sign-to-region map, state derivation
      unanswerable.py  constructed grey, shuffled, blurred, out-of-scope items
      release.py       versioned curated release, exclusion list, counts
    review/
      manifest.py      blinded review packets (CSV + images)
      store.py         append-only ratings (JSON lines), import of earlier edits
      agreement.py     Cohen kappa, Krippendorff alpha, Gwet AC1
    model/
      encoders.py      registry: name → timm factory, feature map, normalisation
      perception.py    P1, sign queries, heads, sign states
      language.py      decoder wrapper, sign-state embeddings, P2, prompt builder
      gate.py          abstention gate
      domain.py        domain pack load and save
      templates.py     KB template bank, safety validator
    train/
      stages.py        stage A, B, C loops
      runid.py         pinned inputs, no-fallback rule
      checkpoint.py    save, resume, Hub upload
    eval/
      parsing.py       strict parser, label normalisation
      stats.py         group bootstrap, paired bootstrap, McNemar, Holm, risk-coverage
      controls.py      grey, shuffle, text-only, swap, sign intervention
      shortcuts.py     view-only, thumbnail, histogram, permuted-label baselines
      tables.py        table and figure builder with row assertions
    device/
      export.py        ONNX and GGUF export, agreement check
      bench.py         benchmark harness and result schema
  configs/             domains/cattle_lsd_fmd/, experiments/*.yaml
  tests/               pytest, mirrors the package
  notebooks/v2/        thin Kaggle runners: 01_data_release, 02_teacher_blind, 03_stage_a, 04_stage_b, 05_baselines, 06_eval, 07_export
  docs/design/             SRS, this design, plan, future_diseases, reporting checklists
```

Rules: modules under `data`, `review` and `eval` import no deep-learning library, so they run and are tested on the local machine. `model`, `train` and `device` need PyTorch; their unit tests run on CPU with tiny random encoders and a tiny random decoder so they do not download weights.

## 11. Tests that must exist before any Kaggle run

- Parser: negation, two labels, empty, out-of-scope → `invalid`.
- Hashing and grouping: a mirrored, resized and re-encoded copy lands in the same group; cross-label group is quarantined.
- Splits: no group crosses splits; class-by-view table matches a fixture.
- Sign states: region below threshold gives `not_assessable` regardless of the sign logit.
- **Gradient path:** sign loss alone gives a non-zero gradient on P1; LM loss alone gives a non-zero gradient on P1; with `use_visual_tokens=false` the LM loss gives no gradient on P2.
- Run identity: changing split hash, model revision, seed or a fallback flag changes the run ID.
- Review store: two ratings for one item are both kept.
- Statistics: group bootstrap on a fixture with one group returns a "not enough groups" error, not an interval.
- Tables: a missing expected row raises.
- Safety validator: an answer with a dose pattern is rejected; LSD and FMD answers without isolation and reporting text are rejected.

## 12. What is claimed as new, and nearest prior work

The literature search (28 Nov 2026) found no published model that combines a hardware-friendly encoder, a supervised clinical-sign bottleneck with a "not assessable" state, and a small trainable decoder for clinical photographs, in veterinary or human medicine. This is a statement about the sources searched, not a proof of priority. Work that must be cited as closest: PromptMRG (disease-state tokens into a small decoder for chest X-ray reports), Patricio et al. (concept scores into a frozen large LLM for dermatology), MedCBR (concept bottleneck into a reasoning model), FastVLM and MobileVLM (compact encoders and projectors), Valerio and Ticona 2026 (the same three cattle labels with grouped folds, external test and thumbnail controls), MultiGraph-Vet and VetClaw (veterinary multimodal systems). The intended contributions, each tied to an experiment in Section 8:

1. The sign-grounded design with view-aware "not assessable" states and the A / B / C pixel-access ladder.
2. Grounding evidence specific to the design: sign-intervention faithfulness and unsupported-finding rate against a veterinarian's checklist.
3. Device measurements of every rung of the ladder on named hardware.
4. A leakage- and shortcut-controlled benchmark on the same external sets as the strongest prior cattle paper.
5. A domain-pack mechanism demonstrated within cattle, with a catalogue of future diseases.

## 13. Risks

| Risk | Mitigation |
|---|---|
| Silver sign labels from the teacher are noisy | Measure against gold; report; drop signs with silver-gold agreement below a prespecified floor; veterinarian corrects a 100-image validation subset if hours allow. |
| Too few unique FMD images after de-duplication (about 144 to 250) | Report honestly; class-weighted loss; no synthetic images in test; FMD results carry wide intervals. |
| Decoder ignores sign tokens | Mixed reference and predicted sign states in training; intervention test detects it; ablation A is the fallback. |
| A small decoder may be hurt by auxiliary heads (reported for a 1 B decoder in arXiv 2608.19825) | Heads sit on the perception trunk, not on the decoder; sign-loss on or off is an ablation. |
| llama.cpp embedding input does not work as assumed | First device spike; ONNX decoder fallback. |
| View shortcut remains in the training data | "Not assessable" states, within-view reporting, shortcut baselines beside every table; the paper states the limitation. |
| One rater | Stated limitation; store supports a second rater later. |
| iPhone build needs a Mac | iPhone measurement is optional and dropped without one. |

## 14. Left to the builder

File formats inside the manifest, the exact hyperparameters within the ranges above, plotting style (greyscale plus one dark-red accent), the Kaggle notebook cell layout, and the order of ablation runs.

## 15. Decisions made by the designer, to be checked on approval

- Pure-conv MobileNetV4-Conv-M as the primary encoder; ConvNeXt-Tiny kept as the accuracy reference.
- Qwen3-0.6B as the decoder; 8-bit default precision.
- 320 px input and 36 visual tokens as defaults, both ablated.
- Knowledge answers come from templates, not from the generator.
- Silver training labels from a label-blind teacher; gold test labels from the veterinarian.
- The domain-pack experiment is done inside cattle (skin pack, then mouth-and-foot pack).
- Design document kept in `docs/design/` beside the SRS, following the project's existing docs convention.
