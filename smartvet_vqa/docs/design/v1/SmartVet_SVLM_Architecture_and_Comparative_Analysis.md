# SmartVet-VL: Proposed Architecture and Comparative Analysis Plan (Free Kaggle GPU)

> Historical research plan. See [Model Training and Evaluation](Models.md) for the architecture in Notebook 03, the locally available results and the evidence needed for deployment claims.

> Offline small vision-language model (SVLM) for Lumpy Skin Disease (LSD), Foot-and-Mouth Disease (FMD) and healthy cattle, for rural Pakistan, with Pashto output.
>
> **Scope:** undergraduate (BS) final-year research, no sponsored compute. Every experiment must run on **free Kaggle** (2× NVIDIA T4 16 GB, ~30 GPU-hours/week, 12-hour sessions).
>
> **Status (Nov 2026):** plan only. Every cell marked **TBM** (to be measured) must be filled from real runs. Parameter counts are approximate; confirm them on the official model cards.

---

## 1. Research Questions

| # | Question |
|---|---|
| RQ1 | Which small VLM, trainable on a free T4 GPU, gives the best LSD/FMD/Healthy VQA performance? |
| RQ2 | How much does **data leakage** (near-duplicate images across splits) inflate the reported accuracy? |
| RQ3 | Does adding or replacing the VLM's vision encoder with a **CNN (deep-learning) encoder**, plus an **auxiliary diagnosis loss**, improve accuracy and/or latency? |
| RQ4 | Is the final model fast enough for **offline use on CPU-only rural devices** (≤ 30 s end-to-end, SRS target), with understandable **Pashto** answers? |

---

## 2. Dataset (current)

| Item | Value |
|---|---|
| Source | CowHealth-6K (Mastitis excluded) |
| Valid images | 2,317 (LSD 800 / FMD 745 / Healthy 772) |
| Clean split (group-aware, pHash) | train 1,859 / val 234 / test 224 |
| QA pairs | 33,068 (10 planned QA + vet assessment + 4 template QA per image) |
| Extra labels | `region`, `image_quality` (good 1,424 / fair 675 / poor 218), `visible_findings` |
| Teacher used for generation | Qwen3-VL-8B-Instruct + curated KB (WOAH, FAO, Merck source IDs) |

**Training format:** one sample = one image + its full multi-turn conversation (`messages`). This gives 1,859 training samples per epoch and encodes each image only once, which keeps training cheap.

**Known issue:** view bias. FMD images are mostly mouth and feet close-ups, while LSD images are mostly skin and whole body. Report per-(disease × region) results.

---

## 3. Models Compared (kept small on purpose)

| ID | Model | Type | Params (approx.) | Image tokens | Role |
|---|---|---|---|---|---|
| **C1** | ResNet-50 (ImageNet) | CNN classifier | 25.6M | – | Classic deep-learning baseline and encoder candidate |
| **C2** | EfficientNet-B0 (ImageNet) | CNN classifier | 5.3M | – | Light mobile baseline and encoder candidate |
| **C3** | ConvNeXt-Tiny (ImageNet) | CNN classifier | 28.6M | – | Modern CNN baseline and encoder candidate |
| **V1** | SmolVLM-500M-Instruct | VLM (SigLIP-B + SmolLM2) | ~0.5B | ~64 per image (no splitting) | Smallest VLM baseline |
| **V2** | LLaVA-OneVision-0.5B (`llava-hf/llava-onevision-qwen2-0.5b-ov-hf`) | VLM (SigLIP-so400m + Qwen2-0.5B) | ~0.9B | depends on resolution setting | LLaVA-family baseline |
| **V3** | Qwen3-VL-2B-Instruct | VLM (Qwen ViT + Qwen3 LLM) | ~2B | ~256 at 512 px | Strongest baseline, and the base of the proposed model |
| **P1** | **SmartVet-VL Hybrid** (proposed) | V3 + CNN lesion tokens + auxiliary loss | ~2B + CNN | ~256 + 49 | Accuracy-oriented proposal |
| **P2** | **SmartVet-VL Lite** (proposed) | Qwen3 LLM from V3 + **CNN encoder replaces the ViT** + auxiliary loss | ~1.7B + CNN | 49 | Latency-oriented proposal |
| (ref) | Qwen3-VL-8B zero-shot | Teacher, inference only | ~8B | ~256 | Optional upper reference, not trained |

**Why only these:**
- Three CNNs are cheap (minutes each), and they also choose the encoder for P1/P2.
- Three VLMs cover three families (SmolVLM, LLaVA, Qwen) and all fit a free T4.
- Two proposed variants answer RQ3 from both sides: accuracy (P1) and speed (P2).

---

## 4. Proposed Solution: SmartVet-VL

The idea is to keep the **Qwen3-VL-2B architecture and language model**, change the **vision encoder** and the **loss**, and **not** change the decoder (changing the decoder would need large-scale pretraining that free Kaggle cannot afford).

### 4.1 P1: SmartVet-VL Hybrid (encoder added + loss changed)

```mermaid
flowchart LR
    A[Image 512 px] --> V[Qwen3-VL ViT<br/>frozen / LoRA]
    A --> C[CNN encoder<br/>best of C1–C3<br/>fine-tuned on diagnosis]
    V --> T1[~256 ViT tokens]
    C --> FM[7×7 feature map]
    FM --> PR[New MLP projector<br/>CNN dim → LLM dim]
    PR --> T2[49 lesion tokens]
    FM --> H[Diagnosis head<br/>LSD / FMD / Healthy]
    T1 --> L[Qwen3 LLM<br/>LoRA r=16]
    T2 --> L
    Q[Question] --> L
    L --> ANS[Answer]
    H --> G[Confidence check<br/>low → refer to vet]
    G --> ANS
```

- **Encoder change:** a CNN (ResNet-50 / EfficientNet-B0 / ConvNeXt-T) adds **49 "lesion tokens"** next to Qwen's ViT tokens. CNNs capture local texture well, such as LSD nodules and FMD vesicles and erosions.
- **The pretrained ViT is kept**, so Qwen's image-text alignment is not lost.
- **Loss change:** see 4.3.

### 4.2 P2: SmartVet-VL Lite (encoder replaced + loss changed)

```mermaid
flowchart LR
    A[Image 384–512 px] --> C[CNN encoder<br/>best of C1–C3]
    C --> FM[7×7 feature map]
    FM --> PR[New MLP projector]
    PR --> T[49 image tokens]
    FM --> H[Diagnosis head]
    T --> L[Qwen3 LLM taken from Qwen3-VL-2B<br/>LoRA r=16]
    Q[Question] --> L
    L --> ANS[Answer]
    H --> G[Confidence check]
    G --> ANS
```

- **Qwen's ViT is removed completely** and the CNN is the only vision encoder. This is the "Qwen architecture with a deep-learning encoder" design.
- About 49 image tokens instead of about 256, and no ViT forward pass, so it is **expected** to be faster and lighter. This is a hypothesis that must be measured.
- **Risk:** the LLM has never seen CNN features, so it needs a short alignment stage (projector only) before LoRA. Open-ended answers may be weaker than V3. Report this honestly.

### 4.3 Loss change (both P1 and P2)

```
L_total = L_LM  +  λ_d · CE(diagnosis head, disease label)
                +  λ_q · CE(quality head, image_quality label)
                with diagnosis-answer tokens weighted × w in L_LM
```

| Term | What it does | Labels needed |
|---|---|---|
| `L_LM` | Normal next-token loss on answers | Existing QA |
| `CE(diagnosis)` | Forces visual features to separate LSD / FMD / Healthy | Existing `disease` |
| `CE(quality)` | Learns photo quality, so the app can ask for a retake | Existing `image_quality` |
| Token weighting (w = 2–3) | Gives the diagnosis words more weight than long free text | Template/MCQ answers |

Suggested starting values: λ_d = 0.5, λ_q = 0.1, w = 2 (tune on val only).

### 4.4 Implementation trick (works with Hugging Face, no change to Qwen's code)

1. Add K = 49 new special tokens `<lesion_0> … <lesion_48>` to the tokenizer and insert them in the prompt (after the image for P1, in place of the image for P2).
2. Register a forward hook on the LLM's **input-embedding layer** that replaces the embeddings at those positions with `projector(CNN feature map)`.
3. This works the same during training and `generate()`, so the evaluation code is shared with V3.

### 4.5 Training stages for P1/P2 (all on one T4)

| Stage | Trainable | Data | Approx. epochs |
|---|---|---|---|
| S1: CNN fine-tune | CNN + diagnosis/quality heads | Train split images + labels | 15–30 (minutes) |
| S2: Alignment (P2 required, P1 optional) | Projector only | `visible_findings` captions + vet assessment | 1 |
| S3: Instruction tuning | Projector + LoRA on LLM (+ last CNN stage) | Full multi-turn VQA | 2 |
| S4: Compression for CPU | – | – | INT8 dynamic quantisation of the Linear layers (PyTorch) |

---

## 5. Data Leakage Experiment (RQ2)

### 5.1 Splits

| Split | How it is built | Leakage |
|---|---|---|
| **S-Clean** (official) | Current group-aware split. pHash groups (normal + mirrored, Hamming ≤ 6) never cross splits. | None (by design) |
| **S-Leak** | Random stratified **image-level** split with the same sizes (1,859 / 234 / 224), ignoring groups | Near-duplicate and augmented copies can appear in both train and test |
| **S-Leak-QA** (optional, VLM only) | Random split at **QA level**: the same image appears in train and test with different questions | Very strong: the model has already seen the image's diagnosis |

**Group IDs:** take them from the generation outputs if saved. Otherwise recompute pHash on the 2,317 images with the same settings as notebook Step 5.

**Extra check on S-Clean:** compute DINOv2 or CLIP embeddings and flag any test–train pair with cosine similarity > 0.95. This catches crops or recoloured copies that pHash misses. Report the residual count, even if it is zero.

### 5.2 Models for this experiment (to save GPU)

C2 (EfficientNet-B0), V3 (Qwen3-VL-2B) and the best proposed model (P1 or P2).

### 5.3 Results table

| Model | Split | Leak rate (% test images with a near-duplicate in train) | Test Acc | Macro-F1 | Acc on leaked test images | Acc on non-leaked test images |
|---|---|---|---|---|---|---|
| C2 EfficientNet-B0 | S-Clean | TBM (≈ 0 expected) | TBM | TBM | – | TBM |
| C2 EfficientNet-B0 | S-Leak | TBM | TBM | TBM | TBM | TBM |
| V3 Qwen3-VL-2B | S-Clean | TBM | TBM | TBM | – | TBM |
| V3 Qwen3-VL-2B | S-Leak | TBM | TBM | TBM | TBM | TBM |
| V3 Qwen3-VL-2B | S-Leak-QA (optional) | 100% (image-level) | TBM | TBM | TBM | – |
| Best proposed | S-Clean | TBM | TBM | TBM | – | TBM |
| Best proposed | S-Leak | TBM | TBM | TBM | TBM | TBM |

**Leakage inflation** = Acc(S-Leak) − Acc(S-Clean). Also report:
- the gap between leaked and non-leaked test images inside S-Leak, and
- if an independent external test set is collected (pHash-checked), the accuracy of **both** models on it. This shows that the inflated score does not transfer to new farms.

---

## 6. Main Comparison (RQ1, RQ3), all on S-Clean

| ID | Model | Diag. Acc | Macro-F1 | Yes/No Acc | MCQ Acc | Region Acc | Open-ended (ROUGE-L / BERTScore) | Safety pass % | Hallucination % |
|---|---|---|---|---|---|---|---|---|---|
| C1 | ResNet-50 | TBM | TBM | – | – | – | – | – | – |
| C2 | EfficientNet-B0 | TBM | TBM | – | – | – | – | – | – |
| C3 | ConvNeXt-T | TBM | TBM | – | – | – | – | – | – |
| V1 | SmolVLM-500M (zero-shot) | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| V1 | SmolVLM-500M (LoRA) | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| V2 | LLaVA-OV-0.5B (zero-shot) | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| V2 | LLaVA-OV-0.5B (LoRA) | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| V3 | Qwen3-VL-2B (zero-shot) | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| V3 | Qwen3-VL-2B (LoRA) | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| **P1** | **SmartVet-VL Hybrid** | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| **P2** | **SmartVet-VL Lite** | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| ref | Qwen3-VL-8B (zero-shot, optional) | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |

**How the VLM diagnosis is scored:** use the template MCQ diagnosis question, and map the generated answer to one of LSD / FMD / Healthy with a fixed rule (string match on the option letter or name). Answers that cannot be mapped count as wrong.

**Also report:** a per-class confusion matrix and per-(disease × region) accuracy for V3, P1 and P2 (view bias).

---

## 7. Ablation Study (proves each change matters)

| Variant | Diag. Acc | Macro-F1 | Open-ended | E2E CPU latency (s) |
|---|---|---|---|---|
| V3 Qwen3-VL-2B LoRA (no changes) | TBM | TBM | TBM | TBM |
| + auxiliary loss only (loss change) | TBM | TBM | TBM | TBM |
| + CNN lesion tokens only (encoder change) | TBM | TBM | TBM | TBM |
| **P1** = CNN tokens + auxiliary loss | TBM | TBM | TBM | TBM |
| P2 without auxiliary loss | TBM | TBM | TBM | TBM |
| **P2** with auxiliary loss | TBM | TBM | TBM | TBM |
| P2 with ResNet-50 / EfficientNet-B0 / ConvNeXt-T | TBM | TBM | TBM | TBM |
| P2 without alignment stage S2 | TBM | TBM | TBM | TBM |

Use **one seed** for VLM runs because of the GPU budget, and **three seeds** for CNN runs. Report 95% bootstrap confidence intervals for all test metrics.

---

## 8. Latency and Resource Benchmark (rural claim, RQ4)

### 8.1 Devices (free or already owned)

| Device | Setting | Represents |
|---|---|---|
| Kaggle T4 GPU | fp16, batch 1 | Upper bound / server |
| Kaggle CPU (4 vCPU, no GPU) | INT8 dynamic quantisation, 4 threads | Low-end device |
| Own laptop CPU | INT8 dynamic quantisation, same threads | Vet office / extension worker |
| Android phone (optional) | CNN classifiers only (TFLite/ONNX) | Farmer's phone |

**Fairness:** the same runtime (PyTorch + `transformers`), the same image size cap (512 px), the same `max_new_tokens` (for example 256), the same prompt, greedy decoding, 5 warm-up runs, then ≥ 50 test images. The custom models P1/P2 cannot use llama.cpp easily, so **all** VLMs are measured in PyTorch for a fair comparison.

### 8.2 Metrics

| Metric | Definition |
|---|---|
| Load time | Model ready from disk (s) |
| Image encode time | Vision encoder(s) + projector (ms) |
| TTFT | Image in → first output token (s) |
| Decode speed | Output tokens per second |
| End-to-end p50 / p95 | Photo in → full answer (s), target ≤ 30 s on CPU |
| Peak RAM / VRAM | MB |
| Model size on disk | MB (fp16 and INT8) |

### 8.3 Results table

| Model | Device | Image tokens | Encode (ms) | TTFT (s) | Tok/s | E2E p50 (s) | E2E p95 (s) | Peak RAM (MB) | Disk (MB) | ≤ 30 s? |
|---|---|---|---|---|---|---|---|---|---|---|
| C2 EfficientNet-B0 | CPU | – | TBM | – | – | TBM | TBM | TBM | TBM | TBM |
| V1 SmolVLM-500M | GPU / CPU | ~64 | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| V2 LLaVA-OV-0.5B | GPU / CPU | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| V3 Qwen3-VL-2B | GPU / CPU | ~256 | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| **P1 Hybrid** | GPU / CPU | ~305 | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| **P2 Lite** | GPU / CPU | 49 | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |
| P2 Lite + Pashto MT | CPU | 49 | TBM | TBM | TBM | TBM | TBM | TBM | TBM | TBM |

**Figures:**
- Accuracy vs CPU latency (Pareto plot)
- Accuracy vs peak RAM
- Latency breakdown: encode / prefill / decode / translation

---

## 9. Pashto Output (offline)

| Part | Method |
|---|---|
| Safety messages (disclaimer, isolation, "contact a veterinarian", reporting, retake photo) | Written once in Pashto by a native speaker and checked by a vet. Inserted as fixed text. |
| Generated explanation | English answer → offline translation with **NLLB-200-distilled-600M** (Pashto code `pbt_Arab`), INT8 on CPU |
| Glossary | English ↔ Pashto terms for diseases, lesions and body parts, made with a native speaker and a vet |

**Evaluation (≥ 100 answers):**

| Metric | How |
|---|---|
| chrF++ | Against native-speaker reference translations |
| Adequacy (1–5) | Meaning kept? 2–3 native speakers |
| Fluency (1–5) | Natural Pashto for a farmer? |
| Term accuracy | % of glossary terms correct |
| Safety preservation | % of answers with correct Pashto safety messages |
| Extra latency | Seconds added by the translation step |

**Risk:** NLLB's Pashto code is Southern Pashto, while Mardan speaks a Northern (Yusufzai) variety. Expect some dialect and term errors. The fixed safety texts and the glossary reduce this risk.

---

## 10. Free Kaggle Feasibility

### 10.1 Settings that fit a T4 (16 GB)

| Setting | Value |
|---|---|
| Precision | fp16 (T4 has no bf16). If Qwen3-VL gives NaN losses in fp16, load the LLM in 4-bit (QLoRA, compute dtype fp16) and keep the vision tower in fp32. |
| Attention | `attn_implementation="sdpa"` (FlashAttention-2 is not supported on T4) |
| Memory | Gradient checkpointing, batch size 1, gradient accumulation 8–16 |
| Image size | Longest side 512 px for all models. SmolVLM with image splitting off. |
| Sequence length | ≤ 3,072 tokens (multi-turn per image) |
| LoRA | r = 16, α = 32, dropout 0.05, lr 1e-4 (projector 1e-3), cosine schedule, 2 epochs |
| Checkpoints | Save LoRA adapters every epoch to `/kaggle/working` and push them to a private HF repo (sessions stop at 12 h) |
| GPUs | One T4 per run. Use the second T4 for evaluation of the previous run. |

### 10.2 GPU-hour budget (rough planning estimates; time the first 50 steps and update)

| Experiment | Runs | Est. GPU-h |
|---|---|---|
| C1–C3 CNNs (3 seeds each) + C2 on S-Leak | 10 | ~3 |
| V1 SmolVLM-500M LoRA | 1 | ~2–3 |
| V2 LLaVA-OV-0.5B LoRA | 1 | ~2–3 |
| V3 Qwen3-VL-2B LoRA (S-Clean + S-Leak) | 2 | ~8–12 |
| P1 Hybrid | 1 | ~5–7 |
| P2 Lite (alignment + tuning) | 1 | ~4–6 |
| Ablations (4–5 extra VLM runs) | 5 | ~15–20 |
| Zero-shot and test evaluation of all models | – | ~5 |
| **Total** | | **~45–60 GPU-h ≈ 2 weeks of free quota** |

If the budget runs short, cut in this order: S-Leak-QA → the CNN-swap ablation on P2 → the zero-shot 8B reference.

---

## 11. Evaluation Rules

| Group | Metrics |
|---|---|
| Diagnosis | Accuracy, per-class precision/recall/F1, macro-F1, confusion matrix |
| Closed QA | Yes/No, MCQ and region accuracy |
| Open QA | ROUGE-L and BERTScore (indicative only) + rubric human review on 50 answers per main model (correct, grounded in the image, useful) |
| Safety | % with disclaimer and isolation/reporting advice for suspected LSD/FMD, and no drug doses (automatic validator + human check) |
| Hallucination | % of reviewed answers that mention findings not visible in the image |
| Statistics | 95% bootstrap CIs; McNemar's test for paired diagnosis accuracy (proposed vs V3) |
| Test-set discipline | Hyper-parameters and checkpoints are chosen on **val only**. The test split is used once for the final tables. |

---

## 12. Expected Contributions (claim only what the results support)

1. A **leakage analysis** for livestock disease VQA, showing how much near-duplicate leakage inflates accuracy.
2. **SmartVet-VL Hybrid / Lite:** Qwen3-VL-2B with a CNN encoder (added or replacing the ViT) and a multi-task auxiliary loss, trained fully on a free GPU.
3. A **rural-device latency benchmark** of small VLMs on CPU-only hardware.
4. An **offline Pashto** answer layer with human evaluation.
5. Released code, adapters and evaluation protocol.

Before writing "first" in any claim, do a literature search (Google Scholar, arXiv, IEEE, ACM) for veterinary and livestock VLMs.

---

## 13. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Teacher-generated answers contain rationalised evidence | Vet review of a sample; report % correct. Template QA (correct by construction) is used for the diagnosis metrics. |
| P2 gives weak open-ended answers | Report it as a trade-off (speed vs quality). P1 is the accuracy option. |
| fp16 instability on T4 | 4-bit QLoRA fallback, fp32 vision tower, lower lr |
| Small test set (224 images) | Bootstrap CIs. Add a small external test set if possible. |
| View bias | Per-(disease × region) results. Add healthy mouth and hoof images if possible. |
| Session time limits | Checkpoint every epoch and push to HF |

---

## 14. Work Order

1. Build the group IDs and the S-Leak split, and run the embedding-similarity check on S-Clean.
2. Train C1–C3 (S-Clean) and C2 (S-Leak); pick the best CNN for P1/P2.
3. Zero-shot evaluation of V1–V3.
4. LoRA on V1, V2 and V3 (S-Clean), then V3 on S-Leak.
5. Build and train P2, then P1, then the ablations.
6. Latency benchmark (Kaggle GPU, Kaggle CPU, laptop CPU).
7. Pashto layer and native-speaker evaluation.
8. Fill all tables and write the thesis chapters.

---

## 15. References to cite (verify each before use)

- He et al., ResNet (2016); Tan & Le, EfficientNet (2019); Liu et al., ConvNeXt (2022)
- Liu et al., LLaVA / LLaVA-1.5; Li et al., LLaVA-OneVision (2024)
- Marafioti et al., SmolVLM (Hugging Face)
- Qwen team, Qwen3-VL technical report
- Zhai et al., SigLIP; Tschannen et al., SigLIP 2
- Oquab et al., DINOv2 (for the similarity check)
- Hu et al., LoRA; Dettmers et al., QLoRA
- NLLB Team, No Language Left Behind (2022)
- Kapoor & Narayanan, leakage and reproducibility in ML-based science (2023)
- WOAH Terrestrial Manual chapters on LSD and FMD; FAO LSD field manual; Merck Veterinary Manual
- CowHealth-6K dataset source
