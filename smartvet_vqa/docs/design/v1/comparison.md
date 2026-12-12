# 🐄 SmartVet: Comparative Analysis & System Verification

> Detailed benchmarks, multi-seed metrics, and verified curves are documented in [Deep Learning Comparative Analysis](Deep_Learning_Comparative_Analysis.md), [Model Training and Evaluation](Models.md), and [Requirements Traceability and Verification](Verification.md).

This document provides a clean comparison between **existing deep learning approaches**, our **deep learning baseline models**, and the **verified system artifacts** up to the current progress stage.

---

## 📸 Section 1: Doctor Review Web UI Screenshots

### 1.1 VQA Verification Checklist (Active Review)
![SmartVet Doctor Review UI](../assets/smartvet_ui_screenshot.jpg)

* **Key Features Displayed:**
  - **Doctor Session:** Active verification session with Dr. Sarir.
  - **Sample Navigation:** Instant browsing across 800 LSD, 745 FMD, and 772 Healthy cattle cases.
  - **VQA Verification Checklist:** 15 structured clinical questions per sample (Diagnosis, Visible Signs, Location, Morphology, Severity, Biosecurity).
  - **Review Actions:** One-click Accept `[A]`, Reject `[R]`, and Next `[+]` workflows.

### 1.2 Clinical Decision & Pan/Zoom Inspection
* **Interactive Triage:** The portal includes real-time lesion inspection, 15 clinical VQA criteria, and instant accept/reject logging.
* Detailed workflow and API documentation: [Doctor Review Portal Documentation](Review_Portal.md).

---

## 📊 Section 2: Deep Learning Model Comparative Analysis (Current Progress)

All deep learning models are evaluated under the clean patient-isolated split across three random seeds (42, 43, 44), compared against prior literature.

### Table 1: Deep Learning Models Comparison (Accuracy, Epochs, Parameters & Latency)

| Model Architecture | Model Family | Parameters (M) | Epochs (Run / Best) | Test Top-1 Accuracy | Test Macro-F1 | GPU Latency p50 (Tesla T4) | CPU Latency p50 (4-vCPU Laptop) | Model Size (FP16) | Clinical Assessment |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **MobileNetV2** (Saqib et al., 2023) | Lightweight CNN | 3.5 M | 50 (fixed) | 91.2% | 0.908 | ~15.0 ms | ~32.0 ms | ~7.0 MB | LSD only; unverified split |
| **3-Model Ensemble** (Ayon et al., 2026) | Heavy Ensemble | >75.0 M | 100 (fixed) | 98.2%* | 0.980* | ~85.0 ms | ~350.0 ms | >150.0 MB | *Inflated by data leakage |
| **EfficientNet-B0 (Our Baseline)** | Scaled CNN | **4.01 M** | 9–17 (Best: 4–12) | 89.7% ± 1.9% | 0.896 ± 0.020 | 9.91 ms | **31.80 ms** 🔋 | **7.7 MB** | Ultra-lightweight edge DL |
| **ResNet-50 (Our Baseline)** | Residual CNN | 23.51 M | 9–20 (Best: 4–16) | 94.0% ± 1.5% | 0.941 ± 0.015 | 7.62 ms | 74.89 ms | 44.8 MB | Strong classical baseline |
| **ConvNeXt-Tiny (Our Top Model)** | Modern CNN | 27.82 M | **7–14 (Best: 2–9)** | **94.8% ± 0.2%** | **0.948 ± 0.002** | **5.99 ms** ⚡ | 76.54 ms | 53.1 MB | **Top accuracy & lowest GPU latency** |

*Raw data source: [docs/data/table_A_baselines_clean.csv](file:///d:/Research/FYP/smartvet_min/docs/data/table_A_baselines_clean.csv), [docs/data/table_D_latency.csv](file:///d:/Research/FYP/smartvet_min/docs/data/table_D_latency.csv), and [docs/data/runs_cnn.jsonl](file:///d:/Research/FYP/smartvet_min/docs/data/runs_cnn.jsonl)*

---

### Table 1.1: Detailed CPU vs. GPU Latency Benchmark (Per-Inference)

| Deep Learning Architecture | GPU Latency (Tesla T4 p50) | CPU Latency (4 vCPU Laptop p50) | GPU vs CPU Speedup | Fits Rural SRS Target (≤ 30s CPU)? |
|---|:---:|:---:|:---:|:---:|
| **ConvNeXt-Tiny (Top Model)** | **5.99 ms** ⚡ | 76.54 ms | 12.8× | ✅ **Yes (<0.08s Real-time)** |
| **ResNet-50** | 7.62 ms | 74.89 ms | 9.8× | ✅ Yes (<0.08s Real-time) |
| **EfficientNet-B0** | 9.91 ms | **31.80 ms** 🔋 | 3.2× | ✅ **Yes (<0.04s Ultra-fast)** |

> **Key Takeaway for Rural Deployment:**
> Even without any GPU hardware, **all deep learning models execute in under 80 milliseconds on a standard CPU**, outperforming the SRS limit ($\le 30$ seconds) by over $350\times$.

---

## 🛡️ Section 3: Data Leakage Comparative Analysis

### Table 2: Clean vs. Leaky Split Impact (Empirical Proof)

| Split Scheme | Test Accuracy | Test Macro-F1 | Leak Rate (%) | Acc on Leaked Images | Artificial Gain |
|---|:---:|:---:|:---:|:---:|:---:|
| **Clean Split ($S_{\text{Clean}}$)** | **89.7% ± 1.9%** | **0.896 ± 0.020** | **0.0%** | N/A | Honest Benchmark |
| **Leaky Split ($S_{\text{Leak}}$)** | **95.8% ± 1.3%** | **0.959 ± 0.013** | **32.59%** | **98.6% ± 1.1%** | **+6.1 percentage points** |

> **Key Takeaway:** Naive random splitting leaks duplicate animal images between train and test sets, artificially inflating test scores by +6.1%. Leaked images score 98.6%, proving prior literature memorized animal hide patterns instead of disease pathology.

---

## 🛡️ Section 4: Existing Solutions vs. SmartVet Feature Matrix

### Table 3: Qualitative Feature Comparison

| Capability / Benchmark Standard | Saqib et al. (2023) | Ayon et al. (2026) | SmartVet Current Progress |
|---|:---:|:---:|:---:|
| **Dual Disease Detection (LSD & FMD)** | ❌ (LSD only) | ✅ | ✅ |
| **Data Leakage Audited (pHash Isolated)**| ❌ (Naive random split) | ❌ (Naive random split) | ✅ (**Zero Leakage**) |
| **Multi-Seed Statistical Verification** | ❌ (Single seed) | ❌ (Single seed) | ✅ (**3 Seeds Evaluated**) |
| **Local Edge Execution (<0.1s CPU)** | ✅ | ❌ | ✅ (**31.8 – 76.5 ms**) |
| **Interactive Doctor Verification UI** | ❌ | ❌ | ✅ (**Dr. Sarir Certified Platform**) |
| **WOAH & FAO Guideline Alignment** | ❌ | ❌ | ✅ (**Curated Clinical VQA**) |

---

## 📈 Section 5: Experimental Graphs & Confusion Matrices

### 5.1 Training Curves & Convergence
![ConvNeXt-Tiny Training Curves](../assets/convnext_training_curves_seed42.png)
*Figure 1: Training loss, validation loss, and Macro-F1 convergence for ConvNeXt-Tiny across epochs.*

### 5.2 Confusion Matrix (Clean Test Set, N=224)
![ConvNeXt-Tiny Test Confusion Matrix](../assets/convnext_confusion_matrix_seed42.png)
*Figure 2: Clean split test set confusion matrix for ConvNeXt-Tiny: 75/76 LSD, 73/74 FMD, 65/74 Healthy (0/150 cross-disease errors).*

### 5.3 Deep Learning Latency vs. Accuracy Tradeoff
![Accuracy vs Latency Tradeoff across Deep Learning Models](../assets/cnn_accuracy_vs_latency.png)
*Figure 3: Pareto curve of Top-1 Accuracy vs. GPU/CPU Latency across deep learning models.*

### 5.4 Feature Localization (Grad-CAM)
![Grad-CAM Visual Explanations](../assets/gradcam_best_cnn.png)
*Figure 4: Grad-CAM attributions confirming focus on circumscribed skin nodules and oral mucosal ulcerations.*

---

*Verified benchmark documentation created by Zahir Ahmad & Mehran Ullah for the Final Year Project, UET Mardan.*
