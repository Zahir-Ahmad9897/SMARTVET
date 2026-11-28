# SmartVet model training and evaluation

The implemented experiments measure image-based three-class diagnosis. SmartVet-VL combines a compact vision encoder and a Qwen decoder. The full product needs separate evidence for free-form answers, veterinary safety, multilingual output and local edge serving.

## Experiment order

| Notebook | Inputs | What it measures or writes |
| --- | --- | --- |
| [01 CNN baselines and leakage](../notebooks/01_cnn_baselines_and_leakage.ipynb) | Hosted images, labels and official split | ResNet-50, EfficientNet-B0 and ConvNeXt-Tiny on the clean split. It constructs a deliberately leaky comparison with matching split sizes, measures duplicate leakage and adds latency and Grad-CAM analysis. It writes split manifests, run records, predictions, weights and summary tables. |
| [02 VLM edge comparison](../notebooks/02_vlm_edge_comparison.ipynb) | Hosted images, labels and Notebook 01 splits when available | Compares SmolVLM-500M, LLaVA-OneVision-0.5B and Qwen3-VL-2B zero-shot and with LoRA. It tests FP16, INT8 and NF4, and specifies a leakage comparison for SmolVLM. |
| [03 SmartVet-VL](../notebooks/03_smartvet_vl_novel.ipynb) | Hosted images, Notebook 01 clean split and candidate CNN weights | Compares ConvNeXt-Tiny, EfficientNet-B0, a SigLIP control and an auxiliary-loss ablation. It evaluates decoder and auxiliary predictions and compares decoder precisions. Notebook 02 results are optional for the combined table. |

Notebooks 02 and 03 are generated from the Python parts in [notebooks/build](../notebooks/build). Edit the source parts and rebuild with `python notebooks/build/build_nb02.py` or `python notebooks/build/build_nb03.py` from the workspace root. These builders write the notebook files.

## Implemented SmartVet-VL design

```mermaid
flowchart LR
    Photo["224 by 224 image"] --> Encoder["Frozen CNN or SigLIP control"]
    Encoder --> Grid["7 by 7 spatial feature grid"]
    Grid --> Projector["Two-layer MLP projector"]
    Projector --> Decoder["Qwen3 0.6B"]
    Prompt["Fixed diagnosis prompt"] --> Decoder
    Decoder --> Class["Generated label"]
    Grid --> Pool["Average pooled image features"]
    Pool --> Aux["Auxiliary classifier"]
```

The 49 visual embeddings enter the decoder at the image position in the chat prompt. Stage 1 trains the projector and the auxiliary head where enabled. Stage 2 adds LoRA on the decoder while the encoder stays frozen. The prompt asks for a single label. The ablation disables the auxiliary loss. These experiments differ from the earlier Qwen3-VL-2B hybrid and Lite designs documented in the [historical plan](SmartVet_SVLM_Architecture_and_Comparative_Analysis.md).

## Reproducing experiments

Use a CUDA-enabled Kaggle environment with internet and `HF_TOKEN` configured. Run Notebook 01 first. For Notebooks 02 and 03, start with `SMARTVET_QUICK=1` or enable `QUICK_MODE` in the configuration. Keep quick-run results separate from full results. Confirm that the downstream notebooks load the intended split and that Notebook 03 loads the trained CNN checkpoint for each CNN variant. Code paths can fall back to the official split and ImageNet initialization.

If Notebook 03 stops at the `HF_TOKEN` check, enable secret access for the notebook and confirm the credential has access to the private inputs. If a CNN fails on an input-size assertion, compare the transforms against the selected encoder’s input configuration. Pin the dataset revision, split manifest, notebook revision, hardware and precision for each experiment. The notebooks load their dataset from the hub. A run based on the local corrected cache needs an explicit versioned data path or a matched hosted revision.

## Results available in the workspace

The clean-split experimental results across all three notebooks are downloaded and archived in [`docs/data/`](data/) and visual curves in [`assets/`](../assets/).

### Clean CNN Baselines (Notebook 01, 3 Seeds)

| Model | Epochs Run (Best Epoch) | Test accuracy | Test macro-F1 | GPU Latency (p50) | CPU Latency (p50) | Parameters | Model Size (FP16) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **ConvNeXt-Tiny** | **7–14 (Best: 2–9)** | **0.948 ± 0.002** | **0.948 ± 0.002** | **5.99 ms** | 76.54 ms | 27.82 M | 53.1 MB |
| **ResNet-50** | 9–20 (Best: 4–16) | 0.940 ± 0.015 | 0.941 ± 0.015 | 7.62 ms | 74.89 ms | 23.51 M | 44.8 MB |
| **EfficientNet-B0** | 9–17 (Best: 4–12) | 0.897 ± 0.019 | 0.896 ± 0.020 | 9.91 ms | **31.80 ms** | **4.01 M** | **7.7 MB** |

*Data sources:*
- Baseline metrics: [`docs/data/table_A_baselines_clean.csv`](data/table_A_baselines_clean.csv)
- Latency benchmarks: [`docs/data/table_D_latency.csv`](data/table_D_latency.csv)
- Data leakage audit: [`docs/data/table_B_leakage.csv`](data/table_B_leakage.csv) (clean: 89.7% vs leaky: 95.8%, +6.1% inflation)
- Anatomical view accuracy: [`docs/data/table_C_view_accuracy.csv`](data/table_C_view_accuracy.csv)
- VLM edge comparison: [`docs/data/table_H_cnn_vs_vlm.csv`](data/table_H_cnn_vs_vlm.csv)
- SmartVet multimodal comparison: [`docs/data/table_L_final_comparison.csv`](data/table_L_final_comparison.csv)

### Comprehensive Technical Report & Curves

For full per-class precision/recall, confusion matrices, training curves, Grad-CAM visual explanations, and latency Pareto curves, see:
- 📄 [Deep Learning Comparative Analysis](Deep_Learning_Comparative_Analysis.md)
- 📊 [Comparison Matrix](comparison.md)
- 📈 Visual curves:
  - ConvNeXt-Tiny: [Training Curves](../assets/convnext_training_curves_seed42.png) | [Confusion Matrix](../assets/convnext_confusion_matrix_seed42.png)
  - ResNet-50: [Training Curves](../assets/resnet50_training_curves_seed42.png) | [Confusion Matrix](../assets/resnet50_confusion_matrix_seed42.png)
  - EfficientNet-B0: [Training Curves](../assets/efficientnet_training_curves_seed42.png) | [Confusion Matrix](../assets/efficientnet_confusion_matrix_seed42.png)
  - Latency Tradeoff: [CNN vs VLM Tradeoff](../assets/cnn_vs_vlm_accuracy_latency.png) | [Grad-CAM Localization](../assets/gradcam_best_cnn.png)
