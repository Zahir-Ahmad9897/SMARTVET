# smartvet package (SmartVet-SG)

| Module | Fixes |
|---|---|
| data/dedup.py, data/split.py | near-duplicate leakage; group-aware split |
| data/external.py | independent external test (Zenodo 7779246, 11003967, Mendeley w36hpf86j2) |
| eval/shortcut.py | view/region, thumbnail, colour, permuted-label shortcut baselines |
| data/signs.py, configs/cattle/signs.json | silver sign labels with "not assessable" gating |
| model/signs.py | sign bottleneck; sign loss now trains the trunk (nb03 gradient bug fixed) |
| eval/grounding.py | grey / shuffle controls, sign intervention, sign accuracy |
| eval/abstain.py | MSP / energy abstention, thresholds fit on val only, OOD AUROC |
| eval/stats.py | group bootstrap CI, exact McNemar, Holm, risk-coverage |
| device/export.py | ONNX FP32/INT8, agreement check, CPU reference latency |
| review/vet_sheet.py | vet gold-label sheet build and strict reader |

Run everything with `notebooks/v2/06_smartvet_sg_fixes.py` on Kaggle (GPU T4, internet on, secret HF_TOKEN).
Nothing here has been executed yet; no results exist until that notebook runs.
