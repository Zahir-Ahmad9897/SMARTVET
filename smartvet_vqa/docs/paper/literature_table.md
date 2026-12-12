# Literature table: image classifiers for FMD and LSD in cattle

Searched on 2026-12-08 (PKT). Databases: Europe PMC, web search, arXiv, publisher pages. Search words: lumpy skin disease / foot-and-mouth disease + cattle + deep learning / CNN / image classification / transfer learning.
Included: papers that train an image classifier on cattle photos with an FMD or LSD class. Left out: theses, papers seen only as a title, general animal-disease sets.

"Checked from" says how far each row was verified. "not stated" can mean that a keyword search of the full text found nothing; read the paper before quoting a row in the manuscript.

| # | Paper | Classes | Data | Split | Copies removed before split | Augmented before split | External test | Shortcut or saliency check | Best accuracy reported | Checked from |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Valerio and Ticona 2026, Vet. Sci. 13(9):962, 10.3390/vetsci13090962 | FMD, LSD, healthy | Kaggle "Cattle Diseases Datasets", 3,244 cut to 1,277 | Grouped stratified 5-fold, 5 seeds | Yes (exact + perceptual hash, checked by eye) | No | Yes (2 Zenodo sets, 985 images) | Yes (colour statistics, 4/8/16 px thumbnails, saliency with sanity checks) | Balanced accuracy 0.913 dev, 0.906 external | full text |
| 2 | Ayon 2026, arXiv 2601.12889 | 6 (FMD foot/mouth, LSD skin, healthy x3) | 10,516 images, 1,500 synthetic | Not stated | Exact only (SHA-256) | Unclear | No | No | 98.2% | full text |
| 3 | Senussi 2026 (ConvNeXtLSD), Sci. Rep. 16:26662, 10.1038/s41598-026-66229-2 | 5 incl. foot and mouth classes | Roboflow set, 8,014 | Fixed 88/6/6 + stratified 5-fold | Not stated | No | No | Grad-CAM, qualitative | 98.29% fixed split; 88.31% in 5-fold | full text |
| 4 | Senussi 2026 (LANet), Vet. Sci. 13(11):1208, 10.3390/vetsci13111208 | 5 | Roboflow set v11, 8,012 | Fixed split + 5-fold | No (stated by the authors) | No | No | Attention overlay | 98.93% fixed split; 88.44% in 5-fold | full text |
| 5 | Rao 2026, AI 7(4):137, 10.3390/ai7040137 | LSD binary; FMD 4 classes | about 1,600 LSD; 840 FMD | 80/20, "by animal" (no detail) | Not stated | Not stated | No | No | FMD 99.84% (ensemble); LSD 98.36% | full text |
| 6 | Senthilkumar 2024, Vet. Sci. 11(10):510, 10.3390/vetsci11100510 | LSD, healthy (+ other disease) | Mendeley 1,024; second set 2,223 (pre-augmented) | Random 90/10, no test set | Not stated | Yes (one set) | No | No | 96.39% | full text |
| 7 | Saqib 2024, PLoS ONE, 10.1371/journal.pone.0302862 | LSD, healthy | 793 | Fixed counts | Not stated | Not stated | No | No | 95% | full text |
| 8 | Saha 2024, Heliyon, 10.1016/j.heliyon.2024.e34242 | LSD, healthy | Mendeley w36hpf86j2, 1,024 | Not clear | Not stated | Not stated | No | No | 94% (DenseNet201) | full text, partly |
| 9 | Mujahid 2024, BMC Infect. Dis., 10.1186/s12879-024-10032-9 | LSD, monkeypox, chickenpox | 117 LSD originals + augmented + GAN | Train/test | Not stated | Yes (test holds augmented and GAN images) | No | No | 99.11% augmented; 94.23% original | full text |
| 10 | Pal 2025, Vet. Med. Sci., 10.1002/vms3.70664 | LSD normal / mild / severe | 1,019 augmented to 2,091 | Random 80/20 | No (minority class upsampled) | Unclear, text suggests yes | No | No | 97.37% balanced; 81% unbalanced | full text |
| 11 | Ubaidullah 2026, arXiv 2601.01807 | LSD, healthy | Kaggle LSD set, 1,024 | Fixed counts | Not stated | Not stated | No | No | 98% validation | full text (HTML) |
| 12 | AlZubi 2024, Indian J. Anim. Res. 58(12), 10.18805/IJAR.BF-1793 | LSD, healthy | 1,023 | 80/20, no test set | Not stated | Not stated | No | No | 86.54% | publisher page, first part |
| 13 | Ullah 2025, Sci. Rep., 10.1038/s41598-025-30259-z | LSD | 8,000 from Kaggle | Not stated | Not stated | Not stated | Not stated | Not stated | 98.12% | abstract only |
| 14 | Alam 2025, Trop. Anim. Health Prod., 10.1007/s11250-025-04475-8 | LSD, healthy | Not stated | Not stated | Not stated | Not stated | Not stated | Not stated | 84% | abstract only |
| 15 | Bai 2026, Vet. J., 10.1016/j.tvjl.2026.106630 | LSD lesion, healthy | Farm images | Not stated | Not stated | Not stated | Not stated | Not stated | Not in abstract | abstract only |
| 16 | Hadi 2024, iCAST-ES 2023, 10.2991/978-94-6463-364-1_32 | FMD | Webcam mouth images | Not stated | Not stated | Not stated | Not stated | Not stated | 98% (YOLOv4) | abstract only |
| 17 | Arifin 2026, J. JARTEL 16(3), 10.33795/jartel.v16i3.10923 | FMD mouth / hoof, healthy | 11,018 | Counts only | Not stated | Not stated | Not stated | Not stated | 91.86% | abstract only |
| 18 | Khandait 2025, IJIRT 11(10) | FMD, LSD, healthy | Not stated | Not stated | Not stated | Not stated | Not stated | Not stated | Not in abstract | abstract only |

## What the table shows (rows checked from full text: 1-11)

- 1 of 11 removed near copies and split by copy group (row 1). 1 removed exact copies only (row 2). 1 says outright that it did not (row 4).
- 1 of 11 tested on another source (row 1).
- 2 put augmented images in the test or validation data (rows 6, 9).
- 2 report about 98-99% on a fixed split and about 88% in 5-fold cross-validation on the same data (rows 3, 4; same authors and dataset, so one piece of evidence).
- No paper measures how much accuracy copies add, and none plants copies on purpose.

## What Valerio and Ticona (row 1) already did, and what our study adds

Already done there: copy audit, grouped folds, external test, colour and thumbnail shortcut baselines, saliency sanity checks. Models: frozen encoders with a linear head.
Not done there (checked in their full text by the search agent; read the paper again before claiming):
- the same photos scored under random and grouped folds, with the paired difference and its interval;
- the gain split by copy type (exact, near, similar);
- planted copies at controlled rates;
- fine-tuned (not frozen) CNN and transformer models;
- overlap between the external Zenodo FMD set and the development data (we found 109 of 341 photos linked).

## General papers on leakage and shortcuts

| Paper | Finding used |
|---|---|
| Kapoor and Narayanan 2023, Patterns 4:100804 | Leakage found in at least 294 papers across 17 fields |
| Barz and Denzler 2020, J. Imaging 6(6):41 | 3.3% (CIFAR-10) and 10% (CIFAR-100) of test images have near copies in training; accuracy falls on the cleaned test set |
| Recht et al. 2019, ICML (PMLR 97) | New test sets give 3-15% lower accuracy; model ranking is kept |
| Bussola et al. 2021, ICPR Workshops (LNCS 12661), 10.1007/978-3-030-68763-2_13 | Tiles of one patient in train and test inflate scores |
| Zech et al. 2018, PLoS Med., 10.1371/journal.pmed.1002683 | Pneumonia CNN did worse at other hospitals and used hospital cues |

## Not verified (do not cite until opened)

Rony 2021 (ICCCNT, 10.1109/ICCCNT51525.2021.9579662); IIUM repository comparative study; Dergipark LSD paper; IEEE Xplore 11692849 and 11209667; JRPS and JETIR FMD/LSD papers; the headline accuracy of Saha 2024.
