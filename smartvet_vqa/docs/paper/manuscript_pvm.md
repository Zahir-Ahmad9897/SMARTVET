# Copied photographs inflate the reported accuracy of image classifiers for foot-and-mouth disease and lumpy skin disease in cattle: a paired evaluation with planted copies

*Draft 3, written for Preventive Veterinary Medicine (Elsevier), Regular Paper, 2026-12-11. This file is the ANONYMISED manuscript: no author names, affiliations or acknowledgments (they are in `title_page_pvm.md`). Every number comes from `results/nb08_cv_paper_v2/` and can be printed with `python tools/paper_numbers.py`. {{R}}Red text depends on work that is not done yet and must be replaced by the real result or deleted before submission.{{/R}} Items in [square brackets with TODO] must be filled by the authors. Remove this paragraph before submission. The authors must revise the text in their own words and run a similarity check.*

## Abstract

Photographs are increasingly proposed as a first screening step for foot-and-mouth disease (FMD) and lumpy skin disease (LSD) in cattle, and published image classifiers commonly report accuracy above 95%. Such figures usually come from a random division of one public photo collection. We quantified how much of that accuracy is explained by copies of the same photo on both sides of the division. In 2,317 photos (745 FMD, 800 LSD, 772 healthy), exact, near and visually similar copies were linked by file hash, image hash and a rotation-aware embedding search; 53.0% of the photos belonged to a copy group. Five fine-tuned networks, each trained with five seeds, were scored on every photo under random and under copy-grouped five-fold cross-validation. Accuracy was 91.8–96.0% with random folds and 86.6–92.9% with grouped folds, a paired difference of 3.0–5.2 percentage points (all 95% intervals above zero). The difference was 6.1–10.7 points on the 1,091 photos with a copy in another fold and −0.6 to 0.3 points on the other 1,226. Adding copies of test photos to the training data on purpose raised accuracy stepwise to 98.1–99.6%. The share of diseased animals classified as healthy rose from 3.0–4.9% to 4.4–6.8% once copies were grouped, and was 34.9–40.6% on FMD photos from an independent collection. Accuracy from random splits overstates what a photo-based screening tool can deliver. Copy-grouped splits, a report of copy overlap and a test on independent photos should accompany such claims.

**Keywords:** Cattle; Foot-and-mouth disease; Lumpy skin disease; Deep learning; Data leakage; Diagnostic accuracy; Surveillance

## 1. Introduction

Foot-and-mouth disease (FMD) and lumpy skin disease (LSD) are transboundary diseases of cattle with visible lesions: vesicles and erosions of the mouth and feet in FMD, and firm skin nodules in LSD [TODO: 2–3 veterinary references, for example the WOAH disease cards]. Where laboratories and veterinarians are far away, a phone photograph that could be sorted into "FMD", "LSD" or "no lesion seen" is an attractive addition to passive surveillance, because it could bring suspect cases to a veterinarian sooner. This idea has produced a fast-growing set of deep-learning studies.

Those studies report very high accuracy. In the papers reviewed in Section 2, the best accuracy per study lies between 84% and 99.8%, and most values exceed 95% (Senthilkumar et al., 2024; Saqib et al., 2024; Mujahid et al., 2024; Senussi et al., 2026a, 2026b; Rao et al., 2026). For a tool meant to support disease reporting, the size of these numbers matters: a false "healthy" answer can delay a report, and decision makers who read 99% will weigh the tool differently from those who read 85%.

Nearly all of these results rest on one design. A public collection of photos is divided at random into a training part and a test part, and accuracy is read from the test part. The estimate is fair only when test photos are independent of training photos. Public collections of livestock disease photos are assembled from web pages, from older collections and from export tools that rotate, crop or re-save images, so one picture can be present several times. If one copy is used for training and another for testing, the network is asked to recognise a picture it has already seen. In machine learning this is called data leakage, and it has been documented in many fields (Kapoor and Narayanan, 2023). Near copies were found between the training and test parts of a standard benchmark (Barz and Denzler, 2020), and in pathology and radiology, images of one patient or one hospital on both sides of a split raise the score (Bussola et al., 2021; Zech et al., 2018). In the language of diagnostic accuracy studies, the test is then evaluated on cases that are not new to it, and the estimate is optimistic. A related risk is shortcut learning, in which a network relies on a cue that happens to go with the label in one collection, such as the background or the body part in view, and not on the lesion (Geirhos et al., 2020).

For cattle photos, Valerio and Ticona (2026) audited a public FMD and LSD collection, removed copies, formed folds by copy group, tested on other collections and showed that a 4 × 4 pixel thumbnail already predicts the class better than chance. Their study establishes that copies and shortcuts are present and offers a sound protocol. It does not give the size of the bias, because the usual random protocol was not run next to the grouped one on the same photos.

That size is what readers of the existing literature need. An inflation of one point would leave published conclusions intact; an inflation of ten points would not. We therefore asked three questions.

1. By how many percentage points does accuracy change when the same photos are scored under random folds and under copy-grouped folds?
2. Are the copies the cause? We compared photos with and without a copy in another fold, and we added copies on purpose at fixed rates.
3. What accuracy, and what share of diseased animals called healthy, remain once copies are controlled and photos from other collections are used?

We answer with five fine-tuned networks and five training seeds on every photo of a three-class collection. No new classifier is proposed.

## 2. Earlier studies and how they were tested

We searched Europe PMC, arXiv and publisher pages on 8 December 2026 for studies that train an image classifier on cattle photos with an FMD or LSD class (search terms and exclusion rules: Supplementary Table S1). Eighteen studies were identified and eleven could be read in full. Table 1 lists how those eleven tested their models.

**Table 1.** Test practice in eleven full-text studies of image classifiers for FMD or LSD in cattle.

| Practice | Studies (of 11) | Studies |
|---|---|---|
| Near copies removed and folds formed by copy group | 1 | Valerio and Ticona (2026) |
| Exact copies removed only | 1 | Ayon et al. (2026) |
| States that copies were not checked | 1 | Senussi et al. (2026b) |
| Tested on another collection | 1 | Valerio and Ticona (2026) |
| Augmented images present in test or validation data | 2 | Senthilkumar et al. (2024); Mujahid et al. (2024) |
| Baseline that cannot see a lesion | 1 | Valerio and Ticona (2026) |
| Best reported accuracy at least 95% | 8 | Senthilkumar et al. (2024); Saqib et al. (2024); Mujahid et al. (2024); Pal et al. (2025); Senussi et al. (2026a, 2026b); Rao et al. (2026); Ayon et al. (2026); Ubaidullah et al. (2026) [TODO: check this list against `literature_table.md`] |

Two details in this literature point to the problem studied here. In two studies, augmented images were part of the evaluation data (Senthilkumar et al., 2024; Mujahid et al., 2024), so altered versions of training photos were certainly tested. One group reported 98.3% and 98.9% on a fixed split but 88.3% and 88.4% under five-fold cross-validation of the same collection (Senussi et al., 2026a, 2026b), and stated in the second paper that the independence of the fixed split could not be verified.

Outside veterinary imaging the effect has been measured directly: accuracy fell when near copies were taken out of a benchmark test set (Barz and Denzler, 2020), and it fell further on newly collected test images while the ranking of models stayed the same (Recht et al., 2019). The present study brings this type of measurement to cattle disease photos and adds an intervention, planted copies. {{R}}[Keep the next sentence only after a citation search of Valerio and Ticona (2026) confirms it.] We found no earlier study of FMD or LSD photo classifiers that reports such an intervention.{{/R}}

## 3. Material and methods

### 3.1. Photos

The development collection contains 2,317 photos of cattle in three classes: FMD (745), LSD (800) and healthy (772). The photos are the FMD, LSD and healthy classes of an earlier release of a public collection (CowHealth-6K, [TODO: authors, year]) after unreadable files were removed. [TODO: URL, licence and download date of the release used.] Class labels are the folder names of the collection. During earlier curation each photo also received a tag for the body part in view (mouth or head, foot or leg, body or skin, udder or teat, other).

A veterinarian reviewed 224 of the photos on a phone page that displayed a suggested diagnosis. The diagnosis was confirmed for 199 photos, 19 were judged unclear and 6 were rejected because they did not show cattle. These labels come from one rater who saw a suggestion, so they serve only as a secondary check (Section 4.7).

Three public collections were used for comparison (Table 2): the current full release of the same collection (4,180 photos in the three classes), a collection of LSD and normal-skin photos (1,024 photos; [TODO: authors, year]) and a collection of FMD photos (341 photos; [TODO: authors, year]). Their labels are also folder names and were not checked by a veterinarian. Two further collections could not be downloaded during the study and are not included.

### 3.2. Linking copies

All 7,862 photos were compared with one another at three levels.

- **Exact copy:** the two files have the same MD5 hash.
- **Near copy:** a perceptual hash and a difference hash both differ by at most 6 bits.
- **Similar copy:** cosine similarity of at least 0.93 between DINOv2 ViT-B/14 class-token embeddings (Oquab et al., 2024), taking the best value over 12 rotations and a mirror image of one photo, so that rotated and mirrored versions are found.

Each link was treated as an edge of a graph and each connected component as one copy group. Under a given split, a photo is called "leaked" when another member of its group is in a different fold. Its leak type is the strongest direct link to such a member, or "indirect" when the connection runs only through other photos.

The similarity threshold is a choice, so the grouping was repeated at 0.90 and 0.96, and two networks were retrained with folds built from each of these rules (Section 4.6). {{R}}Two raters judged 80 linked pairs (20 near copies and 60 similar copies, 20 from each of three similarity bands) and 20 unlinked pairs of the same class, in random order and without knowing how each pair had been formed: XX% of near links and XX% of similar links were judged to be the same picture or the same scene, against XX% of the unlinked pairs (agreement κ = XX). [Run `tools/pair_review.py`; delete this sentence if the check is not done.]{{/R}}

Photos of the comparison collections that were linked to any development photo were excluded from the tests on those collections.

### 3.3. Test protocols

Every development photo was tested exactly once under each of two protocols.

- **Random five-fold cross-validation:** folds stratified by class; members of a copy group may fall into different folds.
- **Grouped five-fold cross-validation:** folds stratified by class; every copy group is kept whole in one fold.

The two protocols use the same photos, networks and training settings, so the difference between them is a paired comparison. To relate the results to earlier work on this collection, the networks were also trained on its released training, validation and test parts and on a version of that split from which hash-based copies had been removed (224 test photos each).

The two protocols were also applied inside the two larger comparison collections. In addition, the frozen-encoder recipe of Valerio and Ticona (2026) was run under both protocols: six pretrained encoders, standardised features, one linear layer trained with AdamW (learning rate 10⁻³, weight decay 0.01, batch 64, at most 100 epochs, early stopping on an inner grouped validation part), five starting seeds. Three things differ from that paper and limit the comparison: the encoder checkpoints are not named there and were chosen by us from the timm library, their cleaned photo list was not available, and no temperature scaling was applied.

### 3.4. Networks and training

Five networks pretrained on ImageNet-1k were taken from the timm library (Wightman, 2019) and fine-tuned in full: EfficientNet-B0 (Tan and Le, 2019), ResNet-50 (He et al., 2016), ConvNeXt-T (Liu et al., 2022), MobileNetV4-Conv-M (Qin et al., 2024) and DeiT-S (Touvron et al., 2021). One training recipe was fixed before any run: AdamW, weight decay 0.05, label smoothing 0.1, batch 32, input 224 × 224 pixels, 12 epochs with one warm-up epoch and cosine decay, mixed precision and gradient clipping at 1.0. Learning rates were 5 × 10⁻⁴ for EfficientNet-B0 and MobileNetV4-M, 3 × 10⁻⁴ for ResNet-50, 1 × 10⁻⁴ for ConvNeXt-T and 5 × 10⁻⁵ for DeiT-S. Training images were augmented by a random resized crop (35–100% of the area), mirroring, and brightness and contrast changes of up to 20%; rotation was not used. The weights after the last epoch were evaluated. No setting was selected on test photos and early stopping was not used. Each configuration was run with five seeds (42–46). In total, 664 training runs were completed on two NVIDIA T4 GPUs in 7.8 h.

### 3.5. Planted copies

To test cause and effect, the first grouped fold was used as a fixed test set (464 photos, none with a copy in the training data). Copies of 10%, 25%, 50% and 100% of these photos were then added to the training data, as nested subsets. A planted copy was, in equal shares, the identical file, a mirror image, a rotated image, or an 80% crop re-saved as JPEG at quality 60. At the 50% rate each of the four kinds was also run alone. Because the test photos do not change, a change in accuracy can only come from the added copies.

Adding copies also enlarges the training set. As a control, two networks (EfficientNet-B0 and DeiT-S, three seeds) were trained with the same number, classes and kinds of copies, but made from training photos and not from test photos.

### 3.6. Baselines without lesion information, and altered test photos

Logistic regression was trained on the same folds with inputs that cannot show a lesion: a 4 × 4 and an 8 × 8 pixel thumbnail, a colour histogram with 8 × 8 × 8 bins, and the body-part tag. A run with shuffled labels served as a reference for chance. The trained networks were also scored on altered versions of their test photos: greyscale, down-sampling to 8 × 8 pixels, shuffled image blocks, centre hidden and border hidden.

### 3.7. Outcome measures and statistics

We report accuracy, balanced accuracy, recall per class and the miss rate, defined as the share of FMD or LSD photos classified as healthy; this is the error with the highest cost for disease reporting. Macro-F1, Matthews correlation, area under the ROC curve and calibration error are given in Supplementary Table S4. Values are means over five seeds unless stated otherwise.

The inflation is the paired difference in accuracy between random and grouped folds on the same photos. Its 95% interval was obtained from 2,000 bootstrap resamples of copy groups, so that photos of one group stay together. For every seed the two protocols were compared with an exact McNemar test (McNemar, 1947), with Holm correction over the five networks (Holm, 1979).

A collection that contains copies counts some pictures several times. As a sensitivity analysis, accuracy was recomputed with each copy group counted once (the mean over its photos). Two networks were also retrained with a second, independent assignment of photos to folds.

### 3.8. Ethics

The study used existing photo collections. No animal was handled, sampled or treated for this work, and ethical approval was not required. [TODO: confirm the wording with the institution.]

## 4. Results

### 4.1. Copies within and between collections

Of the 2,317 development photos, 1,229 (53.0%) belonged to one of 469 copy groups; the largest group had 20 photos (Table 2). The links comprised 350 exact, 36 near and 647 similar pairs. With the threshold at 0.96 the share fell to 40.8%, and at 0.90 it rose to 60.8%. One group contained photos with two different labels.

**Table 2.** Photos, classes and copies in the development collection and the three comparison collections. "Linked to another collection" counts photos with a copy link to a photo of any other collection in the table. "Not linked to development photos" is the number used for the tests of Section 4.5.

| Collection | Photos | FMD / LSD / healthy | In a copy group (%) | Linked to another collection | Not linked to development photos |
|---|---|---|---|---|---|
| Development | 2,317 | 745 / 800 / 772 | 53.0 | 2,317 | – |
| Same collection, full release | 4,180 | 746 / 1,628 / 1,806 | 58.7 | 2,799 | 1,608 |
| LSD and normal skin | 1,024 | 0 / 324 / 700 | 25.2 | 414 | 776 |
| FMD | 341 | 341 / 0 / 0 | 7.0 | 128 | 231 |

Under random five-fold splitting, 1,091 photos (47.1%) had a copy in another fold: 24.4% an exact copy, 2.2% a near copy, 18.1% a similar copy and 2.4% an indirect link. In the released split of the collection, 127 of the 224 test photos (56.7%) had a copy in the training part. In the version of that split cleaned with hashes, 54 test photos (24.1%) were still linked to a training photo, almost all through similar copies that hashes do not find.

Copies also crossed collection borders. Every development photo was linked to a photo of the full release, which is expected for two releases of one collection. More importantly, 248 of the 1,024 LSD and normal-skin photos and 110 of the 341 FMD photos were linked to a development photo, although these collections are distributed separately. After removal of all linked photos, 2,615 photos remained for testing; only one of the 1,608 remaining photos of the full release was an FMD photo.

### 4.2. Random against grouped folds

All five networks scored lower when copy groups were kept together (Table 3, Fig. 1). The paired difference was 3.0–5.2 percentage points. Every bootstrap interval excluded zero, and the McNemar test was significant after Holm correction for every network and all five seeds (largest corrected p = 3.7 × 10⁻⁷). The miss rate rose from 3.0–4.9% under random folds to 4.4–6.8% under grouped folds. Recall of healthy photos changed most, from 89.7–95.2% to 82.2–90.1%.

**Table 3.** Accuracy (%) on all 2,317 development photos under the two protocols. Mean of five seeds; 95% bootstrap interval over copy groups in brackets. Miss rate: share of FMD or LSD photos classified as healthy.

| Network | Random five-fold | Grouped five-fold | Inflation (points) | Miss rate, random / grouped (%) |
|---|---|---|---|---|
| EfficientNet-B0 | 95.8 [95.0, 96.5] | 92.7 [91.5, 93.7] | 3.1 [2.1, 4.1] | 3.0 / 4.4 |
| ResNet-50 | 95.7 [94.9, 96.5] | 92.0 [90.8, 93.1] | 3.7 [2.7, 4.7] | 3.2 / 5.8 |
| ConvNeXt-T | 96.0 [95.1, 96.8] | 92.9 [91.8, 94.1] | 3.0 [2.2, 4.0] | 3.0 / 4.6 |
| MobileNetV4-M | 91.8 [90.8, 92.7] | 86.6 [85.2, 87.9] | 5.2 [4.1, 6.4] | 4.9 / 6.8 |
| DeiT-S | 95.9 [95.0, 96.7] | 92.2 [90.9, 93.4] | 3.7 [2.7, 4.7] | 3.1 / 5.4 |

![Fig. 1](figures_v2/fig1_protocols.png)

**Fig. 1.** Accuracy of five networks under random five-fold cross-validation, copy-grouped five-fold cross-validation, and on 2,615 photos of other collections that have no copy link to the development photos (mean of five seeds). Error bars: 95% bootstrap intervals for the two cross-validation protocols, standard deviation over seeds for the third bar. Dark labels: paired difference between random and grouped folds.

The released split showed the same direction on its smaller test set: 92.8–97.9% on the released test part and 90.7–95.6% on the hash-cleaned one.

When each of the 1,557 groups (copy groups and single photos) was counted once, grouped-fold accuracy was 92.5%, 92.0%, 92.7%, 86.9% and 92.4% for EfficientNet-B0, ResNet-50, ConvNeXt-T, MobileNetV4-M and DeiT-S, and random-fold accuracy was 94.1%, 94.3%, 94.7%, 90.0% and 94.4%. The difference was 1.6–3.1 points, and the lower end of every interval was above zero (0.8–2.1). Between half and two thirds of the per-photo inflation therefore remains when every picture counts once; the rest comes from counting copied pictures repeatedly.

### 4.3. Where the gain is located

If copies produce the gain, it should be present only on photos that have a copy in another fold. This was the case (Fig. 2). On the 1,226 photos without such a copy, the two protocols differed by −0.6 to 0.3 points, and no interval reached beyond 1.3 points in either direction. On the 1,091 photos with a copy, random folds scored 6.1–10.7 points higher. Photos with an exact copy were classified correctly in 96.3–99.9% of cases under random folds and in 83.7–91.0% under grouped folds. Similar copies, which hash methods miss, added 4.1–10.5 points on the 419 photos concerned.

![Fig. 2](figures_v2/fig2_gain_by_copy_type.png)

**Fig. 2.** Accuracy gain of random over grouped folds for photos without a copy in another fold and for photos with an exact, near or similar copy. Shaded bars: mean over the five networks. Markers: single networks with 95% bootstrap intervals. The 56 photos linked only indirectly are not shown.

### 4.4. Planted copies

Without planted copies, the five networks classified 89.7–95.0% of the 464 test photos correctly. Accuracy increased with the share of test photos that received a copy in the training data (Fig. 3): by −0.3 to 1.0 points at 10%, 0.6–2.3 at 25%, 2.8–5.6 at 50% and 4.3–8.4 at 100%, where it reached 98.1–99.6%. Photos with a planted copy were classified correctly in 95.9–99.6% of cases at every rate. At the 50% rate, all four kinds of copy raised accuracy: identical files by 3.2–6.6 points, mirror images by 3.1–4.7, rotated images by 3.0–4.6, and cropped, re-compressed images by 2.3–4.2. A copy does not have to be identical to be remembered.

![Fig. 3](figures_v2/fig3_planted_copies.png)

**Fig. 3.** Planted copies. (a) Accuracy on the same 464 test photos as copies of 0–100% of them are added to the training data. (b) Accuracy gain when half of the test photos have a planted copy, by kind of copy; shaded bars are the mean over the five networks. Mean of five seeds.

In the control with copies of training photos, accuracy did not rise in the same way. With copies of all test photos, EfficientNet-B0 and DeiT-S scored 5.5 and 4.3 points higher than with an equal number of copies of training photos; at the 10% rate the two settings differed by −0.4 and 0.4 points. The gain is therefore tied to copies of the test photos, not to the larger training set.

### 4.5. Photos from other collections

On the 2,615 photos without a copy link to the development collection (232 FMD, 812 LSD, 1,571 healthy), accuracy was 78.3–87.1% and balanced accuracy 72.1–80.1%; each figure is the mean over the five networks trained on the grouped folds of the development photos. The miss rate was 14.8–16.7%, against 4.4–6.8% under grouped folds. Recall was 85.0–90.9% for LSD and 78.7–89.0% for healthy photos but only 52.5–60.3% for FMD.

The three sources differ in how independent they are, and the results follow that order (Table 4). The unlinked photos of the full release come from the same collection as the development photos; accuracy there was 82.4–90.8%. On the separately distributed LSD and normal-skin collection it was 77.6–87.6%. On the FMD collection, 52.4–60.4% of the photos were recognised as FMD and 34.9–40.6% were classified as healthy.

**Table 4.** Results on photos of other collections that have no copy link to the development photos (range over five networks, mean of five seeds).

| Source | Photos (FMD / LSD / healthy) | Accuracy (%) | Miss rate (%) |
|---|---|---|---|
| Same collection, full release | 1,608 (1 / 666 / 941) | 82.4–90.8 | 7.5–10.9 |
| LSD and normal skin | 776 (0 / 146 / 630) | 77.6–87.6 | 11.8–14.4 |
| FMD | 231 (231 / 0 / 0) | 52.4–60.4 | 34.9–40.6 |
| All three | 2,615 (232 / 812 / 1,571) | 78.3–87.1 | 14.8–16.7 |

### 4.6. Other collections, another training recipe, and robustness checks

The two protocols were repeated inside the comparison collections with one seed. In the full release (4,180 photos; 51.7% of photos with a copy in another random fold) the inflation was 3.3, 3.6, 3.1, 1.9 and 3.4 points for EfficientNet-B0, ResNet-50, ConvNeXt-T, MobileNetV4-M and DeiT-S, and all intervals excluded zero. In the LSD and normal-skin collection (1,024 photos; 21.6% with a copy in another fold) it was 0.3–0.9 points for four networks, with intervals that included zero, and 3.5 points for MobileNetV4-M. The inflation thus followed the amount of copying in a collection.

With the frozen-encoder recipe, random folds scored 1.2–3.0 points above grouped folds on the development photos (six encoders; grouped accuracy 88.0–93.6%), 2.0–3.1 points in the full release and −0.4 to 1.1 points in the LSD and normal-skin collection. The effect is therefore not specific to full fine-tuning, although it was smaller with frozen encoders.

A second assignment of photos to folds gave an inflation of 3.5 points for EfficientNet-B0 and 3.8 points for DeiT-S (first assignment, same seed: 2.5 and 4.0). With folds built from the stricter rule (0.96), the difference to random folds was 2.4 and 2.5 points; with the looser rule (0.90) it was 3.2 and 5.2 points. Under the stricter rule, 19.9% of test photos still had a copy in training by the main rule, so that value is a lower estimate.

### 4.7. Cues without lesion information, and veterinarian-reviewed photos

Inputs that cannot show a lesion predicted the class well above chance on the development photos under grouped folds (Fig. 4): 8 × 8 thumbnail 65.0%, 4 × 4 thumbnail 64.0%, colour histogram 61.3% and body-part tag 60.6%, against 33.0% for shuffled labels. The colour histogram reached 71.7% under random folds, so this baseline also profits from copies. On the photos of other collections the thumbnails and the histogram reached 53.8–56.5%, less than the 60.1% obtained by always answering "healthy".

![Fig. 4](figures_v2/fig4_shortcut_baselines.png)

**Fig. 4.** Accuracy of baselines that cannot see a lesion, on the development photos (grouped folds; error bars: 95% bootstrap intervals) and on photos of other collections without a copy link to them. Dashed line: chance for three balanced classes.

The body part in view is tied to the class. None of the 896 body or skin photos is an FMD photo, and 588 of the 1,152 mouth or head photos are. For the 912 photos whose class is not the most frequent one for their body part, grouped-fold accuracy was 81.6–89.3%, against 89.8–95.3% for the other 1,405 photos.

The networks reacted differently to altered photos (Supplementary Table S3). Shuffling image blocks reduced grouped-fold accuracy to 51.6–61.2% for EfficientNet-B0, ResNet-50 and MobileNetV4-M, but only to 78.6% for ConvNeXt-T and 87.9% for DeiT-S, which suggests that the last two depend more on local texture and colour than on the arrangement of the picture.

On the 199 photos confirmed by the veterinarian, grouped-fold accuracy against the veterinarian's diagnosis was 89.2–93.7%. The veterinarian's diagnosis differed from the collection label for 4.5% of these photos.

## 5. Discussion

### 5.1. Size of the bias

In this collection, copies added 3.0 to 5.2 accuracy points to fine-tuned networks. This is less than the gap of about ten points between fixed-split and cross-validated results reported for another cattle collection (Senussi et al., 2026a, 2026b), and it is not a constant that can be subtracted from other papers. The effect depends on two quantities: how many test photos have a copy in training, here 47%, and how often the network errs on such photos when it has not seen the copy. A photo with a copy in training was answered correctly in almost every case, whatever the network. This gives a simple upper estimate that needs no leaky model: the share of leaked test photos multiplied by the error rate of the grouped-fold model on those photos. For EfficientNet-B0, ResNet-50, ConvNeXt-T, MobileNetV4-M and DeiT-S this estimate was 3.6, 3.9, 3.2, 6.9 and 3.8 points, against measured values of 3.1, 3.7, 3.0, 5.2 and 3.7. The comparison collections agree with this reasoning: the collection with half of its photos leaked showed an inflation of 2–4 points, and the one with a fifth leaked showed almost none for four of the five networks.

### 5.2. Cause

Four results point in one direction. The gain is absent on photos without a copy. It is present for exact and for similar copies. It grows with the number of planted copies. It does not appear when the same number of copies is made from training photos. Together these results exclude the explanation that random folds are simply easier for an unrelated reason.

### 5.3. Hash checks are not sufficient

Similar copies, found only by the embedding search, concerned 18% of the photos and raised accuracy on them by 4–10 points. A split that had been cleaned with hashes still had a quarter of its test photos linked to training photos. An audit based on file or image hashes alone would have left most of this bias in place.

### 5.4. Consequences for small networks

MobileNetV4-M had the lowest grouped-fold accuracy and the largest inflation. A leaky test therefore narrows the visible distance between small and large networks. Studies that select a lightweight model for use on a phone are the ones most affected.

### 5.5. What grouped folds do not solve

Grouping copies removes one bias, not all of them. Inputs without any lesion information still reached 61–65% on the development photos, the body part in view was closely tied to the class, and on FMD photos from an independent collection more than a third of the animals were classified as healthy. This agrees with the external and thumbnail results of Valerio and Ticona (2026). The copy audit also changed what could be called external: a quarter of one separately distributed collection and a third of another were linked to development photos, and the unlinked remainder of the full release contained a single FMD photo. A collection is not independent because it has another name or web address.

### 5.6. Meaning for disease surveillance

For a screening aid, the error that matters most is a diseased animal reported as healthy. Under the usual random protocol this error appeared in 3–5% of diseased photos. With copies grouped it was 4–7%, on unlinked photos of other collections about 15%, and for FMD photos of an independent source 35–41%. The step from the first to the last figure is the difference between a tool that looks ready for the field and one that still needs field evaluation. None of the photos in this study were collected prospectively in herds, and the reference standard was a folder label, so these figures are not estimates of diagnostic sensitivity in a target population. They show that the published accuracy of such classifiers is an upper limit, and how far below it the performance can fall.

### 5.7. Recommendations

1. Link exact, near and similar copies before the data are divided, and divide by copy group.
2. Report the share of test photos that have a copy in the training data.
3. Do not augment images before the data are divided.
4. Report a baseline that cannot see a lesion, next to the network.
5. Test on another collection after removing its overlap with the development data, and report that overlap.
6. Report the share of diseased animals classified as healthy, not accuracy alone.

### 5.8. Limitations

- Labels are folder names of public collections. Only 199 photos were confirmed by a veterinarian, who was shown a suggested diagnosis; this is one rater and not a blind reading.
- The photos are a convenience sample from web sources. Animals, herds, breeds, disease stages and countries are unknown, so photos of one animal that are not visually similar could not be grouped, and results cannot be related to a defined target population.
- The similarity threshold of 0.93 can join different photos of one scene or miss a strong crop. Results for 0.90 and 0.96 are given; {{R}}a hand check of the links is reported in Section 3.2.{{/R}}
- Independent photos were scarce: 231 FMD photos from one source, and no independent source with all three classes. Two further public collections could not be obtained.
- The planted-copy experiment used one grouped fold as test set. The checks of Section 4.6 used two networks and one seed.
- One fixed training recipe was used for the main analysis. The frozen-encoder recipe differed from the published one in the points listed in Section 3.3.
- No lesion outlines were available, so the "centre hidden" control is only a rough indication of whether the lesion area is used.

## 6. Conclusions

In a public three-class collection of cattle photos, half of the photos had a copy, and random cross-validation scored 3.0–5.2 points above copy-grouped cross-validation for five fine-tuned networks. The gain was confined to photos with a copy and was reproduced by planting copies. With copies grouped, accuracy was 86.6–92.9% and 4.4–6.8% of diseased photos were classified as healthy; on FMD photos from an independent collection, 34.9–40.6% were. Accuracy reported for image classifiers of FMD and LSD should come with a copy audit, a copy-grouped split and a test on independent photos before such tools are considered for surveillance.

## Data availability

The copy groups, fold assignments, training settings, predictions for every photo and result tables {{R}}are available at [anonymised link for review; public repository and DOI after acceptance].{{/R}} The photos belong to the original collections cited in Section 3.1.

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the authors used Claude (Anthropic) to help write the analysis code and to draft the text. After using this tool, the authors reviewed and edited the content as needed and take full responsibility for the content of the published article.

## Supplementary material

Table S1: literature search and study table. Table S2: copy groups at three similarity thresholds. Table S3: accuracy on altered test photos. Table S4: all measures per network and protocol, including model size and speed.

## References

*Author–year style of the journal. The entries below were carried over from draft 2. Entries marked [TODO] are incomplete; the standard machine-learning references (from Geirhos et al. to Holm) were written from memory. Check every field in a reference manager before submission and complete all author lists. Remove this note.*

AlZubi, A.A., et al., 2024. Lumpy skin disease detection in cattle by a robust approach using advanced convolutional neural networks. Indian J. Anim. Res. 58 (12). https://doi.org/10.18805/IJAR.BF-1793 [TODO: read in full; cite in the text only if used]

Ayon, [TODO], et al., 2026. Simultaneous detection of LSD and FMD in cattle using ensemble deep learning. arXiv 2601.12889.

Barz, B., Denzler, J., 2020. Do we train on test data? Purging CIFAR of near-duplicates. J. Imaging 6, 41.

Bussola, N., Marcolini, A., Maggio, V., Jurman, G., Furlanello, C., 2021. AI slipping on tiles: data leakage in digital pathology. In: ICPR 2021 Workshops, LNCS 12661. Springer, pp. 167–182. https://doi.org/10.1007/978-3-030-68763-2_13

Geirhos, R., et al., 2020. Shortcut learning in deep neural networks. Nat. Mach. Intell. 2, 665–673.

He, K., Zhang, X., Ren, S., Sun, J., 2016. Deep residual learning for image recognition. In: Proc. IEEE Conf. Comput. Vis. Pattern Recognit., pp. 770–778.

Holm, S., 1979. A simple sequentially rejective multiple test procedure. Scand. J. Stat. 6, 65–70.

Kapoor, S., Narayanan, A., 2023. Leakage and the reproducibility crisis in machine-learning-based science. Patterns 4, 100804.

Liu, Z., et al., 2022. A ConvNet for the 2020s. In: Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit.

McNemar, Q., 1947. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika 12, 153–157.

Mujahid, M., et al., 2024. Prediction of lumpy skin disease virus using customized CBAM-DenseNet-attention model. BMC Infect. Dis. https://doi.org/10.1186/s12879-024-10032-9

Oquab, M., et al., 2024. DINOv2: learning robust visual features without supervision. Trans. Mach. Learn. Res.

Pal, [TODO], et al., 2025. Deep learning system for detection and classification of lumpy skin disease. Vet. Med. Sci. https://doi.org/10.1002/vms3.70664 [TODO: full title]

Qin, D., et al., 2024. MobileNetV4: universal models for the mobile ecosystem. In: Proc. Eur. Conf. Comput. Vis.

Rao, [TODO], et al., 2026. Empowering rural livestock health: AI-powered early detection of cattle diseases. AI 7, 137. https://doi.org/10.3390/ai7040137

Recht, B., Roelofs, R., Schmidt, L., Shankar, V., 2019. Do ImageNet classifiers generalize to ImageNet? In: Proc. 36th Int. Conf. Mach. Learn., PMLR 97, pp. 5389–5400.

Saha, D.K., et al., 2024. Extensive investigation of CNN designs for diagnosis of lumpy skin disease in dairy cows. Heliyon. https://doi.org/10.1016/j.heliyon.2024.e34242 [TODO: check title wording; cite in the text only if used]

Saqib, S.M., et al., 2024. Lumpy skin disease diagnosis in cattle: a deep learning approach optimized with RMSProp and MobileNetV2. PLoS One. https://doi.org/10.1371/journal.pone.0302862

Senthilkumar, C., et al., 2024. Early detection of lumpy skin disease in cattle using deep learning: a comparative analysis of pretrained models. Vet. Sci. 11, 510. https://doi.org/10.3390/vetsci11100510

Senussi, [TODO], et al., 2026a. Robust multi-class lumpy skin disease diagnosis for practical livestock applications. Sci. Rep. 16, 26662. https://doi.org/10.1038/s41598-026-66229-2

Senussi, [TODO], et al., 2026b. LANet: a lesion-aware global–local network for multi-class cattle lumpy skin disease classification. Vet. Sci. 13, 1208. https://doi.org/10.3390/vetsci13111208

Tan, M., Le, Q., 2019. EfficientNet: rethinking model scaling for convolutional neural networks. In: Proc. 36th Int. Conf. Mach. Learn.

Touvron, H., et al., 2021. Training data-efficient image transformers and distillation through attention. In: Proc. 38th Int. Conf. Mach. Learn.

Ubaidullah, [TODO], et al., 2026. Adaptive hybrid optimizer based framework for lumpy skin disease identification. arXiv 2601.01807.

Valerio, [TODO initials], Ticona, [TODO initials], 2026. Classification of foot-and-mouth and lumpy skin disease in cattle using frozen pretrained encoders: a comparison of convolutional and transformer architectures. Vet. Sci. 13, 962. https://doi.org/10.3390/vetsci13090962

Wightman, R., 2019. PyTorch image models (timm). https://github.com/huggingface/pytorch-image-models

Zech, J.R., et al., 2018. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. PLoS Med. 15, e1002683. https://doi.org/10.1371/journal.pmed.1002683

[TODO: authors], [TODO: year]. CowHealth-6K: cow disease detection [data set]. Kaggle. [TODO: URL, version and access date of both releases used]

[TODO: authors], [TODO: year]. Lumpy skin images dataset [data set]. Kaggle. [TODO: URL, version and access date]

[TODO: authors], [TODO: year]. [TODO: title of the FMD cattle image set] [data set]. Zenodo. https://doi.org/10.5281/zenodo.7779246 [TODO: open the record and copy the citation]
