# How Much Do Copied Photos Raise the Reported Accuracy of Cattle Disease Classifiers? A Paired Test with Planted Copies for Foot-and-Mouth and Lumpy Skin Disease

*Draft 2 for Veterinary Sciences (MDPI), Article. 2026-12-08. Every number in black comes from `results/nb08_cv_paper_v1/`. {{R}}Text in red depends on an experiment that is not done yet; XX marks a number still to be measured. Red text must be replaced by the real result or deleted before submission.{{/R}} Items in [square brackets with TODO] must be filled by the authors. The draft must be rewritten in the authors' own words before submission.*

Zahir Ahmad ¹,* [TODO: co-authors, supervisor]

¹ [TODO: department], University of Engineering and Technology, Mardan, Pakistan
\* Correspondence: [TODO: email]

## Simple Summary

Computer programs that look at a photo of a cow and name its disease are often reported to be right 95 to 99 times in 100. Many public photo collections, however, hold the same photo several times, sometimes flipped, rotated or cropped. If one copy is used to teach the program and another to test it, the test is too easy. We measured this effect for foot-and-mouth disease, lumpy skin disease and healthy cattle. About half of the 2,317 photos had a copy elsewhere in the collection. When copies were allowed on both sides of the test, five different programs scored 3 to 5.5 points higher than when every photo and its copies were kept on one side. The whole gain came from the copied photos. When we added copies on purpose, the score rose step by step to nearly 100. On photos from another collection the programs were right only 53 to 60 times in 100. Reported accuracy for these diseases should therefore be read with care, and copies should be removed or grouped before testing.

## Abstract

Image classifiers for foot-and-mouth disease (FMD) and lumpy skin disease (LSD) are often reported with accuracy above 95%, usually from a random split of a public photo collection. We measured how much of such a score is produced by copied photos. In 2,317 cattle photos (FMD, LSD, healthy) we linked exact copies (file hash), near copies (two image hashes) and similar copies (rotation-aware embedding search); 51.2% of the photos belonged to a copy group. Five fine-tuned networks (EfficientNet-B0, ResNet-50, ConvNeXt-T, MobileNetV4-M, DeiT-S; three seeds) were scored on every photo under random 5-fold and copy-grouped 5-fold cross-validation. Random folds gave 92.0–96.1% accuracy and grouped folds 86.5–92.8%; the paired difference was 3.2–5.5 points, with all 95% intervals above zero. The gain was 6.6–12.0 points on photos with a copy in another fold and close to zero on the rest. Planting copies of 10–100% of a clean test fold into training raised accuracy monotonically, to 97.8–100%. A colour histogram alone reached 63.3%. On an external FMD collection, accuracy was 53.3–60.0%. {{R}}[Replace with the three-class external result: on XX photos from XX other sources, accuracy was XX–XX%.]{{/R}} Copies inflate reported accuracy by a measurable amount, and grouping copies before splitting removes it.

**Keywords:** foot-and-mouth disease; lumpy skin disease; cattle; deep learning; image classification; data leakage; duplicate images; cross-validation; shortcut learning; external validation

## 1. Introduction

Foot-and-mouth disease (FMD) and lumpy skin disease (LSD) cause large losses in cattle, and both show signs that can be photographed: vesicles and erosions in the mouth and on the feet for FMD, and skin nodules for LSD [TODO: 2–3 veterinary references, e.g., WOAH disease cards]. A phone photo that could be sorted reliably into "FMD", "LSD" or "healthy" would help farmers and field staff who are far from a laboratory. This has led to a growing number of deep-learning studies.

The accuracy reported by these studies is high. Among the papers we reviewed (Section 2), the best reported accuracy ranges from 84% to 99.8%, and most values lie above 95% [2–12]. Almost all of these scores come from one public photo collection that is split at random into training and test parts.

A random split gives a fair estimate only if the test photos are independent of the training photos. Public collections of animal disease photos are gathered from web pages, earlier collections and export tools, and the same picture can enter more than once. When one copy is in training and another in the test part, the network can answer from memory. In other fields this is known as data leakage. Kapoor and Narayanan listed at least 294 affected papers in 17 fields [13]. Near copies between the training and test parts were found in CIFAR [14], and in pathology and radiology, images from one patient or hospital on both sides inflate the score [16,17]. A second risk is shortcut learning: the network uses a cue that goes with the label in the collection, such as the background or the body part shown, instead of the lesion [18].

For cattle disease photos, Valerio and Ticona recently audited a public FMD and LSD collection, removed copies, used copy-grouped folds, tested on external collections and showed that a 4 × 4 pixel thumbnail already beats chance [1]. Their work shows that the problem exists and gives a clean protocol. It does not report how many accuracy points the copies add, because the leaky protocol was not run beside the clean one.

That number matters. Readers of earlier papers need to know whether to subtract one point or ten, and authors need to know whether a copy audit changes their conclusions. We therefore ask three questions:

1. How many accuracy points do copied photos add when the same photos are scored under random folds and under copy-grouped folds?
2. Is the gain caused by the copies? We test this by comparing photos with and without a copy, and by planting copies on purpose at controlled rates.
3. What remains when lesion-free cues and photos from another collection are considered?

We answer them with five fine-tuned networks, three seeds each, on all 2,317 photos of a three-class collection. We do not propose a new classifier.

## 2. Related Work

We searched Europe PMC, arXiv and publisher pages on 8 December 2026 for studies that train an image classifier on cattle photos with an FMD or LSD class (search terms and exclusion rules are in Supplementary Table S1). Eighteen studies were found; eleven could be read in full [1–11]. Table 1 summarises how those eleven tested their models.

**Table 1.** Test practice in eleven full-text studies of FMD or LSD photo classifiers.

| Practice | Studies (of 11) | References |
|---|---|---|
| Near copies removed and folds grouped by copy | 1 | [1] |
| Exact copies removed only | 1 | [10] |
| States that no copy check was done | 1 | [8] |
| Tested on another collection | 1 | [1] |
| Augmented images present in test or validation data | 2 | [2,5] |
| Lesion-free shortcut baseline | 1 | [1] |
| Best reported accuracy ≥ 95% | 8 | [2,3,5–11] |

Two observations support the concern. First, two studies place augmented images in the evaluation data [2,5], which guarantees that altered copies of training photos are tested. Second, two studies by one group report 98.3% and 98.9% on a fixed split but 88.3% and 88.4% in 5-fold cross-validation of the same collection [7,8]; the authors of [8] state that the independence of their split cannot be verified.

Outside veterinary imaging, the effect of copies has been measured directly. Removing near copies from the CIFAR test sets lowered accuracy [14], and newly collected test sets lowered it further while keeping the ranking of models [15]. Our study applies this kind of measurement to cattle disease photos and adds a controlled intervention, planted copies, {{R}}that to our knowledge has not been reported for FMD or LSD photo classifiers [keep only after a citation search of [1] confirms it].{{/R}}

## 3. Materials and Methods

### 3.1. Photos

The development collection holds 2,317 photos in three classes: FMD (745), LSD (800) and healthy (772). They are the FMD, LSD and healthy classes of the public CowHealth-6K collection [29] after unreadable files were dropped. [TODO: collection URL, licence, download date.] Labels are those of the collection folders. Each photo also carries a "body part shown" tag (mouth/head, foot/leg, body/skin, udder/teat, other) assigned during earlier curation.

A veterinarian reviewed 224 photos through a phone page that showed a suggested diagnosis; 199 were confirmed, 19 were marked unclear and 6 were rejected as not showing cattle. These labels are AI-assisted and come from one rater, so we use them only as a secondary check (Section 4.6). {{R}}A second veterinarian labelled the same photos without seeing any suggestion; agreement between the two raters was κ = XX.{{/R}}

The external collection is the Zenodo FMD cattle set (record 7779246; 341 photos, FMD only) [28]. {{R}}Two Mendeley collections (an FMD–LSD field set, XX photos, and an LSD set, XX photos) and XX field photos collected at [place] in [months, year], labelled by a veterinarian without any suggestion shown, complete a three-class external test of XX photos. [At present these sets are not included: the Mendeley downloads failed with HTTP 403 during the run.]{{/R}}

### 3.2. Finding Copies

Copies were linked at three levels:

- **Exact:** identical MD5 hash of the file.
- **Near:** perceptual hash and difference hash both within a Hamming distance of 6.
- **Similar:** cosine similarity ≥ 0.93 between DINOv2 ViT-B/14 class-token embeddings [25], taking the best match over 12 rotations and a mirror image of one photo, so that rotated and flipped copies are found.

Links were treated as edges of a graph, and each connected component became one copy group. A photo is "leaked" under a given split if any member of its group lies in another fold; its leak type is the strongest direct link to such a member, or "indirect" if it is connected only through a chain.

The similarity threshold is a choice. We repeated the grouping at 0.90 and 0.96 (Table S2). {{R}}Two raters checked 100 pairs without knowing how each pair had been found: XX% of near links and XX% of similar links were judged to be a copy or the same scene, against XX% of 20 unlinked control pairs (agreement κ = XX).{{/R}}

External photos linked to any development photo were removed from the external test.

### 3.3. Test Protocols

Every development photo was tested exactly once under each of two protocols:

- **Random 5-fold:** stratified by class; copies may fall in different folds.
- **Grouped 5-fold:** stratified by class with whole copy groups assigned to one fold.

For comparison with earlier work on this collection we also trained on the released train/validation/test split and on a copy-cleaned version of it (224 test photos each).

{{R}}The same audit and the two protocols were applied to XX public collections used in earlier studies [refs], and the training recipe of one published study [2] was re-run under both protocols (Section 4.8).{{/R}}

### 3.4. Models and Training

Five ImageNet-1k pretrained networks from the timm library [24] were fine-tuned end to end: EfficientNet-B0 [19], ResNet-50 [20], ConvNeXt-T [21], MobileNetV4-Conv-M [22] and DeiT-S [23]. One recipe was fixed in advance for all runs: AdamW, weight decay 0.05, label smoothing 0.1, batch 32, 224 × 224 input, 12 epochs with one warm-up epoch and cosine decay, mixed precision, and gradient clipping at 1.0. Learning rates were 5 × 10⁻⁴ (EfficientNet-B0, MobileNetV4-M), 3 × 10⁻⁴ (ResNet-50), 1 × 10⁻⁴ (ConvNeXt-T) and 5 × 10⁻⁵ (DeiT-S). Training augmentation was a random resized crop (35–100% of the area), mirroring, and brightness and contrast changes of ±20%; no rotation was used. The weights after the last epoch were evaluated. No setting was chosen on test photos, and no early stopping was used. Each configuration was run with seeds 42, 43 and 44 {{R}}[to be raised to five seeds]{{/R}}, giving 300 training runs on two NVIDIA T4 GPUs (3.5 h in total).

### 3.5. Planted Copies

To test cause and effect, we took the first grouped fold (471 test photos, no copy in training) and added copies of a share of its photos to the training data: 10%, 25%, 50% and 100%, as nested subsets. A planted copy was an exact copy, a mirror image, a rotation, or an 80% crop re-saved as JPEG at quality 60, in equal shares ("mix"). At the 50% rate each copy type was also run alone. The test photos stayed the same, so any change in accuracy comes from the planted copies.

### 3.6. Lesion-Free Baselines and Changed Test Photos

Logistic regression was trained on the same folds with inputs that cannot show a lesion: a 4 × 4 and an 8 × 8 pixel thumbnail, an 8 × 8 × 8 colour histogram, and the body-part tag. A run with shuffled labels served as a control. We also scored the trained networks on changed test photos: greyscale, 8 × 8 pixel down-sampling, shuffled image blocks, centre hidden and border hidden.

### 3.7. Measures and Statistics

We report accuracy, balanced accuracy, macro-F1, per-class recall, Matthews correlation, macro AUROC, expected calibration error (15 bins), and the miss rate, defined as the share of FMD or LSD photos called healthy. Values are means over three seeds. The inflation is the paired difference in accuracy between random and grouped folds on the same photos; its 95% interval comes from 2,000 bootstrap resamples of copy groups. For each seed the two protocols were compared with an exact McNemar test [26], corrected over models with the Holm method [27].

## 4. Results

### 4.1. Copies in the Collection

Of the 2,317 photos, 1,187 (51.2%) belonged to one of 462 copy groups; the largest group had 20 photos. There were 350 exact, 36 near and 647 similar pairs. With the threshold at 0.96 the share was 40.0% and at 0.90 it was 59.4%. Only one group contained two different labels.

Under random 5-fold splitting, 1,049 photos (45.3%) had a copy in another fold: 24.4% exact, 2.2% near, 18.1% similar and 0.6% indirect. In the released split, 120 of the 224 test photos (53.6%) had a copy in the training part. Under grouped folds the share is zero by construction.

The external collection overlapped with the development collection: 109 of its 341 photos were linked to a development photo (89 near and 39 similar pairs). These were removed, leaving 232 external test photos.

### 4.2. Random Against Grouped Folds

Table 2 and Figure 1 give the main comparison. All five networks lost accuracy when copies were kept together, by 3.2 to 5.5 points. Every interval excluded zero, and the McNemar test was significant after Holm correction for every model and seed. The miss rate rose from 2.7–4.8% to 4.2–8.0%.

**Table 2.** Accuracy (%) on all 2,317 photos under the two protocols, and on the external collection (232 FMD photos). Mean of three seeds; 95% bootstrap interval in brackets.

| Model | Random 5-fold | Grouped 5-fold | Inflation (points) | Miss rate, random / grouped | External |
|---|---|---|---|---|---|
| EfficientNet-B0 | 96.1 [95.3, 96.8] | 92.8 [91.6, 93.9] | 3.3 [2.3, 4.4] | 2.7 / 4.2 | 57.6 |
| ResNet-50 | 95.4 [94.6, 96.1] | 91.8 [90.5, 93.1] | 3.6 [2.5, 4.7] | 3.6 / 6.3 | 54.1 |
| ConvNeXt-T | 96.0 [95.1, 96.8] | 92.8 [91.6, 94.0] | 3.2 [2.3, 4.2] | 2.9 / 4.5 | 60.0 |
| MobileNetV4-M | 92.0 [91.1, 92.9] | 86.5 [84.9, 88.0] | 5.5 [4.1, 7.0] | 4.8 / 8.0 | 53.3 |
| DeiT-S | 95.9 [95.1, 96.7] | 92.3 [91.0, 93.5] | 3.6 [2.6, 4.7] | 3.2 / 5.5 | 56.9 |

![Figure 1](figures/fig1_protocols.png)

**Figure 1.** Accuracy of five networks under random 5-fold cross-validation, copy-grouped 5-fold cross-validation, and on the external FMD collection (mean of three seeds). Error bars are 95% bootstrap intervals for the two cross-validation protocols and the standard deviation over seeds for the external collection. The dark labels give the paired difference between random and grouped folds.

On the released split the same pattern appeared with a smaller test set: 91.5–97.9% on the released test part and 90.0–96.3% on the cleaned one.

A collection with copies also counts some photos several times in the test score. When each of the 1,592 copy groups was counted once (the mean over its photos), grouped-fold accuracy was 92.9%, 92.3%, 92.8%, 87.6% and 92.5% for EfficientNet-B0, ResNet-50, ConvNeXt-T, MobileNetV4-M and DeiT-S, within 1.1 points of the per-photo values. Random-fold accuracy counted the same way was 94.6%, 93.9%, 94.9%, 90.4% and 94.6%, so the difference between the protocols stayed at 1.6–2.8 points.

### 4.3. Where the Gain Comes From

If copies cause the gain, it should appear only on photos that have a copy in another fold. Figure 2 shows this. On the 1,268 photos without such a copy, the two protocols differed by −0.7 to +0.4 points, and all intervals included zero or lay within one point of it. On the 1,049 photos with a copy, random folds scored 6.6 to 12.0 points higher. Photos with an exact copy were classified correctly in 96.1–100% of cases under random folds and 84.2–91.2% under grouped folds. Similar copies, which hashing does not find, added 4.0 to 12.5 points.

![Figure 2](figures/fig2_gain_by_copy_type.png)

**Figure 2.** Accuracy gain of random over grouped folds on photos without a copy in another fold and on photos with an exact, near or similar copy. Shaded bars are the mean over the five networks; markers are single networks with 95% bootstrap intervals. Fourteen photos linked only indirectly are not shown.

### 4.4. Planted Copies

Figure 3 shows the controlled test. With no planted copy the five networks scored 85.0–92.4% on the 471 test photos. Accuracy rose at each step as more test photos received a copy in training, and reached 97.8–100% when all of them had one. Photos with a planted copy were classified correctly in 95.0–100% of cases at every rate. At the 50% rate the four copy types gave similar gains (exact 5.1–8.4 points, mirrored 5.4–7.3, rotated 4.7–8.4, cropped and re-compressed 4.5–8.7), so a copy does not need to be identical to be remembered.

![Figure 3](figures/fig3_planted_copies.png)

**Figure 3.** Planted copies. (**a**) Accuracy on the same 471 test photos as copies of 0–100% of them are added to the training data. (**b**) Accuracy gain when half of the test photos have a planted copy, by kind of copy; shaded bars are the mean over the five networks. Mean of three seeds.

### 4.5. Lesion-Free Cues and Changed Photos

Inputs that cannot show a lesion still predicted the class well above chance on the development photos under grouped folds (Figure 4): colour histogram 63.3%, 8 × 8 thumbnail 65.7%, 4 × 4 thumbnail 64.3% and body-part tag 60.3%, against 32.8% for the shuffled-label control. On the external collection the same baselines fell to 25.1–36.4%, so these cues belong to the development collection and do not carry over.

![Figure 4](figures/fig4_shortcut_baselines.png)

**Figure 4.** Accuracy of baselines that cannot see a lesion, on the development photos (grouped folds; error bars are 95% bootstrap intervals) and on the external FMD collection. The dashed line marks chance for three classes.

The body-part tag is tied to the class: no body/skin photo is FMD (0 of 896), and 588 of 1,152 mouth/head photos are FMD. When the class of a photo was not the most common one for its body part (912 photos), accuracy under grouped folds was 83.6–89.8%, against 88.4–95.4% for the other 1,405 photos.

The networks differed in how they reacted to changed photos (Table S3). Shuffling image blocks reduced grouped-fold accuracy to 53.9–62.8% for the three convolutional mobile and residual networks but only to 78.1% for ConvNeXt-T and 88.0% for DeiT-S, which suggests that the latter two rely more on local texture and colour than on overall layout.

{{R}}When the networks were trained on photos cropped to the animal or lesion, external accuracy changed from XX% to XX%. On XX photos with a lesion box drawn by a veterinarian, XX% of the saliency mass of the networks fell inside the box.{{/R}}

### 4.6. External Collection and Vet-Reviewed Photos

On the 232 external FMD photos, accuracy was 53.3–60.0% (Table 2), and 33.5–41.8% of these FMD photos were called healthy. Because this collection has one class, it shows that FMD recall drops sharply on another source, but it cannot show how the classes are confused. {{R}}On the three-class external test (XX photos), accuracy was XX–XX% and the miss rate XX–XX% (Table SX).{{/R}}

On the 199 vet-confirmed photos, grouped-fold accuracy against the veterinarian's diagnosis was 87.4–95.3%. The veterinarian changed the label of 4.5% of these photos.

### 4.7. Size and Speed

Table 3 lists size and speed on the training machine. These are not phone measurements. {{R}}On a [phone model], EfficientNet-B0 and MobileNetV4-M took XX and XX ms per photo.{{/R}}

**Table 3.** Model size and speed (224 × 224 input; CPU of the Kaggle machine, one thread).

| Model | Parameters (M) | GFLOPs | CPU time per photo (ms) | Grouped-fold accuracy (%) |
|---|---|---|---|---|
| EfficientNet-B0 | 4.0 | 0.40 | 51 | 92.8 |
| MobileNetV4-M | 8.4 | 0.84 | 45 | 86.5 |
| DeiT-S | 21.7 | 4.25 | 112 | 92.3 |
| ResNet-50 | 23.5 | 4.11 | 126 | 91.8 |
| ConvNeXt-T | 27.8 | 4.47 | 134 | 92.8 |

### 4.8. Public Collections and a Published Recipe

{{R}}In XX public collections used by earlier studies, XX–XX% of the photos belonged to a copy group, and random folds scored XX–XX points higher than grouped folds (Table X). Re-running the recipe of [2] on its own collection gave XX% with the published random split and XX% with grouped folds.{{/R}}

## 5. Discussion

**Size of the effect.** In this collection, copies added 3 to 5.5 accuracy points. That is smaller than the 10-point gap between fixed-split and cross-validated scores reported for another cattle collection [7,8], and it should not be carried over to other collections as a fixed correction: the effect depends on how many test photos have a copy (here 45%) and on how well the network does without one. The per-photo result is more general. A photo with a copy in training was almost always answered correctly, whatever the model. The expected inflation of a split can therefore be estimated before training the leaky model: it is at most the share of leaked test photos multiplied by the error rate of the grouped-fold model on those photos. For our five networks this bound was 3.6, 4.3, 3.3, 7.2 and 3.6 points (EfficientNet-B0, ResNet-50, ConvNeXt-T, MobileNetV4-M, DeiT-S), against measured values of 3.3, 3.6, 3.2, 5.5 and 3.6. {{R}}The same estimate predicted XX–XX points for the public collections of Section 4.8, against XX–XX measured.{{/R}}

**Cause.** Three results point the same way. The gain is absent on photos without a copy, it is present for every copy type, and it grows with the number of planted copies. The planted-copy test also rules out the idea that random folds are merely easier for some other reason.

**Hashing is not enough.** Similar copies, found only by the embedding search, made up 18% of the photos and added 4 to 12.5 points on those photos. An audit that uses file or image hashes alone would have left most of this in place.

**Smaller networks gain more.** MobileNetV4-M had the lowest clean accuracy and the largest inflation, so a leaky test narrows the apparent gap between small and large models. Comparisons of lightweight models for field use are affected most.

**Removing copies does not make the score trustworthy on its own.** After grouping, lesion-free cues still reached 60–66% on the development photos, and accuracy on another collection was 53–60%. This agrees with the external and thumbnail results of Valerio and Ticona [1]. We also found that the external collection shared 109 photos with the development collection. An "external" set drawn from the same web sources should be checked for copies in the same way as the folds.

**Recommendations.** (1) Link exact, near and similar copies before splitting, and split by copy group. (2) Report the share of test photos with a copy in training. (3) Never augment before splitting. (4) Report a lesion-free baseline next to the model. (5) Test on another collection after removing its overlap with the development data. (6) Report the miss rate for diseased animals, not accuracy alone.

### Limitations

- {{R}}One development collection and one training recipe were used; the size of the inflation may differ elsewhere. [Remove or soften after Section 4.8 is done.]{{/R}}
- {{R}}The external test has FMD photos only and 232 photos; no external LSD or healthy photos were available in this run. [Remove after the three-class external test.]{{/R}}
- Labels come from collection folders. Only 199 photos were confirmed by one veterinarian, who saw a suggested diagnosis. {{R}}[Update after the second, blind rater.]{{/R}}
- The similarity threshold of 0.93 may join different photos of one scene or miss a strong crop; results at 0.90 and 0.96 are given, and {{R}}a hand check of the links is reported in Section 3.2.{{/R}}
- {{R}}No lesion outlines were available, so the "centre hidden" control is only a rough test of whether the lesion is used. [Remove after the lesion-box check.]{{/R}}
- {{R}}Speed was measured on a server CPU, not on a phone. [Remove after phone timing.]{{/R}}

## 6. Conclusions

In a public three-class collection of cattle photos, half of the photos had a copy, and random cross-validation scored 3.2 to 5.5 points higher than copy-grouped cross-validation for five fine-tuned networks. The gain was confined to photos with a copy and could be reproduced by planting copies. With copies grouped, accuracy was 86.5–92.8% on the development collection and 53.3–60.0% on FMD photos from another collection. Reported accuracy for FMD and LSD photo classifiers should be accompanied by a copy audit, a grouped split and an external test.

**Supplementary Materials:** Table S1: literature search and study table; Table S2: copy groups at three thresholds; Table S3: accuracy on changed test photos; Table S4: full metrics per model and protocol.

**Author Contributions:** [TODO, CRediT roles.]

**Funding:** [TODO: "This research received no external funding." if true.]

**Institutional Review Board Statement:** Not applicable. The study used existing photo collections and involved no live animals. [TODO: confirm with the journal's wording.]

**Data Availability Statement:** The copy groups, fold assignments, training configuration, per-run predictions and result tables {{R}}are available at [public repository and DOI, to be created at release].{{/R}} The photos belong to the original collections [28,29].

**Acknowledgments:** [TODO: veterinarian who reviewed the photos, if they agree to be named.] During the preparation of this work the authors used Claude (Anthropic; models Fable 5.2 and Opus 5.5, December 2026) to help write the analysis code and to draft the text. The authors reviewed and edited all output and take full responsibility for the content.

**Conflicts of Interest:** The authors declare no conflicts of interest. [TODO: confirm.]

## References

*Numbered in MDPI style. Entries 1–17 were checked on 2026-12-08 (see `literature_table.md` for how far each was read). Entries 18–27 are standard references written from memory; check every field in a reference manager before submission. Author lists marked "et al." must be completed.*

1. Valerio, [TODO initials]; Ticona, [TODO initials]. Classification of Foot-and-Mouth and Lumpy Skin Disease in Cattle Using Frozen Pretrained Encoders: A Comparison of Convolutional and Transformer Architectures. *Vet. Sci.* **2026**, *13*, 962. https://doi.org/10.3390/vetsci13090962
2. Senthilkumar, C.; et al. Early Detection of Lumpy Skin Disease in Cattle Using Deep Learning—A Comparative Analysis of Pretrained Models. *Vet. Sci.* **2024**, *11*, 510. https://doi.org/10.3390/vetsci11100510
3. Saqib, S.M.; et al. Lumpy skin disease diagnosis in cattle: A deep learning approach optimized with RMSProp and MobileNetV2. *PLoS ONE* **2024**. https://doi.org/10.1371/journal.pone.0302862
4. Saha, D.K.; et al. Extensive investigation of CNN designs for diagnosis of lumpy skin disease in dairy cows. *Heliyon* **2024**. https://doi.org/10.1016/j.heliyon.2024.e34242 [TODO: check title wording]
5. Mujahid, M.; et al. Prediction of lumpy skin disease virus using customized CBAM-DenseNet-attention model. *BMC Infect. Dis.* **2024**. https://doi.org/10.1186/s12879-024-10032-9
6. Pal, [TODO]; et al. Deep learning system for detection and classification of lumpy skin disease. *Vet. Med. Sci.* **2025**. https://doi.org/10.1002/vms3.70664 [TODO: full title]
7. Senussi, [TODO]; et al. Robust multi-class lumpy skin disease diagnosis for practical livestock applications. *Sci. Rep.* **2026**, *16*, 26662. https://doi.org/10.1038/s41598-026-66229-2
8. Senussi, [TODO]; et al. LANet: A Lesion-Aware Global–Local Network for Multi-Class Cattle Lumpy Skin Disease Classification. *Vet. Sci.* **2026**, *13*, 1208. https://doi.org/10.3390/vetsci13111208
9. Rao, [TODO]; et al. Empowering Rural Livestock Health: AI-Powered Early Detection of Cattle Diseases. *AI* **2026**, *7*, 137. https://doi.org/10.3390/ai7040137
10. Ayon, [TODO]; et al. Simultaneous Detection of LSD and FMD in Cattle Using Ensemble Deep Learning. *arXiv* **2026**, arXiv:2601.12889.
11. Ubaidullah, [TODO]; et al. Adaptive Hybrid Optimizer based Framework for Lumpy Skin Disease Identification. *arXiv* **2026**, arXiv:2601.01807.
12. AlZubi, A.A.; et al. Lumpy Skin Disease Detection in Cattle by a Robust Approach using Advanced Convolutional Neural Networks. *Indian J. Anim. Res.* **2024**, *58*(12). https://doi.org/10.18805/IJAR.BF-1793 [TODO: read in full; currently checked from the first part of the publisher page]
13. Kapoor, S.; Narayanan, A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* **2023**, *4*, 100804.
14. Barz, B.; Denzler, J. Do We Train on Test Data? Purging CIFAR of Near-Duplicates. *J. Imaging* **2020**, *6*, 41.
15. Recht, B.; Roelofs, R.; Schmidt, L.; Shankar, V. Do ImageNet Classifiers Generalize to ImageNet? In Proceedings of the 36th International Conference on Machine Learning, PMLR 97, 2019; pp. 5389–5400.
16. Bussola, N.; Marcolini, A.; Maggio, V.; Jurman, G.; Furlanello, C. AI Slipping on Tiles: Data Leakage in Digital Pathology. In *ICPR 2021 Workshops*; LNCS 12661; Springer, 2021; pp. 167–182. https://doi.org/10.1007/978-3-030-68763-2_13
17. Zech, J.R.; et al. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. *PLoS Med.* **2018**, *15*, e1002683. https://doi.org/10.1371/journal.pmed.1002683
18. Geirhos, R.; et al. Shortcut learning in deep neural networks. *Nat. Mach. Intell.* **2020**, *2*, 665–673.
19. Tan, M.; Le, Q. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. In Proceedings of ICML, 2019.
20. He, K.; Zhang, X.; Ren, S.; Sun, J. Deep Residual Learning for Image Recognition. In Proceedings of CVPR, 2016; pp. 770–778.
21. Liu, Z.; et al. A ConvNet for the 2020s. In Proceedings of CVPR, 2022.
22. Qin, D.; et al. MobileNetV4: Universal Models for the Mobile Ecosystem. In Proceedings of ECCV, 2024.
23. Touvron, H.; et al. Training data-efficient image transformers & distillation through attention. In Proceedings of ICML, 2021.
24. Wightman, R. PyTorch Image Models (timm). GitHub repository, 2019. https://github.com/huggingface/pytorch-image-models
25. Oquab, M.; et al. DINOv2: Learning Robust Visual Features without Supervision. *Trans. Mach. Learn. Res.* **2024**.
26. McNemar, Q. Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika* **1947**, *12*, 153–157.
27. Holm, S. A simple sequentially rejective multiple test procedure. *Scand. J. Stat.* **1979**, *6*, 65–70.
28. [TODO: authors]. [TODO: title of the FMD cattle image set]. Zenodo, record 7779246. https://doi.org/10.5281/zenodo.7779246 [TODO: open the record and copy the citation]
29. [TODO: authors]. CowHealth-6K. Kaggle. [TODO: URL, version, access date]
