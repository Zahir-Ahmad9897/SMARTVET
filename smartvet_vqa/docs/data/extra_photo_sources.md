# Extra photo sources for the VQA set (searched 2026-12-11)

Status: search only. No set was downloaded and no copy cross-check was run. Roboflow Universe pages could not be opened
(bot check), so Roboflow numbers come from search snippets and are UNVERIFIED.

| Source | Photos | Classes | Licence | Origin | Decision |
|---|---|---|---|---|---|
| Mendeley `ggpwpscjvm` v1 (DOI 10.17632/ggpwpscjvm.1), field benchmark FMD-LSD | 1,683 | FMD 247, LSD 476, Healthy-FMD 268, Healthy-LSD 692 | CC BY 4.0 | phone photos by field technicians, Cumilla, Bangladesh, Jun-Dec 2025 (page read) | first to cross-check; best candidate |
| arXiv 2601.12889 dataset | 10,516 (1,500 synthetic) | fmd-foot, fmd-mouth, lsd-skin + healthy | not stated | 18 farms, India/Brazil/USA (paper claim) | no download link found; do not plan on it |
| Mendeley `w36hpf86j2` Lumpy Skin Images | 1,024 | lumpy 324, normal 700 | not checked | Univ. of Jammu, 256x256 PNG | same counts as `kaggle_lumpy_1024` already in notebook 08: very likely the same set, add nothing |
| Roboflow `mdzillur-rahaman-rohan/cattle_disease-detection` | 3,294 (snippet) | lumpy skin, mouth disease, infected foot, healthy, mouth normal | CC BY 4.0 (snippet) | unknown; same class names as several re-uploads | cross-check only; expect many copies of our photos |
| Roboflow `moaz-ahmen/foot-and-mouth-disease-mfuiw` | 520 (snippet) | FMD | unknown | unknown | cross-check; FMD is our smallest class |
| Roboflow `lsdv-detection/lsdv-detection` | about 4.2k (snippet) | unknown | unknown | unknown | check page by hand first |
| Hugging Face | - | - | - | - | no public FMD/LSD cattle photo set found (only symptom tables and tiny sets) |

Rules before adding any source: licence allows reuse; one whole source stays out as external test; copy rule (similarity >= 0.93)
across all sources; drop Roboflow augmented versions (use the raw version); labels are UNVERIFIED until the vet checks them.
