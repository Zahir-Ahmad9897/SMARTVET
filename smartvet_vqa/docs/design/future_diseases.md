# Future diseases: camera-detectable animal diseases for SmartVet adaptation

**Purpose.** Catalogue of diseases whose signs are visible in an ordinary photograph, so that the SmartVet architecture (shared encoder and decoder, per-domain sign vocabulary, sign head, projector adapter and LoRA) can later be retrained for them. For each species the table lists the disease, the visible signs a camera can capture, the photo view needed, the public image data found on 28 November 2026, and the status of published image-AI work.

**How to read the status columns.**
- *Public data*: counts and licences read from the dataset page or from the paper that used the data (VERIFIED), or "none found" after searching Kaggle, Zenodo, Mendeley Data, Roboflow Universe and Hugging Face. "UNVERIFIED" means a page could not be opened.
- *Published image-AI*: whether a peer-reviewed photo-based deep-learning paper exists (2021 to 2026). Details and URLs are in `research_notes/Hardware friendly veterinary VLM design/veterinary_ai_literature_and_datasets.md`.
- *Visible signs* are summarised from general veterinary references and are REASONED INFERENCE until a veterinarian reviews them for the sign vocabulary (FR-DAT-08). They are not a diagnostic standard. Several of these diseases are notifiable to WOAH; an app must always route suspected cases to a veterinarian and the livestock department.

**Readiness grades.** A = public data of at least 300 images per class with a research licence exists; B = public data exists but is small, binary or unverified; C = no public image data, the team must collect photos with a veterinarian.

---

## 1. Cattle and water buffalo

| Disease | Visible signs a camera can capture | View | Public data (28 Nov 2026) | Published image-AI | Grade |
|---|---|---|---|---|---|
| Lumpy skin disease (LSD) | Firm round skin nodules 2 to 5 cm, scabs and sit-fasts, swollen legs or brisket, nasal and ocular discharge | Body, head, legs | Mendeley w36hpf86j2: 324 LSD / 700 normal, CC BY 4.0. Zenodo 11003967: 1,019 (697 normal / 231 mild / 91 severe), CC BY 4.0. Kaggle devang03mgr: 1,207 lumpy, ODbL, about 380 unique after de-duplication. | 10 or more papers; only one with grouped folds and an external test (Valerio and Ticona 2026, Vet Sci 13(9):962) | A (current project) |
| Foot-and-mouth disease (FMD) | Vesicles and erosions on tongue, gums and dental pad, drooling, lesions at coronary band and interdigital space, lameness posture, teat lesions | Mouth, feet, teats | Zenodo 7779246: about 380 images, CC BY 4.0. Kaggle devang03mgr: 746, ODbL, about 144 unique after de-duplication. EuFMD Lesion Library: browse only, not a bulk dataset. | 2 to 3 papers, no external test except Valerio and Ticona 2026 | A (current project, small after de-duplication) |
| Infectious bovine keratoconjunctivitis (pink eye, IBK) | Ocular discharge, blepharospasm, corneal opacity or ulcer, conjunctival redness | Eye close-up, head | No confirmed public set. Abalo 2026 (arXiv 2609.23714): 408 images, no availability statement. Xiao 2026 thesis: 3,800 photos, release unconfirmed. Roboflow `abson/cattle_eye-glxxd`: CC BY 4.0, counts unreadable. | 3 field studies (Gupta 2023 muzzle photos, proprietary; Xiao 2026 thesis; Abalo 2026 preprint) | C |
| Mastitis (clinical) | Swollen, red or asymmetric udder quarter, teat lesions, abnormal milk in a container | Udder, teat, milk sample | CowHealth-6K `Mastitis/mastitis`: 170 images, CC0 (too few). | Almost all published work uses thermal cameras, not RGB photos | C |
| Dermatophilosis (rain scald) | Crusty, paintbrush-like matted hair tufts, scabs along back and flanks | Body, back | None found | None dedicated; appears only as a minority class in one mixed set | C |
| Ringworm (dermatophytosis) | Circular grey crusted hairless patches, often head and neck | Head, neck, body | None found | None found for cattle | C |
| Papillomatosis (warts) | Cauliflower-like growths on head, neck, teats | Head, neck, teats | None found | None found | C |
| Photosensitisation | Reddened, crusting, peeling skin on unpigmented areas, muzzle, teats | Body, muzzle | None found | None found | C |
| Besnoitiosis | Thickened, wrinkled hairless skin, scleral cysts | Body, eye | None found | None found | C |
| Digital dermatitis and foot rot | Raw or proliferative heel lesion, swollen interdigital space, lameness posture | Foot (hind), hoof | None public; Dwivedi 2025 single-farm set not released | YOLOv5s phone app, Transl Anim Sci 2025 (iOS 20 ms, Android 55 ms) | C |
| Bloat, body condition, lameness scoring | Distended left flank, body condition score, gait or stance | Side or rear view, video | None in scope | Mostly video or depth camera | C |

## 2. Sheep and goats

| Disease | Visible signs | View | Public data | Published image-AI | Grade |
|---|---|---|---|---|---|
| Sheep pox and goat pox | Papules and pustules on lips, nostrils, eyelids, udder, inner thighs and other wool-free skin, scabs | Head, udder, inner legs | None found (search of Kaggle, Zenodo, Mendeley, Roboflow, Hugging Face) | Only one histopathology paper (lung sections), no photo paper | C |
| Peste des petits ruminants (PPR) | Ocular and nasal discharge, erosions on gums and tongue, crusting around muzzle, diarrhoea staining | Head, mouth, hindquarters | None found | None found | C |
| Contagious ecthyma (orf) | Proliferative scabby lesions on lips and nostrils, teats, coronary band | Mouth, teats, feet | Roboflow `pooja-tukaram-gawari/goat-disease-prediction` lists an orf-like class and caseous lymphadenitis; counts UNVERIFIED (page blocked) | None found | B (unverified) |
| Caseous lymphadenitis | Swollen or ruptured lymph nodes under jaw, neck, shoulder | Head and neck | Same Roboflow set as above, UNVERIFIED | None found | B (unverified) |
| FMD in small ruminants | Milder mouth and foot lesions than cattle, lameness | Mouth, feet | None found | None found | C |
| Pink eye (infectious keratoconjunctivitis) | Ocular discharge, corneal opacity | Eye | None confirmed; a comparative cattle and goat eye study exists at scientific.net (EH vol 27 p 771) but could not be opened | UNVERIFIED | C |
| Anaemia (FAMACHA conjunctiva colour) | Pale conjunctiva | Lower eyelid pulled down | Siddique 2025 (Vet Parasitol 338:110525) collected 4,700 goat conjunctiva photos; public release not confirmed | CNN 97.8%, but image-level split with several photos per animal | C |
| Mange (sarcoptic, psoroptic) | Hair loss, crusting, thickened skin, wool loss | Body, head, ears | None found for sheep or goats | None found | C |
| Bluetongue | Swollen blue tongue, facial oedema, nasal discharge, coronitis | Head, mouth, feet | None found | None found | C |
| General "healthy versus unhealthy" goat | Mixed signs | Any | Kaggle `kartikeybartwal/dataset`: 446 healthy / 488 unhealthy, Apache 2.0, no disease labels, provenance unknown | None peer reviewed | B (binary only) |

## 3. Camels

| Disease | Visible signs | View | Public data | Published image-AI | Grade |
|---|---|---|---|---|---|
| Camel pox | Papules, vesicles, pustules and scabs on lips, nostrils, eyelids, neck, udder | Head, neck, udder | Roboflow `a-yvu44/camel-disease-1`: 54 images across 7 classes, CC BY 4.0 (far too small) | Only an unpublished Jimma University MSc thesis (3,682 field images, data not released) | C |
| Sarcoptic mange | Hair loss, thickened crusted skin, often head, neck, flanks and legs | Body, head | Same 54-image Roboflow set | Same thesis | C |
| Dermatophilosis and ringworm | Crusts and hairless patches | Body | None found | None found | C |
| Contagious ecthyma (orf) in camels | Scabby lesions on lips and nostrils | Mouth | None found | None found | C |
| Camel eye infection | Discharge, opacity | Eye | Same 54-image Roboflow set | None found | C |

## 4. Horses and donkeys

| Disease | Visible signs | View | Public data | Published image-AI | Grade |
|---|---|---|---|---|---|
| Equine recurrent uveitis and other eye disease | Corneal cloudiness, miosis, tearing, blepharospasm | Eye close-up | LMU Munich training set (2,346 photos) not public; 40-image evaluation set CC BY-SA, access UNVERIFIED | May 2022 (Equine Vet J 54:847) MobileNetV2 96.66% validation; Scharre 2025: AI 93% versus equine vets 76% on 40 photos | C (strong precedent, no data) |
| Rain scald (dermatophilosis) | Matted crusts along back and rump | Body | None found | None found | C |
| Ringworm | Circular hairless crusted patches | Body | None found | None found | C |
| Sarcoids and skin tumours | Nodular, fibroblastic or verrucous growths, often head, girth, groin | Body, head | None found | None found | C |
| Mud fever (pastern dermatitis) | Scabs and swelling on lower legs | Lower legs | None found | None found | C |
| Sweet itch (insect hypersensitivity) | Mane and tail rubbing, hair loss | Neck, tail | None found | None found | C |
| Laminitis stance and lameness | Rocked-back stance, gait | Side view, video | None in scope | Video-based pose estimation papers (Animals 2023) | C |
| Wounds and hoof problems | Hoof cracks, abscess tracks, thrush | Hoof | None found | None found | C |

## 5. Dogs

| Disease | Visible signs | View | Public data | Published image-AI | Grade |
|---|---|---|---|---|---|
| Bacterial dermatosis (pyoderma) | Pustules, crusts, epidermal collarettes, hair loss | Skin close-up | Kaggle `yashmotiani/dogs-skin-disease-dataset`: 97 bacterial / 137 fungal / 119 healthy / 90 hypersensitivity, CC0; author warns of flaws | Several small-dataset CNN papers; Taranum 2026 (Open Vet J) MobileNetV2 nine skin and eye classes | B |
| Fungal infection (ringworm, Malassezia) | Circular hairless lesions, greasy or scaly skin | Skin | Same Kaggle set, 137 images | Same | B |
| Hypersensitivity or allergic dermatitis | Redness, excoriation, hair loss on belly, paws, ears | Skin, paws | Same Kaggle set, 90 images | Same | B |
| Mange (demodectic, sarcoptic) | Patchy hair loss, crusting, thickened skin | Body, face | Kaggle `smadive/pet-disease-images`: Mange in Dog 71 images, Apache 2.0 (page claims more than the files show) | Small CNN papers | B |
| Hot spots (acute moist dermatitis) | Wet, red, hairless patch | Skin | Same Kaggle set, 91 images | Small CNN papers | B |
| Eye disease (conjunctivitis, cataract, corneal ulcer, cherry eye) | Redness, discharge, cloudiness, visible third eyelid | Eye close-up | Kaggle `qdqdeqsaaa/eye-diseases-in-dogs`: 1,518 YOLO images, CC BY-SA 4.0, class names unreadable; Roboflow dog and cat eye sets, counts UNVERIFIED | Ulcerative keratitis CNN (2019); Taranum 2026 | B (classes to verify) |
| Ear infection (otitis externa) | Red canal, dark discharge, head tilt | Ear | Kaggle `smadive`: ear folders 60 to 70 images | None peer reviewed found | B |
| Ticks, fleas, flea allergy | Visible parasites, flea dirt, tail-base hair loss | Skin | None found at scale | None found | C |
| Dental disease | Tartar, gingivitis, broken teeth | Open mouth | None found | None found | C |
| Body condition and lameness | Silhouette, stance | Side view, video | None in scope | Video work only | C |

## 6. Cats

| Disease | Visible signs | View | Public data | Published image-AI | Grade |
|---|---|---|---|---|---|
| Ringworm (dermatophytosis) | Circular scaly hairless patches, often head and paws | Skin | Kaggle `smadive`: Ringworm in Cat 67 images; Roboflow feline skin set (1,543 images, six classes) counts UNVERIFIED | Indonesian MobileNetV2 papers on 1,543 and 1,600 Roboflow images, accuracies not read from full text | B |
| Scabies (notoedric mange) | Thick crusts on ear edges, face, neck | Head, ears | Kaggle `smadive`: Scabies in Cat 78 images | Same | B |
| Flea allergy dermatitis and miliary dermatitis | Small crusts along back, hair loss | Back, tail base | Roboflow feline set, UNVERIFIED | Same | B |
| Eye disease (conjunctivitis, corneal ulcer, cataract, herpesvirus keratitis) | Redness, discharge, cloudiness, squinting | Eye close-up | Kaggle `smadive`: Eye Infection in Cat 84 images; Roboflow `social-code-llc/cats-eyes-sickness-classification` CC BY 4.0, counts UNVERIFIED | No cat-specific smartphone-photo paper found | B |
| Ear mites (otodectic mange) | Dark crumbly discharge, scratching wounds | Ear | Kaggle `smadive`: Ear Mites in Cat 67 images | None found | B |
| Dental and oral disease (stomatitis, gingivitis) | Red gums, ulcers, tartar | Open mouth | None found | None found | C |
| Abscesses and wounds | Swelling, discharge, matted fur | Any | None found | None found | C |

## 7. Poultry (not a target species, listed because public data and strong precedents exist)

| Disease | Visible signs | View | Public data | Published image-AI | Grade |
|---|---|---|---|---|---|
| Coccidiosis, salmonella, Newcastle (faecal images) | Faecal colour, blood, consistency | Droppings | Zenodo and Roboflow poultry faecal sets; FecalFed 2026 found 46.9% duplicates when merging them | Multiple papers, including a PCR-confirmed Tanzanian lineage (Poultry Science 2025) | A (different modality) |
| Fowl pox | Scabs on comb, wattles, eyelids | Head | None at scale | None found | C |

---

## 8. What this means for the adaptation plan

1. **Only cattle LSD, FMD and healthy** currently have public photo data above 300 images per class. After near-duplicate removal, FMD shrinks to roughly 144 to 250 unique images, so even the current domain is small.
2. **Dog and cat skin and eye disease** are the only other species with public data, but every class is between 57 and 137 images, licences vary (CC0, Apache 2.0, CC BY-SA), and class names in the largest eye set are unverified. A dog or cat adaptation experiment would be a few-shot study, not a 300-per-class study.
3. **Sheep, goat, camel and horse** diseases have essentially no public photo data and no peer-reviewed photo-AI papers. These are genuine research gaps, but entering them requires a field photo collection with a veterinarian, an animal-level identifier per photo, a photo protocol (view, distance, lighting) and consent and licence records from the start.
4. **Pink eye in cattle** has three recent field studies and no public dataset. It is the most natural next cattle domain because the eye view is absent from the current data, which also breaks the current view shortcut.
5. For any new domain the SmartVet code requires only: a source folder with labels, a licence record, a sign vocabulary JSON reviewed by a vet, and a configuration entry (FR-DAT-12, FR-MOD-08). The encoder and decoder weights stay frozen; the sign head, projector adapter and LoRA are trained per domain.

## 9. Recommended photo-collection protocol for new domains (TARGET)

- Record animal ID, farm or owner ID, date, device, and view for every photo; never split by image, always by animal.
- Capture the same views for healthy and diseased animals (for example healthy eyes as well as pink-eye eyes), so no class is identifiable by view alone.
- Capture at least two views per animal and one close-up of the lesion plus one wider shot.
- Have a veterinarian record the sign checklist and a confidence level at capture time; record laboratory confirmation where available and keep "clinical impression" and "confirmed" as separate reference standards.
- Obtain written permission for research use and state the licence before any upload.
- Target at least 300 unique animals per class for a confirmatory study; fewer animals is a pilot and must be labelled as such.

Sources for every dataset count and paper are listed with URLs in `research_notes/Hardware friendly veterinary VLM design/veterinary_ai_literature_and_datasets.md`.
