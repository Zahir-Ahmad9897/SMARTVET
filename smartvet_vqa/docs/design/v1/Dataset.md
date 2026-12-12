# SmartVet dataset engineering and data dictionary

The generation notebook transforms CowHealth-6K folder-labelled images into a dataset for LSD, FMD and Healthy cattle photo research. The local cache includes a subsequent screening and correction pass. The archived dataset and current local cache may represent different revisions.

## Generation workflow

| Notebook step | Inputs and operation | Output |
| --- | --- | --- |
| 1–4 | Prepare the Kaggle environment, attach CowHealth-6K, scan supported images and map folder labels and regions. Drop Mastitis. | Labelled image paths and source counts |
| 5 | Hash original and mirrored images, group matches within six bits, drop cross-class conflicts and apply the default cap of 800 per class while preserving groups. | Curated records, stable path-derived ordering, and `phash_cache.json` |
| 6–7 | Load Qwen3-VL-8B-Instruct. Assemble the label, region hint, class-specific KB, question plan and structured output request. | Batched image and text inputs |
| 8–9 | Parse and validate output. Require at least eight valid planned QA items per record by default and retry invalid records. Save after each batch, sync remotely on the 15-minute default schedule and fall back to single images on batch OOM. | `raw_generations_v2.jsonl` with raw output, parsed data and validation problems |
| 10–12 | Inspect a sample gallery. Add template QA. Assign groups to class-stratified train, validation and test splits. | HTML gallery, flat CSV and JSONL, conversation files, KB JSON, statistics and review sample |
| 14–16 | Package images, relative-path conversations, CSV tables and an optional Excel workbook and ZIP. Publish the dataset splits, extras and dataset card when credentials are available. | `vet_vqa_package`, private dataset and optional transfer artifacts |

The teacher requests ten QA pairs and a structured assessment. For LSD and FMD, image QA cover diagnosis, visible signs, location, morphology and severity. Knowledge QA cover differential, cause and transmission, treatment and care, prevention and control, and farmer action. Healthy image QA cover diagnosis, visible signs, lesion check, body region and image quality. Healthy knowledge QA cover differential, early warning, prevention and control, biosecurity and farmer action. The assessment is stored as `full_assessment`. Templates include one multiple-choice item, two yes/no items and one region item when the region is mouth, foot or skin.

## Running generation

Use [smartvet.ipynb](../smartvet.ipynb) with the CowHealth-6K dataset mounted and the GPU enabled. The reference configuration uses two T4s, fp16, batch size 8 and a maximum image side of 640 pixels. Start with a small `LIMIT` to check loading, generation and validation. Reset `LIMIT` for the full run and use a committed Kaggle run for long jobs. Supply `HF_TOKEN` through Kaggle Secrets with access to the intended dataset and checkpoint repositories.

- If the source directory is missing, check the mounted dataset and `DATA_DIR`.
- If model loading exhausts memory, restart the kernel and check `USE_4BIT`. If generation exhausts memory, reduce `BATCH_SIZE`.
- If replies are truncated and JSON parsing repeatedly fails, inspect the raw checkpoint entries and review `MAX_NEW_TOKENS`.
- Preserve input order and the same curation settings when resuming. IDs depend on the sorted input inventory. A changed inventory can invalidate a checkpoint join.

## Local dataset baseline

| Measure | Value |
| --- | ---: |
| Valid / targeted images | 2,317 / 2,346 |
| Train / validation / test | 1,859 / 234 / 224 |
| LSD / FMD / Healthy | 800 / 745 / 772 |
| Good / fair / poor image quality | 1,424 / 675 / 218 |
| QA rows | 33,068 |
| Image / knowledge / report / template QA | 11,556 / 11,446 / 2,315 / 7,751 |

Counts come from the [local image metadata](../cache/per_image.csv), [QA cache](../cache/vqa_all.csv) and the generation baseline in the [Word SRS](SmartVet_SRS.docx). The baseline success rate is 98.8%. Generation acceptance measures validator success.

## Data dictionary

| Artifact | Fields and conventions |
| --- | --- |
| `cache/per_image.csv` | `id` is the image key. `image_file` is the package-relative path and `original_path` is source provenance. `split`, `disease`, `region` and `image_quality` describe the record. `visible_findings`, `diagnosis`, `vet_assessment` and `n_qa` summarize it. |
| `cache/vqa_all.csv` | `image_file`, `original_path`, `disease`, `region` and `split` connect a QA row to the image. `type` is the planned topic or template, `kind` is image, knowledge, report or template, and `source` is model or template. The content columns are `question`, `answer`, `ref_id` and `reference`. |
| `cache/{train,validation,test}.parquet` | One row per image with `image`, `id`, `disease`, `region`, `image_quality`, `visible_findings`, `qa`, `messages` and `full_assessment`. The image field can carry bytes. Messages carry system, user and assistant roles. |
| `cache/knowledge_base.json` | Export with `sources`, class-specific `facts` and `qa_plan`. Source IDs include `WOAH-LSD`, `FAO-LSD`, `MERCK-LSD`, `WOAH-FMD`, `FAO-FMD`, `MERCK-FMD` and `MERCK-GEN`. Generation defines the KB in the notebook. |
| Checkpoint | One result per image or retry attempt. Includes image identity, raw response, validity and problems. Do not reuse IDs across changed input inventories. |
| Correction artifacts | `vqa_reviewed.csv` adds review and training-action fields. `vqa_changes.json` contains answer changes and image hold flags. `vqa_changed_answers.csv` lists changed answers. `*_original_before_review.*` files preserve the earlier exports. |

CSV uses `val` and Hugging Face or Parquet use `validation` for the validation split. Knowledge QA should use one KB source ID. Reports can use multiple IDs. Image and template QA can have an empty source ID.

## Screening and correction workflow

The [change log](../outputs/smartvet_vqa_validation/vqa_changes.json) records 2,317 thumbnail-screened images, 247 edited answers across 203 images and 434 images with one or more hold flags. The [audit](../outputs/smartvet_vqa_validation/validation_audit.json) records 350 exact decoded-pixel duplicate groups within splits and zero exact groups spanning splits. These are image audit results. The change log records zero independently scored before/after pairs.

The [sync script](../outputs/smartvet_vqa_validation/save_review.py) rewrites the working CSV, Parquet and review artifacts from the review inputs and backup snapshots. It updates QA answers, matching assistant turns and related summary fields. Treat it as a dataset mutation. Preserve row order and keep the cache, snapshots and change log together. Confirm row counts and identities after any new sync. Hold flags guide review and do not automatically remove rows from training exports. Portal decisions are stored separately.

The main data risks are label-conditioned explanations, class-linked photo views, unsuitable or labelled imagery, duplicate content and KB facts awaiting veterinary verification. Resolve holds and review a balanced sample before training on a curated release. Record the source licence and dataset revision before distributing it.
