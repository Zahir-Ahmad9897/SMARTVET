# SmartVet veterinarian review portal

The Next.js portal lets reviewers inspect SmartVet’s local research dataset and record judgements about photos and generated answers. Run it from [smartvet-doctor-ui](../smartvet-doctor-ui).

## Start the portal

The workspace was inspected with Node.js 22.23.3, pnpm 12.11.2 and Python with PyArrow 25.0.1. The package manifest pins the pnpm version.

```powershell
python -m pip install pyarrow
Set-Location smartvet-doctor-ui
pnpm.cmd install --frozen-lockfile
pnpm.cmd dev --hostname 127.0.0.1
```

Open `http://127.0.0.1:3000`. The commands assume you start in the workspace root. Use `pnpm` in shells where the Windows `.cmd` suffix is unnecessary. Use `pnpm.cmd build` and `pnpm.cmd start --hostname 127.0.0.1` for a local production-mode run.

The app expects `../cache/per_image.csv`, `../cache/vqa_all.csv`, the split Parquet files and `../extract_image.py`. Historical changes are optional and come from `../outputs/smartvet_vqa_validation/vqa_changes.json`. The process must be able to write `data/` and `../cache/images/`. If the photo endpoint returns an SVG placeholder, check the ID, the split Parquet files and that the `python` command imports PyArrow.

## Review a case

1. Enter your name and optional title in the session dialog.
2. Browse by split, disease, review status or correction flag. Search by ID, region, findings or diagnosis, or jump to an ID in the filtered set.
3. Inspect the photo with zoom, pan, rotation, brightness and contrast controls. Compare the generated assessment with what is visible.
4. Open **VQA Pairs** to read questions, answers and references and assign QA verdicts. Use **ChatGPT Changes** to inspect previous wording, revised text and the reason for edits. Review hold flags before accepting a case.
5. Record an accepted, rejected or flagged image verdict, rejection reasons when applicable and clinical notes. Use the stats dialog to monitor image-level progress and export the review records.

The left/right arrows or P/N navigate between images. A, R and F save an accepted, rejected or flagged verdict. The R shortcut saves immediately and uses `wrong_diagnosis` when there is no existing rejection reason. Use the decision panel to choose the reason and enter notes before saving.

## HTTP API

| Route | Inputs and behavior |
| --- | --- |
| `GET /api/dataset` | Accepts `split`, `disease`, `status`, `changes`, `search`, `page`, `limit` and `include_qa`. Defaults to page 1, limit 50 and unrestricted filters. Returns `items`, `total`, `page`, `limit`, `total_pages` and `changes_available`. |
| `GET /api/dataset?id=<id>` | Returns one `item` with QA, review and available correction data. Returns 404 for an unknown ID. |
| `GET /api/image?id=<id>` | Returns cached JPEG bytes or extracts them from local Parquet using Python. A failed lookup or extraction can return a placeholder SVG with HTTP 200. Missing ID returns 400. |
| `GET /api/reviews` | Returns the stored review map and image-level statistics. |
| `POST /api/reviews` | Accepts a `DoctorReview` JSON payload. The route checks for `image_id` and `verdict`. A successful save returns `success` and the recalculated `stats`. |
| `GET /api/stats` | Returns image review counts and percentages, grouped by disease and split, with rejection-reason tallies. |
| `GET /api/export?format=json` | Downloads the review map with statistics and per-QA verdicts when present. |
| `GET /api/export?format=csv` | Downloads the persisted image-level review CSV if present. CSV is the default. |

The supported split filters are `train`, `val` and `test`. Review states use `unreviewed`, `accepted`, `rejected` and `flagged`. Correction filters include `changed`, `unchanged`, `flagged` and the hold flag IDs from the [filter schema](../smartvet-doctor-ui/src/lib/types.ts).

## Storage and constraints

`data/doctor_reviews.json` holds the latest review per image, keyed by image ID. A review includes the reviewer’s name and title, server timestamp, verdict, rejection reasons, clinical notes and optional QA verdicts keyed by zero-based CSV data record index. `data/review_sample.csv` is the derived image-level summary. The similarly named notebook sample is a separate QA-level file. The review page updates its verdict optimistically, so reload and verify persistence if the save request fails.

The local snapshot contained one accepted image review when inspected. Review counts, acceptance rates and a self-entered name cannot establish expert sample accuracy or reviewer identity. The portal has a local JSON file store and no login or RBAC. Use it on a trusted local machine. QA indexes depend on CSV record order. Keep a matching dataset snapshot when exporting or backing up reviews.
