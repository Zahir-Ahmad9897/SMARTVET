# SmartVet system architecture

The dataset and model notebooks run as research workflows. A separate Next.js application reads local dataset artifacts and stores veterinarian reviews. The app exposes review endpoints through Next.js route handlers.

```mermaid
flowchart LR
    Source["CowHealth-6K image folders"] --> Pipeline["Generation notebook"]
    KB["Curated KB and source IDs"] --> Pipeline
    Pipeline <--> Checkpoints["Local and private remote checkpoints"]
    Pipeline --> Release["CSV, conversations, image package and dataset"]
    Release --> Cache["Local CSV and Parquet cache"]
    Cache --> Screen["Local dataset screening and corrections"]
    Screen --> Cache
    Screen --> Audit["Correction records and hold flags"]
    Cache --> Portal["Next.js review portal"]
    Audit --> Portal
    Reviewer["Veterinary reviewer"] <--> Portal
    Portal --> Verdicts["Local JSON reviews and CSV summary"]
    Release --> CNN["Notebook 01 CNN baselines"]
    CNN --> VLM["Notebook 02 VLM comparison"]
    CNN --> SmartVet["Notebook 03 SmartVet-VL"]
    VLM -. optional comparison .-> SmartVet
```

## Component boundaries

| Component | Responsibility | Implementation |
| --- | --- | --- |
| Image curation and generation | Map folders to class and region, group similar images, run label-conditioned QA generation, validate and export. | [Generation notebook](../smartvet.ipynb) |
| Local correction sync | Preserve the before-review snapshots, apply recorded corrections, update local data mirrors and attach hold flags and provenance. | [Correction sync script](../outputs/smartvet_vqa_validation/save_review.py) |
| Review data loader | Load image metadata and QA from the cache, normalize validation to `val`, and correlate answer changes with the source record. | [Dataset loader](../smartvet-doctor-ui/src/lib/dataset.ts), [correction loader](../smartvet-doctor-ui/src/lib/chatgpt-changes.ts) |
| Photo access | Serve cached image bytes or call Python to extract an image from local Parquet. | [Image route](../smartvet-doctor-ui/src/app/api/image/route.ts), [extractor](../extract_image.py) |
| Review UI and storage | Present image and QA evidence, save verdicts and calculate review progress. | [Review page](../smartvet-doctor-ui/src/app/page.tsx), [review store](../smartvet-doctor-ui/src/lib/reviews.ts) |
| Model experiments | Compare CNNs and small VLMs, test leakage effects, and prototype SmartVet-VL. | [Experiment notebooks](../notebooks) |

## Data flow and ownership

1. The generation notebook establishes image IDs from sorted input paths and maintains resumable raw records. Validation and class-stratified, group-aware splitting precede export.
2. The portal joins `per_image.csv` and `vqa_all.csv` by image ID. Split Parquet provides the photo bytes. The correction history refers to an image ID, question, type and CSV position.
3. The browser requests the active image and QA. It keeps reviewer name, title and theme in browser storage. The server records the latest decision per image and regenerates the CSV summary when a review is saved.
4. Model notebooks read the private Hugging Face dataset. Notebooks 02 and 03 use Notebook 01’s split manifest if available. Notebook 03 also attempts to load its CNN weights. Local dataset corrections and portal verdicts have no automatic path to the hosted training input.

## Deployment

Run the notebook workloads on a GPU environment with dataset and model access, and run the review portal on a local Node.js process with a writable data directory and Python with PyArrow. The portal uses a local file store and a self-entered reviewer name. A shared deployment would require verified identity, authorization and a durable store with concurrent update handling. See [Veterinarian Review Portal](Review_Portal.md).

## Planned consultation service

The original SRS specifies a responsive farmer client, a FastAPI inference service, role-based access, a consultation store and an offline edge runtime. The proposed request flow is photo and question → input validation → inference → KB reference and output safety checks → structured assessment and disclaimer → client rendering. The edge runtime must bundle the required model and runtime assets for disconnected use. The current model notebooks and review server have independent entry points. See [Software Requirements Specification](SRS.md) for the consultation contract.
