# SmartVet Software Requirements Specification

SmartVet supports research into cattle photo-based triage for Lumpy Skin Disease (LSD) and Foot-and-Mouth Disease (FMD) in rural Pakistan. The supported research labels are LSD, FMD and Healthy. This specification defines the delivered research workflow and the farmer-facing product requirements. It retains IDs from the [original Word SRS](SmartVet_SRS.docx), with individual mappings in [Requirements Traceability and Verification](Verification.md).

## Scope and users

| User | Current or intended workflow |
| --- | --- |
| Data and ML engineer | Curate images, generate and validate VQA pairs, export versioned data, and compare models in notebooks. |
| Veterinary dataset reviewer | Inspect a saved photo, assessment and QA pairs, compare earlier text with edited answers, and record verdicts and notes. |
| Farmer | Intended to capture or upload a photo, ask questions, read an assessment in plain language and manage their consultation history. |
| Field veterinarian or para-vet | Intended to use the consultation workflow for decision support and provide feedback. |
| Administrator | Intended to manage user access, monitor usage and select a deployed model version. |

Product output is decision support requiring veterinary confirmation. The scope excludes definitive diagnoses, drug prescription and dosing, other diseases, video and direct government reporting integration. English is the initial consultation language. Urdu and Pashto are planned.

## Functional scope

| Source IDs | Requirement and implementation status |
| --- | --- |
| FR-DI-01–10 | Scan the source folders, map labels and regions, exclude Mastitis, group near-duplicates, drop cross-class groups, cap classes optionally, assign IDs and keep groups in a single split. The generation notebook implements the curation workflow. |
| FR-VG-01–12 | Generate visible findings, ten planned QA items and one assessment, with source IDs for knowledge answers, configurable batches and checkpoint recovery. The notebook implements this workflow. Accepted exports can contain fewer items, and region templates are conditional. |
| FR-VL-01–11 | Validate structure, diagnosis consistency, references and output patterns. The generation validator and later screening cover part of the requirement. The label-blind comparison and expert confirmation remain open. |
| FR-EX-01–08 | Export flat, conversational, spreadsheet and image-based data. Prepare a card, publish privately when credentials are available and provide a balanced review sample. Export code exists. Exact sample size and some portability and release checks remain open. |
| FR-RV-01–05 | Display photos, findings, QA and assessment. Support sample browsing and verdicts with notes. The notebook provides a gallery and the Next.js portal provides persistent review. QA-kind accuracy calculation remains open. |
| FR-MT-01–08 | Compare baseline and fine-tuned models, report diagnostic metrics, test quantization and evaluate the complete VQA task. The notebooks implement diagnosis-focused experiments. General VQA, independent-view and deployment evaluation remain open. |
| FR-API-01–09 | Provide authenticated inference for JPEG or PNG uploads up to 10 MB, with optional questions, structured assessment, disclaimer, follow-ups, history, feedback, service health and model version. This is a product requirement for the planned inference service. |
| FR-WEB-01–10 | Provide account access, camera or gallery input, typed and suggested questions, an urgency-aware answer display, history and deletion, offline usage and administration. The current web app supports dataset review (part of FR-WEB-09). The farmer-facing workflows remain planned. |

## Consultation contract

A consultation accepts a JPEG or PNG cattle photo up to 10 MB and an optional question. It returns an answer, likely condition, visible findings, alternative explanations, urgency, actions and references. It supports follow-up turns on the same image. It rejects invalid or oversized content with a clear error. Where photo quality is poor or evidence is insufficient, the response must express uncertainty and request a better photo or refer the user to a veterinarian.

Every displayed answer must carry a veterinary confirmation disclaimer. High-urgency output must provide isolation, movement-stop and reporting guidance and explain how to contact the local livestock department. Knowledge statements must be traceable to approved KB facts and sources. Treatment decisions are referred to a veterinarian.

## External interfaces

| Interface | Requirement |
| --- | --- |
| UI-1 Consultation | Camera or gallery input, preview, suggested questions, answer, labeled urgency, ordered actions and references. Planned. |
| UI-2 History | Chronological consultation history with thumbnails. Planned. |
| UI-3 Review | Image, QA, verdict controls and notes. The local portal implements the dataset-review workflow. |
| UI-4 Administration | Users, usage, active model and feedback statistics. Planned. |
| UI-5 Dataset viewer | Class filter and navigation with photos, findings, QA and reports. Available through the notebook and portal. |
| Client and device | The original targets responsive screens starting at 360 px, touch targets of at least 44 px, a camera with 5 MP recommended and an edge reference device with 8 GB RAM and optional GPU. |
| Service interfaces | The target uses REST/JSON, multipart photo uploads and HTTPS with TLS 1.2 or later. Offline consultation uses a localhost model interface. |
| Planned storage | PostgreSQL for users, consultations and feedback. Encrypted object storage for uploaded photos. |
| Research dependencies | Read-only labelled source folders, CUDA acceleration, Transformers and optional bitsandbytes, model and dataset hub APIs, and a secret store. |

## Quality and operating requirements

| Area | Target |
| --- | --- |
| Generation | At most 20 seconds per image on two T4s. About 2,350 images in 12 hours or resumable across sessions. At least 95% valid generation and at most 15 minutes of lost work after interruption. |
| Service | Online p95 at most 10 seconds on the reference GPU. Edge answer within 30 seconds on a specified reference device. The online service targets 99% monthly availability excluding planned maintenance. |
| Usability | First screen within 3 seconds on 3G. First-time consultation in at most three steps. Short, plain-language answers, urgency labels alongside color, and WCAG 2.1 AA contrast. |
| Data | Keep duplicate groups in one split. Target a class size gap of at most 10%. An expert review of 200 items must reach at least 90% correct image answers and 95% correct knowledge answers. Record licensing and known biases. |
| Security and privacy | Use managed secrets and private repositories until release approval. Require RBAC, rate limiting, salted adaptive password hashes, TLS and encryption at rest for the consultation service. |
| Retention | Version dataset artifacts and checkpoints for the project lifetime. Retain consultations for up to 24 months or until user deletion. Support account deletion and require explicit consent before repurposing user photos. |
| Portability | Document pipeline steps and configuration. Target a data-editable KB, portable fine-tuning exports and containerized server and edge deployments. |

## Acceptance

The implementation and evidence needed for release are defined in [Requirements Traceability and Verification](Verification.md). The current review portal displays existing research records and saves reviewer decisions. The online and offline latency targets apply to a complete consultation, including input handling, model execution and safe output rendering.
