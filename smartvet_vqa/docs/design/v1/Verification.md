# SmartVet requirements traceability and verification

This matrix maps the [original Word SRS](SmartVet_SRS.docx) to the current workspace. **Present** denotes a code path or artifact, with no implication that a release check passed. **Partial** records a scope difference or unresolved condition. **Planned** denotes a requirement awaiting implementation. **Check** denotes evidence from an inspected or queried artifact.

## Functional requirements

| Source IDs | Status | Implementation evidence or remaining work |
| --- | --- | --- |
| FR-DI-01–08, FR-DI-10 | Present | Generation steps 2–5 scan, map, exclude, compute and cache hashes, group, drop conflicts, cap and skip unreadable inputs. IDs are stable for the same sorted source inventory. |
| FR-DI-09 | Present | Generation step 12 stratifies by class and assigns whole groups. The notebook reports the number of groups crossing splits. The local exact-duplicate audit checked a narrower duplicate definition. |
| FR-VG-01–05 | Present | Generation steps 6–8 configure the teacher, prompt, fixed plan, knowledge references, batch size and image limits. |
| FR-VG-06–11 | Present | Step 9 flushes the batch checkpoint, merges downloaded rows, skips validated images, retries failures, handles batch OOM and reports progress. Verify recovery with fault injection. |
| FR-VG-12 | Partial | Step 11 adds three templates unconditionally. The region template is conditional. |
| FR-VL-01–09 | Present | Step 8 parses output, validates planned QA and checks diagnosis, reference IDs, dose and context patterns. Step 9 retains validation problems. Heuristics need clinical review. |
| FR-VL-10 | Partial | Local screening corrects selected unsupported claims and flags suspect samples. A dedicated normal-anatomy-as-disease check is open. |
| FR-VL-11 | Planned | A label-blind observation pass and comparison to label-conditioned findings are open. |
| FR-EX-01, FR-EX-03–07 | Present | Steps 12, 14 and 15 write flat data, workbook, ZIP and hub artifacts. Credentials are optional for publishing and the repo defaults to private. The current hosted revision and release approval were not verified. |
| FR-EX-02 | Partial | Raw conversations contain environment-specific absolute paths. The packaged conversations rewrite them to relative paths. Confirm a target trainer can use the package. |
| FR-EX-08 | Partial | Step 12 writes stats and samples by QA kind. Integer division across three kinds targets up to 198 rows. Stats include kind, type and reference distributions and lack a dedicated per-source table. |
| FR-RV-01–03 | Present | Step 10 reads checkpoint data and writes a class-filtered random HTML sample with failed records when enabled. The portal adds sequential navigation and reload for exported records. |
| FR-RV-04 | Present | The portal writes per-QA verdicts and supports notes in the review data. Verify persistence with a disposable local fixture during workflow testing. |
| FR-RV-05 | Planned | The portal computes image-level acceptance and counts. Add expert correctness by QA kind for the agreed sample. |
| FR-MT-01, FR-MT-04–05 | Present | Notebook 02 compares zero-shot and LoRA with validation-based checkpoint selection. Notebooks 01–03 include diagnosis metrics or output paths. Full-run VLM evidence remains open. |
| FR-MT-02 | Partial | Notebook 02 and 03 use a fixed three-class prompt. Run explicit multiple-choice and yes/no assessments. |
| FR-MT-03, FR-MT-06 | Planned | Open-ended evaluation with expert scoring and independent-view evaluation are open. |
| FR-MT-07–08 | Partial | Notebooks 02 and 03 compare FP16, INT8 and NF4 and include artifact and card publishing code. Attach completed FP16/NF4 results and versioned deployment weights. |
| FR-API-01–09 | Planned | Implement upload, consultation inference, safety, history, accounts, authorization, health, model version and feedback. |
| FR-WEB-01–08, FR-WEB-10 | Planned | Implement and verify the farmer and admin workflows, including offline integration and high-urgency contact guidance. The English review portal serves a different user workflow. |
| FR-WEB-09 | Partial | Dataset review is present. End-user model feedback and authorized reviewer access remain open. |

## Nonfunctional requirements

| Source IDs | Status | Evidence or check |
| --- | --- | --- |
| NFR-P-01–02, NFR-R-05 | Check | The baseline reports about 14 seconds per image at batch 8 and 2,317 of 2,346 valid (98.8%). The timing and full-session behavior were not rerun. |
| NFR-P-03–05, NFR-R-04 | Planned | Measure online p95, offline end-to-end latency, first-screen time on 3G, and monthly uptime on the deployed product. |
| NFR-P-06 | Partial | The hash cache exists in code. Time warm-cache intake on the reference inventory and machine. |
| NFR-R-01–03 | Partial | Checkpoint retries and invalid-line handling exist. Simulate a crash, disconnect and partial line and measure restored work. |
| NFR-S-01, NFR-S-04 | Partial | Generation validates selected dose patterns and KB IDs. Independently check grounding and enforce safety on production outputs. |
| NFR-S-02–03, NFR-S-05 | Planned | Verify the consultation disclaimer, urgency and referral behavior, and uncertainty handling on every response path. |
| NFR-SE-01–02 | Partial | Notebook configuration supports a secret store and private repositories by default. Verify remote settings and credential handling before release. |
| NFR-SE-03–06 | Planned | Implement and test password storage, transport and storage encryption, deletion, authorization and rate limiting for consultation. |
| NFR-U-01–04 | Planned | Verify answer readability, a three-step farmer flow, textual urgency indicators and contrast in the consultation UI. |
| NFR-M-01–02 | Partial | Generation uses a main configuration cell and step-local settings. The KB is exported as JSON while the teacher prompt reads notebook definitions. |
| NFR-M-03 | Present | [Dataset engineering](Dataset.md) records pipeline inputs, outputs and troubleshooting. |
| NFR-M-04 | Partial | Package-relative paths exist. Verify end-to-end loading in the target fine-tuning environment. |
| NFR-M-05 | Planned | Containerize and verify online and edge runtimes. |
| NFR-D-01–02 | Check | The audit reports zero exact cross-split duplicate groups. The class count gap is 55 out of 800 (6.9% using the largest class). A fresh perceptual-hash check remains part of release verification. |
| NFR-D-03–05 | Partial | Expert sampling and licence confirmation are open. [Dataset engineering](Dataset.md) documents known biases. |

## Acceptance criteria

| ID | Status | Evidence or required test |
| --- | --- | --- |
| AC-01 | Checked on local cache | Zero Mastitis paths in both image and QA CSVs. |
| AC-02 | Partial evidence | Local audit reports zero cross-split exact groups. Recompute perceptual groups on the release manifest. |
| AC-03 | Met in recorded baseline | 2,317 / 2,346 = 98.8%, above the 95% target. |
| AC-04 | Checked on local cache | The generation notebook’s dose-pattern scan matched zero of 33,068 answers. All 11,446 current knowledge rows have source IDs in the exported KB. The earlier audit flagged three source-reference records for review. Semantic grounding still needs expert verification. |
| AC-05 | Open | Interrupt generation, resume with local and remote checkpoints, and measure lost work against the 15-minute limit. |
| AC-06 | Open | Score a balanced 200-item expert review, report accuracy by kind and check the 90% image and 95% knowledge thresholds. Current portal activity and thumbnail screening do not satisfy the sample requirement. |
| AC-07 | Open | Compare base and fine-tuned VLMs on the same held-out split and retain the paired outputs and metrics. |
| AC-08 | Open | Load-test the deployed consultation service and verify p95 within 10 seconds. Verify the separate 30-second edge target on its reference device. |
| AC-09 | Open | Test disclaimer and high-urgency isolation, movement-stop and reporting guidance through the consultation UI. |
| AC-10 | Open | Review the actual release dataset card for sources, licence, limitations and biases. |

Sources for these checks include the [generation notebook](../smartvet.ipynb), [image metadata](../cache/per_image.csv), [QA cache](../cache/vqa_all.csv), [KB export](../cache/knowledge_base.json), [data audit](../outputs/smartvet_vqa_validation/validation_audit.json), [review API](Review_Portal.md) and [experiment notes](Models.md).

## Workspace verification

- All 119 functional, nonfunctional and acceptance IDs from the original SRS map to this document. The local documentation links resolve.
- The three Parquet splits match the image CSV in row counts, image IDs, split assignments and disease labels.
- Direct calls to the Next.js read-only route handlers returned the dataset listing and detail, 203 images in the changed-answer filter, review data, statistics, JSON and CSV exports, and a cached JPEG. The development server started, but local HTTP requests timed out during initial route compilation under Turbopack and webpack. Browser workflow, on-demand image extraction through the server and review writes remain unverified.
