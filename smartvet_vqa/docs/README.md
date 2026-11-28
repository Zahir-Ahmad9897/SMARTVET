# SmartVet project documentation

SmartVet is a UET Mardan final-year project for cattle photo-based visual question answering (VQA). The workspace contains an LSD, FMD and Healthy dataset pipeline, diagnostic model experiments and a local veterinarian review portal. Farmer consultation and local edge model serving are product requirements awaiting implementation and verification.

| Document | Use |
| --- | --- |
| [Final notebook research review](Final_Notebook_Research_Review.md) | Findings reproduced from notebook 05 and the local data, closest published work and required fixes |
| [IEEE-style Software Requirements Specification v2.0](SmartVet_SRS_v2.docx) | Detailed Word specification with requirements, system diagrams, benchmark figures and acceptance criteria |
| [Deep Learning Comparative Analysis](Deep_Learning_Comparative_Analysis.md) | Multi-criteria CNN benchmarks (acc, F1, GPU vs CPU latency), curves, and data leakage audit |
| [Software Requirements Specification](SRS.md) | Project scope, actors, product requirements and current implementation status |
| [Requirements Traceability and Verification](Verification.md) | Source requirement IDs, implementation evidence, deviations and release checks |
| [System Architecture](Architecture.md) | Component boundaries, data flow, local deployment and planned serving architecture |
| [Dataset Engineering and Data Dictionary](Dataset.md) | Generation, validation, exports, field definitions, review outputs and dataset limitations |
| [Model Training and Evaluation](Models.md) | Notebook order, model configurations, evidence and benchmark interpretation |
| [Veterinarian Review Portal](Review_Portal.md) | Local setup, reviewer workflow, storage and HTTP API |
| [Comparative Analysis Matrix](comparison.md) | Multi-model comparison matrix, edge deployment readiness, and latency tradeoffs |

## Source and historical material

- [Original Word SRS](SmartVet_SRS.docx) provides the original requirement IDs, diagrams and acceptance baseline.
- [Original project proposal](SMARTVET-FYP_Proposal.pdf) records the proposal-stage scope.
- [Earlier SVLM architecture plan](SmartVet_SVLM_Architecture_and_Comparative_Analysis.md) describes research alternatives. Use [Model Training and Evaluation](Models.md) for the implemented notebook design and locally available results.
- [Verified Benchmark Data](data/) contains the raw experimental results and summary tables.

The [presentations folder](presentations/) contains slide builders and the [version 6 deck](presentations/smartvet_presentation_v6.pptx). The slides reflect the project at the time they were prepared. Use the final notebook research review for the current status of scientific claims.

## Maintaining these documents

Update the affected topic document when code or data changes. Record changes to requirement status and acceptance evidence in [Requirements Traceability and Verification](Verification.md). Keep setup, API behavior and reviewer instructions in [Veterinarian Review Portal](Review_Portal.md). When recording a research result, include the run artifact, dataset revision, split manifest, sample count, hardware, precision and measurement scope.
