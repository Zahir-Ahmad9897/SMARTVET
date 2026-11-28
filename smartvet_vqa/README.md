# SmartVet

SmartVet studies photo-based cattle triage for lumpy skin disease, foot-and-mouth disease and healthy-labelled cases. The project compares a compact visual question-answering model with a tuned Qwen model and a CNN that returns veterinarian-approved responses. The archived benchmarks cover internal image classification. External veterinary evaluation and phone measurements are separate study outcomes.

## Start here

| Purpose | Entry point |
| --- | --- |
| Research findings, publication assessment and required fixes | [Final notebook research review](docs/Final_Notebook_Research_Review.md) |
| Current Kaggle experiment, from the data audit through evaluation | [Final dual-GPU notebook](notebooks/05_smartvet_final_kaggle_dual_gpu.ipynb) |
| Original dataset generation | [Dataset notebook](smartvet.ipynb) |
| Historical CNN, VLM and custom-model experiments | [Numbered notebooks](notebooks/) and [archived measurements](docs/data/) |
| Dataset, architecture and requirements | [Documentation index](docs/README.md) |
| Local veterinary review application | [Review portal guide](docs/Review_Portal.md) |
| Slide decks and their builders | [Presentations](docs/presentations/) |

## Workspace layout

- `cache/` holds local dataset inputs used by the notebooks and portal. `outputs/` holds review working files and earlier exports.
- `kaggle_out/`, `kaggle_out_zahir/` and `tmp_nb03_out/` contain historical run downloads. Individual logs may be from failed attempts. Notebook 05 writes local experiments to `smartvet_mobile_runs/` when running outside Kaggle.
- `assets/` holds shared figures. `docs/archive/` holds the earlier root Word document, a historical Hub tree listing and a reference-material ZIP.
- `smartvet-doctor-ui/` contains the review application. Its image endpoint uses the root `extract_image.py` helper. `smartvet-plugin/` contains project-specific tooling.

Review evidence and cached photos may contain private material. The root Git ignore file excludes local credentials, generated runs and reviewer records from ordinary staging.
