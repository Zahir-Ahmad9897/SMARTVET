# Notebook 08: copies and shortcuts in cattle disease classifiers (v2)

All numbers here are EXPERIMENTAL RESULTS of this run. Labels of public sets come from folder names (UNVERIFIED).
Jobs done: 664 of 664. Models: efficientnet_b0, resnet50, convnext_tiny, mobilenetv4_m, deit_small. Seeds: [42, 43, 44, 45, 46].

- `tables/main_ladder.csv`: every metric for random folds, grouped folds and each external source (mean and SD over seeds).
- `tables/inflation.csv`: random minus grouped accuracy on the same photos, bootstrap interval over copy groups, McNemar with Holm.
- `tables/leaked_subsets.csv`: the gain on photos with a copy in training (by copy type) and on photos with none.
- `tables/leak_rates.csv`, `tables/audit_sources.csv`, `tables/audit_cross_source_pairs.csv`: copies in each split and source.
- `tables/released_vs_clean_split.csv`: the released split against the clean split, all models.
- `tables/dose_response.csv`, `tables/dose_per_seed.csv`: planted copies (rate and copy type).
- `tables/shortcut_baselines.csv`, `tables/class_by_body_part.csv`, `tables/accuracy_by_body_part.csv`,
  `tables/accuracy_usual_vs_unusual_class.csv`, `tables/image_controls.csv`: shortcut tests.
- `tables/public_sets_cv.csv`, `tables/public_sets_inflation.csv`, `tables/public_to_internal.csv`: inside the public sets.
- `tables/vet_confirmed_subset.csv`: accuracy against the vet diagnosis (AI-assisted labels).
- `tables/efficiency.csv`: size and speed (Kaggle machine, not a phone). `gpu_utilisation.csv`: load of each GPU.
- `tables/second_fold_assignment.csv`, `tables/copy_rule_sensitivity.csv`, `tables/planted_copies_control.csv`: the three extra checks (cell 9c).
- `tables/published_recipe.csv`: the frozen-encoder recipe of Valerio and Ticona 2026 under random and grouped folds (cell 9b).
- `tables/per_image_cv.csv.gz`, `tables/confusion_matrices.json`: per-photo predictions and confusion matrices.
- `frozen/`: photos, copy groups, folds, copy pairs, job list and settings. `runs/`: raw output of every job.
- `figures/`: ladder, planted copies, gain by copy type, confusion matrices.
