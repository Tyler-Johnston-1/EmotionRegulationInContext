# Cleaning-code guide

The files here are selected historical scripts, retained to document how study-level trial files were filtered, standardized, assigned study-specific participant suffixes, and merged with the normative feature table.

Suggested order:

1. `process_new_datasets.py` ingests Gross, McLaughlin, and Ochsner task files.
2. `fix_datasets_v2.py` adds feature information and harmonizes study-level structures.
3. `process_with_suffixes.py` adds unique participant suffixes and creates combined forms.
4. `merge_with_feature_mat.py`, `check_merge.py`, and `analyze_missing_data.py` document feature merging and checks.

These scripts retain historical input/output naming and may require local-path configuration before execution. They are documentation of the pipeline, not a claim that every intermediate output should be recreated or shared.
