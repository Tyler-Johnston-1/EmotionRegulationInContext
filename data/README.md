# Restricted data

No source, processed, or normative data are included in this repository.

## Primary behavioral analysis

`src/analysis/primary_three_study_analysis.qmd` expects a CSV with a study indicator and the cleaned trial-level fields used in the manuscript. The default local location is `data/processed/DataFull.csv`; alternatively set `ER_CAPSTONE_DATA` to an authorized local file path.

The file must support filtering to Ochsner, Gross, and McLaughlin and include `standardized_rating`, `trial_type`, `subject_id`, `img_id`, study indicators or an equivalent study field, and the 38 normed image-characteristic columns.

### Supplementary notebooks (Chao Ding)

`notebooks/chao_supplementary/` reads the cleaned trial-level file `Cleaned_Data_BEST.csv`, which stores the study as one-hot columns (for example `study_Gross`) and differs from `DataFull.csv`. Place it at `data/Cleaned_Data_BEST.csv` or set `ER_CLEANED_CSV` to its location. The notebooks are saved with their outputs so that results can be read without the data.

## Stimulus-feature EDA

`src/exploratory/stimulus_eda.Rmd` expects the normative feature table at `data/stimulus_features/clean_stim_df.csv`, or at the path supplied in `ER_STIMULUS_FEATURES`.

## Neuroimaging analyses

The Goal 1 materials require authorized Mather and Nilsonne preprocessed BOLD matrices, associated trial metadata, and the atlas/mask resources referenced in the notebooks. These files are not publicly distributed here.
