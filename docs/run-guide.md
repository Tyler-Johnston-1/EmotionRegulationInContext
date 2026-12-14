# Run guide

1. Obtain authorized copies of the restricted inputs described in `data/README.md`.
2. Set `ER_CAPSTONE_DATA` to the cleaned trial-level CSV, or place it at `data/processed/DataFull.csv`.
3. Install the R packages in `environment/r-packages.txt`.
4. Render `src/analysis/primary_three_study_analysis.qmd` from its directory, or adjust its relative output path for your working directory.
5. Run the moderator scripts in `src/analysis/` only after confirming that the data filter retains Ochsner, Gross, and McLaughlin.
6. Set `ER_STIMULUS_FEATURES` before rendering the exploratory stimulus EDA, unless its expected local input path is used.

The notebooks and Goal 1 QMD are exploratory neuroimaging materials. They require the fMRI matrices, metadata, and brain-atlas resources described in `data/README.md`; some notebook paths will need local configuration before execution.
