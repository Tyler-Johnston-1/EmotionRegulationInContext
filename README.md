# Emotion Regulation in Context

This repository accompanies a capstone project on cognitive reappraisal across five emotion-regulation studies. It contains the curated code, notebooks, figures, and documentation needed to understand the project and reproduce the valid analyses when authorized data access is available.

## Questions and contact

For clarification about the project, analyses, or repository contents, please contact Tyler Johnston at [johnsttw26@gmail.com](mailto:johnsttw26@gmail.com) or Chao Ding at [kdd20030217@gmail.com](mailto:kdd20030217@gmail.com).

## Capstone overview

This work was completed over two semesters as a Data Science in Human Behavior M.S. capstone project. The broader project examined cognitive reappraisal: a commonly used emotion-regulation strategy in which people reinterpret a negative stimulus to change its emotional impact. We combined work with preprocessed fMRI data, behavioral trial data, and independently normed image characteristics to ask both whether reappraisal reduced self-reported negativity and why its effects may vary across people and images.

The behavioral portion first replicated the expected reduction in reported negativity during reappraisal. It then used mixed-effects models to separate participant- and stimulus-level variation, finding substantially more variability across people than across images after accounting for measured image characteristics. Finally, we explored whether image content—including social and emotion-related properties—was associated with differences in the reappraisal effect. These moderation analyses provide useful directions for future work, but the relevant social-threat pattern was study-contingent and should be interpreted cautiously.

The neuroimaging portion was an earlier exploratory effort using the Mather and Nilsonne datasets to investigate neural signatures associated with reappraisal. The repository preserves selected materials from that work alongside the behavioral workflow so that the capstone can be understood as one continuous, multi-method project.

## Project goals

The project had four connected goals:

1. Explore neural signatures of reappraisal with preprocessed fMRI data from Mather and Nilsonne.
2. Replicate the reduction in negative affect associated with downward reappraisal.
3. Quantify participant- and image-level variation in reappraisal success.
4. Test whether independently normed image characteristics moderate the reappraisal effect.

Goals 2–4 use only Ochsner, Gross, and McLaughlin. These three studies share a negative-affect outcome. Mather and Nilsonne used different behavioral outcomes and are not pooled into the primary behavioral analyses.

## Repository map

- `data/` documents the restricted input data and expected local paths. No data are distributed.
- `notebooks/` contains selected Goal 1 and Mather/Nilsonne cleaning notebooks.
- `src/data_cleaning/` contains selected scripts for study ingestion, feature merging, and integrity checks.
- `src/analysis/` contains the valid three-study primary analysis and targeted moderator model scripts.
- `src/exploratory/` contains stimulus-feature EDA.
- `outputs/figures/` contains shareable project figures.
- `docs/` explains the analysis boundary and workflow.
- `environment/` lists R and Python dependencies.

## Data access and reproducibility

The underlying behavioral, fMRI, and normative-stimulus data are restricted and intentionally excluded. See `data/README.md` for required filenames, variables, and environment variables. After obtaining authorized data access, place inputs under `data/` or point the analysis files to their local paths with the documented environment variables.

The core behavioral workflow is `src/analysis/primary_three_study_analysis.qmd`. It filters to the three compatible studies before estimating the replication effect, participant/image heterogeneity, and variance models. Do not substitute the historical five-study analysis files from the original workspace: several pooled non-equivalent outcomes and are not part of the capstone conclusions.

## Software

The project uses R and Python. Install the package sets listed in `environment/`. The primary behavioral analysis was developed in R; the fMRI exploration uses both R/Quarto and Python notebooks.

## Status and scope

This is a curated capstone repository, not a data release. It retains the code that supports the manuscript and presentation, plus selected exploratory Goal 1 materials. Historical duplicates, private data, caches, and invalid five-study pooled analyses are deliberately excluded.

## AI assistance disclosure

AI assistance was used to help curate selected code scripts for inclusion and to draft and refine repository documentation (including README files). The underlying project decisions, analyses, results, and interpretation remain the work of the project team.
