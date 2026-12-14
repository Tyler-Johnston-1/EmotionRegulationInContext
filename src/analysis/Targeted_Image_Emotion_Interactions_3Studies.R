# ============================================================================
# TARGETED IMAGE-FEATURE x REAPPRAISAL ANALYSIS (3 STUDIES)
#
# Purpose:
#   Test whether a small, preselected set of image-emotion features moderates
#   the reappraisal effect, without rerunning the previous model battery.
#
# Exactly TWO models are fitted:
#   1. Main-effects reference model
#   2. Same model + four selected image-emotion x trial-type interactions
#
# Candidate interactions:
#   img_emo_hostile, img_emo_neutral, img_emo_scared, img_emo_nervous
#
# These candidates are exploratory. They were selected as a small set of
# potentially informative image-emotion dimensions based on the prior feature
# screening, NOT because the earlier main-effect coefficients establish
# moderation. The earlier battery's convergence/singularity problems mean
# this is a focused follow-up, not confirmatory feature selection.
#
# Both models use identical observations and random effects:
#   (1 + trial_type_num || subject_id) + (1 + trial_type_num || img_id)
#
# ML estimation (REML = FALSE) permits a valid nested fixed-effect comparison.
# No arousal interaction is included. Arousal remains a main-effect covariate.
# ============================================================================

library(dplyr)
library(tidyr)
library(lme4)
library(MuMIn)
library(writexl)

# ============================================================================
# 1. PATHS
# ============================================================================

data_path <- Sys.getenv("ER_CAPSTONE_DATA", unset = "../../data/processed/DataFull.csv")
output_dir <- "../../outputs/model_results"

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# ============================================================================
# 2. LOAD AND FILTER DATA
# ============================================================================

data <- read.csv(data_path)

data <- data %>%
  filter(
    study %in% c("Och", "Mcl", "Gro"),
    trial_type %in% c("baseline-neg", "reapp-neg")
  )

img_emo_cols <- grep("^img_emo_", names(data), value = TRUE)

self_emo_cols <- grep("^self_emo_", names(data), value = TRUE)

social_cols <- c(
  "soc_int", "soc_focal_num", "soc_crowd", "soc_face2face",
  "soc_synch", "soc_conflict", "soc_face", "soc_human"
)

# Retain the full set of feature main effects as covariates, but only test
# the four selected image-emotion features as moderators.
all_features <- unique(c(
  img_emo_cols,
  self_emo_cols,
  "ambig", "resmem_score", "valence", "arousal",
  social_cols
))

candidate_features <- c(
  "img_emo_hostile",
  "img_emo_neutral",
  "img_emo_scared",
  "img_emo_nervous"
)

required_cols <- c(
  "standardized_rating", "trial_type", "subject_id", "img_id", "study",
  all_features,
  candidate_features
)

missing_cols <- setdiff(required_cols, names(data))
if (length(missing_cols) > 0) {
  stop(
    "Missing required columns: ",
    paste(missing_cols, collapse = ", ")
  )
}

# One common complete-case sample for both models.
data_clean <- data %>%
  drop_na(all_of(required_cols)) %>%
  mutate(
    subject_id = factor(subject_id),
    img_id = factor(img_id),
    trial_type = factor(
      trial_type,
      levels = c("baseline-neg", "reapp-neg")
    ),
    study = factor(study, levels = c("Och", "Mcl", "Gro")),
    trial_type_num = ifelse(trial_type == "reapp-neg", 1, 0),
    study_Gross = as.integer(study == "Gro"),
    study_Mclaughlin = as.integer(study == "Mcl")
  )

cat("\nDATA CHECK\n")
cat("Rows:", nrow(data_clean), "\n")
cat("Participants:", nlevels(data_clean$subject_id), "\n")
cat("Stimuli:", nlevels(data_clean$img_id), "\n")
print(table(data_clean$study))
print(table(data_clean$trial_type))

if (nrow(data_clean) == 0) {
  stop("No complete cases remain after filtering.")
}

# Standardize only the four moderator variables. This makes their interaction
# coefficients interpretable as the change in reappraisal effect per 1 SD
# increase in the corresponding image feature.
candidate_z <- paste0(candidate_features, "_z")

for (i in seq_along(candidate_features)) {
  original <- candidate_features[i]
  standardized <- candidate_z[i]
  data_clean[[standardized]] <- as.numeric(scale(data_clean[[original]]))
}

# ============================================================================
# 3. FIXED AND RANDOM EFFECTS
# ============================================================================

# Include all feature main effects in both models, so the interaction test
# evaluates moderation above and beyond the feature main effects.
#
# Keep the random-effects structure deliberately parsimonious and identical
# across the two models. This avoids the previous problem where random-effects
# structures changed across feature sets.
#
# Participant random trial slopes capture general person-to-person variation
# in reappraisal effects. Stimulus random trial slopes capture general
# stimulus-to-stimulus variation in reappraisal effects.
#
# These terms do NOT estimate person-specific sensitivity to each individual
# image feature; the fixed interactions test average moderation across people.

fixed_main_terms <- c(
  "trial_type",
  "study_Gross",
  "study_Mclaughlin",
  all_features
)

interaction_terms <- paste0(
  "trial_type_num:",
  candidate_z
)

random_terms <- "(1 + trial_type_num || subject_id) + (1 + trial_type_num || img_id)"

main_formula <- as.formula(
  paste(
    "standardized_rating ~",
    paste(fixed_main_terms, collapse = " + "),
    "+",
    random_terms
  )
)

interaction_formula <- as.formula(
  paste(
    "standardized_rating ~",
    paste(c(fixed_main_terms, interaction_terms), collapse = " + "),
    "+",
    random_terms
  )
)

cat("\nRANDOM EFFECTS USED IN BOTH MODELS:\n")
cat(random_terms, "\n")

# ============================================================================
# 4. FIT TWO MODELS
# ============================================================================

fit_control <- lmerControl(
  optimizer = "bobyqa",
  optCtrl = list(maxfun = 100000),
  calc.derivs = FALSE
)

cat("\nFitting Model 1: main-effects reference model...\n")
model_main <- lmer(
  main_formula,
  data = data_clean,
  REML = FALSE,
  control = fit_control
)

cat("\nFitting Model 2: four targeted interactions...\n")
model_interactions <- lmer(
  interaction_formula,
  data = data_clean,
  REML = FALSE,
  control = fit_control
)

# ============================================================================
# 5. MODEL COMPARISON
# ============================================================================

# Both models use the same rows and random-effects structure. The LRT tests
# the four interaction terms jointly.
lrt <- anova(model_main, model_interactions, refit = FALSE)

cat("\nJOINT TEST OF THE FOUR INTERACTIONS\n")
print(lrt)

# ============================================================================
# 6. EXTRACT INTERACTION COEFFICIENTS
# ============================================================================

coef_table <- as.data.frame(
  summary(model_interactions)$coefficients
)
coef_table$Term <- rownames(coef_table)
rownames(coef_table) <- NULL

interaction_results <- coef_table %>%
  filter(grepl("^trial_type_num:", Term)) %>%
  mutate(
    Feature = sub("^trial_type_num:", "", Term),
    Feature = sub("_z$", "", Feature)
  ) %>%
  transmute(
    Feature,
    Estimate,
    SE = `Std. Error`,
    t_value = `t value`
  ) %>%
  arrange(desc(abs(t_value)))

cat("\nTARGETED INTERACTION ESTIMATES\n")
print(interaction_results)

# Sign interpretation:
#   Negative interaction estimate: as the image feature increases, the
#   reappraisal effect becomes more negative (greater reduction in ratings).
#   Positive interaction estimate: as the image feature increases, the
#   reappraisal effect becomes less negative / more positive.

# ============================================================================
# 7. MODEL DIAGNOSTICS AND SUMMARY
# ============================================================================

get_model_summary <- function(model, model_name) {
  r2 <- MuMIn::r.squaredGLMM(model)
  convergence_messages <- model@optinfo$conv$lme4$messages

  data.frame(
    Model = model_name,
    N = nobs(model),
    Marginal_R2 = as.numeric(r2[1, "R2m"]),
    Conditional_R2 = as.numeric(r2[1, "R2c"]),
    AIC = AIC(model),
    BIC = BIC(model),
    LogLik = as.numeric(logLik(model)),
    Singular = isSingular(model, tol = 1e-4),
    Converged = is.null(convergence_messages),
    Convergence_Message = if (is.null(convergence_messages)) {
      NA_character_
    } else {
      paste(convergence_messages, collapse = " | ")
    }
  )
}

model_summary <- bind_rows(
  get_model_summary(model_main, "Main_Effects_Reference"),
  get_model_summary(model_interactions, "Four_Targeted_Interactions")
)

lrt_results <- as.data.frame(lrt)
lrt_results$Model <- rownames(lrt_results)
rownames(lrt_results) <- NULL

variance_components <- as.data.frame(VarCorr(model_interactions))

# Save all results in one workbook.
output_xlsx <- file.path(
  output_dir,
  "Targeted_Image_Emotion_Interactions_3Studies.xlsx"
)

write_xlsx(
  list(
    Model_Summary = model_summary,
    Joint_Interaction_Test = lrt_results,
    Interaction_Coefficients = interaction_results,
    Variance_Components = variance_components
  ),
  path = output_xlsx
)

save(
  model_main,
  model_interactions,
  model_summary,
  lrt,
  interaction_results,
  variance_components,
  file = file.path(
    output_dir,
    "Targeted_Image_Emotion_Interactions_3Studies.RData"
  )
)

cat("\nANALYSIS COMPLETE\n")
cat("Models fitted: 2\n")
cat("Interactions tested jointly: 4\n")
cat("Results workbook:\n", output_xlsx, "\n")
cat("RData file:\n",
    file.path(output_dir, "Targeted_Image_Emotion_Interactions_3Studies.RData"),
    "\n")
