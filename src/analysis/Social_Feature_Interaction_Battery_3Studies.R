# ============================================================================
# SOCIAL-FEATURE x REAPPRAISAL INTERACTION ANALYSIS (3 STUDIES)
#
# Purpose:
#   Test whether social/contextual image characteristics moderate the effect
#   of reappraisal on standardized reported negativity.
#
# Social features:
#   soc_int, soc_focal_num, soc_crowd, soc_face2face,
#   soc_synch, soc_conflict, soc_face, soc_human
#
# Models fitted (10 total):
#   0. Shared main-effects reference model
#   1. All 8 social-feature x trial-type interactions jointly
#   2-9. Each social-feature x trial-type interaction separately
#
# The joint model tests whether the social-feature interaction block improves
# fit collectively. The individual models estimate each feature's marginal
# moderation association, controlling for the same main effects but not the
# other social-feature interactions.
#
# All models use the same complete-case observations, fixed main effects, and
# random-effects structure. ML estimation (REML = FALSE) is used for nested
# model comparisons.
#
# Random effects:
#   (1 + trial_type_num || subject_id) + (1 + trial_type_num || img_id)
#
# No social feature is preselected as more promising. These are exploratory
# tests of the complete social-feature set.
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
# 2. LOAD AND PREPARE DATA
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

if (length(img_emo_cols) != 13 || length(self_emo_cols) != 13) {
  stop(
    "Expected 13 img_emo_* and 13 self_emo_* columns. Found ",
    length(img_emo_cols), " image-emotion and ",
    length(self_emo_cols), " self-emotion columns."
  )
}

missing_social <- setdiff(social_cols, names(data))
if (length(missing_social) > 0) {
  stop("Missing social columns: ",
       paste(missing_social, collapse = ", "))
}

main_features <- unique(c(
  img_emo_cols,
  self_emo_cols,
  "ambig", "resmem_score", "valence", "arousal",
  social_cols
))

required_cols <- c(
  "standardized_rating", "trial_type", "subject_id", "img_id", "study",
  main_features
)

missing_cols <- setdiff(required_cols, names(data))
if (length(missing_cols) > 0) {
  stop("Missing required columns: ",
       paste(missing_cols, collapse = ", "))
}

# Use one common complete-case sample for every model.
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

if (nrow(data_clean) == 0) {
  stop("No complete cases remain after filtering.")
}

cat("\nDATA CHECK\n")
cat("Rows:", nrow(data_clean), "\n")
cat("Participants:", nlevels(data_clean$subject_id), "\n")
cat("Stimuli:", nlevels(data_clean$img_id), "\n")
print(table(data_clean$study))
print(table(data_clean$trial_type))

# Standardize social moderators for interpretable interaction estimates.
social_z <- paste0(social_cols, "_z")
for (i in seq_along(social_cols)) {
  data_clean[[social_z[i]]] <- as.numeric(
    scale(data_clean[[social_cols[i]]])
  )
}

# ============================================================================
# 3. COMMON MODEL STRUCTURE
# ============================================================================

fixed_main_terms <- c(
  "trial_type",
  "study_Gross",
  "study_Mclaughlin",
  main_features
)

random_terms <- paste(
  "(1 + trial_type_num || subject_id)",
  "+",
  "(1 + trial_type_num || img_id)"
)

make_formula <- function(interaction_features = character()) {
  interaction_terms <- if (length(interaction_features) > 0) {
    paste0("trial_type_num:", interaction_features, "_z")
  } else {
    character()
  }

  as.formula(
    paste(
      "standardized_rating ~",
      paste(c(fixed_main_terms, interaction_terms), collapse = " + "),
      "+",
      random_terms
    )
  )
}

# ============================================================================
# 4. FIT REFERENCE, JOINT, AND INDIVIDUAL MODELS
# ============================================================================

fit_control <- lmerControl(
  optimizer = "bobyqa",
  optCtrl = list(maxfun = 150000),
  calc.derivs = FALSE
)

fit_one <- function(model_name, interaction_features = character()) {
  cat("\n------------------------------------------------------------\n")
  cat("Fitting:", model_name, "\n")
  cat("Number of interactions:", length(interaction_features), "\n")

  model <- lmer(
    make_formula(interaction_features),
    data = data_clean,
    REML = FALSE,
    control = fit_control
  )

  cat("Finished:", model_name, "\n")
  model
}

model_main <- fit_one("Main_Effects_Reference")

models <- list(
  Main_Effects_Reference = model_main,
  Social_8_Joint = fit_one("Social_8_Joint", social_cols)
)

for (feature in social_cols) {
  model_name <- paste0("Single_", feature)
  models[[model_name]] <- fit_one(model_name, feature)
}

# ============================================================================
# 5. JOINT LIKELIHOOD-RATIO TESTS
# ============================================================================

lrt_list <- lapply(names(models)[-1], function(nm) {
  test <- anova(model_main, models[[nm]], refit = FALSE)
  out <- as.data.frame(test)
  out$Model <- rownames(out)
  rownames(out) <- NULL
  out$Comparison <- nm
  out
})

lrt_results <- bind_rows(lrt_list) %>%
  select(Comparison, everything())

cat("\nJOINT AND INDIVIDUAL LIKELIHOOD-RATIO TESTS\n")
print(lrt_results)

# ============================================================================
# 6. EXTRACT INTERACTION COEFFICIENTS
# ============================================================================

extract_interactions <- function(model, model_name) {
  coefs <- as.data.frame(summary(model)$coefficients)
  coefs$Term <- rownames(coefs)
  rownames(coefs) <- NULL

  coefs %>%
    filter(grepl("^trial_type_num:", Term)) %>%
    mutate(
      Feature = sub("^trial_type_num:", "", Term),
      Feature = sub("_z$", "", Feature),
      Model = model_name,
      p_approx = 2 * pnorm(-abs(`t value`))
    ) %>%
    transmute(
      Model,
      Feature,
      Estimate,
      SE = `Std. Error`,
      t_value = `t value`,
      p_approx
    )
}

interaction_results <- bind_rows(
  lapply(names(models)[-1], function(nm) {
    extract_interactions(models[[nm]], nm)
  })
) %>%
  group_by(Model) %>%
  mutate(p_BH_within_model = p.adjust(p_approx, method = "BH")) %>%
  ungroup() %>%
  arrange(Model, p_BH_within_model)

cat("\nSOCIAL INTERACTION COEFFICIENTS\n")
print(interaction_results, n = Inf)

# Sign interpretation:
#   Negative estimate: higher social-feature values are associated with a
#   more negative reappraisal-minus-baseline effect (greater reduction).
#   Positive estimate: higher values are associated with a less negative or
#   more positive reappraisal effect.
#
# Joint model coefficients are conditional on the other seven social
# interactions. Single-feature model coefficients are marginal with respect
# to the other social interactions.

# ============================================================================
# 7. MODEL SUMMARIES AND DIAGNOSTICS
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
  lapply(names(models), function(nm) {
    get_model_summary(models[[nm]], nm)
  })
)

variance_components <- bind_rows(
  lapply(names(models), function(nm) {
    vc <- as.data.frame(VarCorr(models[[nm]]))
    vc$Model <- nm
    vc
  })
)

# ============================================================================
# 8. SAVE OUTPUTS
# ============================================================================

output_xlsx <- file.path(
  output_dir,
  "Social_Feature_Interaction_Battery_3Studies.xlsx"
)

write_xlsx(
  list(
    Model_Summary = model_summary,
    LRT_Tests = lrt_results,
    Interaction_Coefficients = interaction_results,
    Variance_Components = variance_components
  ),
  path = output_xlsx
)

save(
  models,
  model_summary,
  lrt_results,
  interaction_results,
  variance_components,
  file = file.path(
    output_dir,
    "Social_Feature_Interaction_Battery_3Studies.RData"
  )
)

cat("\n============================================================\n")
cat("ANALYSIS COMPLETE\n")
cat("Models fitted:", length(models), "\n")
cat("Joint social-feature model: 8 interactions\n")
cat("Individual social-feature models:", length(social_cols), "\n")
cat("Results workbook:\n", output_xlsx, "\n")
cat("RData file:\n",
    file.path(output_dir, "Social_Feature_Interaction_Battery_3Studies.RData"),
    "\n")
cat("============================================================\n")
