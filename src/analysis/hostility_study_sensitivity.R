# Study-sensitivity follow-up for depicted-hostility moderation
#
# This script is deliberately restricted to the three studies with the shared
# negative-affect outcome: Ochsner, Gross, and McLaughlin. It tests whether the
# depicted-hostility x reappraisal interaction varies by study.

library(dplyr)
library(tidyr)
library(lme4)

data_path <- Sys.getenv("ER_CAPSTONE_DATA", unset = "../../data/processed/DataFull.csv")
data <- read.csv(data_path) %>%
  filter(
    study %in% c("Och", "Mcl", "Gro"),
    trial_type %in% c("baseline-neg", "reapp-neg")
  ) %>%
  mutate(
    subject_id = factor(subject_id),
    img_id = factor(img_id),
    trial_type_num = ifelse(trial_type == "reapp-neg", 1, 0)
  )

img_emo_cols <- grep("^img_emo_", names(data), value = TRUE)
self_emo_cols <- grep("^self_emo_", names(data), value = TRUE)
social_cols <- c(
  "soc_int", "soc_focal_num", "soc_crowd", "soc_face2face",
  "soc_synch", "soc_conflict", "soc_face", "soc_human"
)
all_features <- c(
  img_emo_cols, self_emo_cols, "ambig", "resmem_score", "valence",
  "arousal", social_cols
)
data <- data %>% drop_na(standardized_rating, subject_id, img_id, all_of(all_features))

main_effects <- paste(all_features, collapse = " + ")
base_formula <- as.formula(paste0(
  "standardized_rating ~ trial_type_num + study_Gross + study_Mclaughlin + ",
  main_effects,
  " + trial_type_num:study_Gross + trial_type_num:study_Mclaughlin",
  " + trial_type_num:img_emo_hostile",
  " + (1 + trial_type_num || subject_id) + (1 + trial_type_num || img_id)"
))

common_hostility_model <- lmer(base_formula, data = data, REML = FALSE)
study_specific_model <- update(
  common_hostility_model,
  . ~ . + trial_type_num:study_Gross:img_emo_hostile +
    trial_type_num:study_Mclaughlin:img_emo_hostile
)

print(anova(common_hostility_model, study_specific_model))

# Wald tests of the simple hostility x trial-type interaction within each study.
b <- fixef(study_specific_model)
V <- vcov(study_specific_model)
simple_interaction <- function(terms) {
  L <- setNames(rep(0, length(b)), names(b))
  L[terms] <- 1
  estimate <- sum(L * b)
  se <- sqrt(drop(t(L) %*% V %*% L))
  z <- estimate / se
  data.frame(estimate = estimate, SE = se, z = z, p = 2 * pnorm(-abs(z)))
}

simple_tests <- rbind(
  Ochsner = simple_interaction("trial_type_num:img_emo_hostile"),
  Gross = simple_interaction(c(
    "trial_type_num:img_emo_hostile",
    "trial_type_num:study_Gross:img_emo_hostile"
  )),
  McLaughlin = simple_interaction(c(
    "trial_type_num:img_emo_hostile",
    "trial_type_num:study_Mclaughlin:img_emo_hostile"
  ))
)
print(simple_tests)
