#!/usr/bin/env Rscript
# Primary multinomial logistic regression for ethical–linguistic predictors
# and publication-ready effect plots.
#
# Data source:
#   icf_2/tabular_data/trials_modelling_dataset.csv
#
# Outcome:
#   trial_status_category (completed / terminated_accrual / terminated_other)
#
# Predictors:
#   ethical_clarity_score
#   linguistic_comprehensibility_score
#   cognitive_burden_score
#
# Covariates (centred):
#   start_year
#   log_enrollment
#
# Outputs:
#   - Console summary of fitted multinomial model
#   - Figure:
#       icf_2/tabular_data/plots/multinomial_ethics_effects.png
#     with three panels (one per ethical predictor) in a single row,
#     shared legend on top and coloured interior under each curve.

suppressPackageStartupMessages({
  library(tidyverse)
  library(nnet)       # multinom()
  library(broom)      # tidy() for model output
  library(patchwork)  # for arranging ggplots
})


# 1. Load data
# -------------------------------------------------------------------------

data_path <- file.path("icf_2", "tabular_data", "trials_modelling_dataset.csv")

if (!file.exists(data_path)) {
  stop("Could not find modelling dataset at: ", data_path)
}

trials <- readr::read_csv(data_path, show_col_types = FALSE)

# Quick sanity check
required_cols <- c(
  "nct_id",
  "trial_status_category",
  "poor_accrual_termination",
  "duration_operational_days",
  "start_year",
  "actual_enrollment",
  "log_enrollment",
  "ethical_clarity_score",
  "linguistic_comprehensibility_score",
  "cognitive_burden_score"
)

missing_cols <- setdiff(required_cols, names(trials))
if (length(missing_cols) > 0L) {
  stop("The following required columns are missing from the dataset: ",
       paste(missing_cols, collapse = ", "))
}


# 2. Prepare variables for modelling
# -------------------------------------------------------------------------

# Ensure outcome is a factor with 'completed' as reference
trials <- trials %>%
  mutate(
    trial_status_category = factor(
      trial_status_category,
      levels = c("completed", "terminated_accrual", "terminated_other")
    )
  )

if (!identical(levels(trials$trial_status_category)[1], "completed")) {
  stop("Unexpected ordering of trial_status_category levels.")
}

# Centre design-stage covariates
trials <- trials %>%
  mutate(
    start_year_c      = start_year - mean(start_year, na.rm = TRUE),
    log_enrollment_c  = log_enrollment - mean(log_enrollment, na.rm = TRUE)
  )

# Restrict to complete cases for the variables used in the model
model_vars <- c(
  "trial_status_category",
  "ethical_clarity_score",
  "linguistic_comprehensibility_score",
  "cognitive_burden_score",
  "start_year_c",
  "log_enrollment_c"
)

trials_model <- trials %>%
  drop_na(all_of(model_vars))

cat("Number of trials included in multinomial model:",
    nrow(trials_model), "\n\n")


# 3. Fit multinomial logistic regression (primary model)
# -------------------------------------------------------------------------

multinom_formula <- trial_status_category ~
  ethical_clarity_score +
  linguistic_comprehensibility_score +
  cognitive_burden_score +
  start_year_c +
  log_enrollment_c

multinom_fit <- nnet::multinom(
  formula = multinom_formula,
  data    = trials_model,
  trace   = FALSE
)

cat("Multinomial logistic regression fitted.\n\n")

# Tidy summary of coefficients for inspection
multinom_summary <- broom::tidy(multinom_fit)
print(multinom_summary)


# 4. Effect curves for ethical predictors
# -------------------------------------------------------------------------

status_palette <- c(
  "Completed"                     = "#2C7BB6",
  "Terminated: poor accrual"      = "#D7191C",
  "Terminated: other reasons"     = "#FDAE61"
)

# Publication-ready theme
pub_theme <- theme_bw(base_size = 13, base_family = "sans") +
  theme(
    # Panel
    panel.grid.major = element_line(color = "grey90", linewidth = 0.3),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(color = "black", linewidth = 0.8),
    panel.background = element_rect(fill = "white"),
    
    # Plot
    plot.title = element_text(size = 13, face = "bold", hjust = 0.5, 
                              margin = margin(b = 8)),
    plot.margin = margin(8, 10, 8, 10),
    
    # Axes
    axis.title.x = element_text(size = 12, face = "bold", margin = margin(t = 8)),
    axis.title.y = element_text(size = 12, face = "bold", margin = margin(r = 8)),
    axis.text = element_text(size = 11, color = "black"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    
    # Legend
    legend.position = "top",
    legend.background = element_rect(fill = "white", color = "black", linewidth = 0.5),
    legend.title = element_text(size = 11, face = "bold"),
    legend.text = element_text(size = 10),
    legend.key.size = unit(1.2, "lines"),
    legend.key.width = unit(1.5, "lines"),
    legend.margin = margin(5, 5, 5, 5),
    legend.box.margin = margin(0, 0, 8, 0)
  )

make_effect_data <- function(data, model, predictor,
                             x_label, panel_label) {
  
  x_seq <- seq(
    min(data[[predictor]], na.rm = TRUE),
    max(data[[predictor]], na.rm = TRUE),
    length.out = 100
  )
  
  med_clarity  <- median(data$ethical_clarity_score, na.rm = TRUE)
  med_lcs      <- median(data$linguistic_comprehensibility_score, na.rm = TRUE)
  med_burden   <- median(data$cognitive_burden_score, na.rm = TRUE)
  
  newdat <- tibble(
    ethical_clarity_score              = med_clarity,
    linguistic_comprehensibility_score = med_lcs,
    cognitive_burden_score             = med_burden,
    start_year_c                       = 0,
    log_enrollment_c                   = 0
  )
  
  newdat <- newdat[rep(1, length(x_seq)), ]
  newdat[[predictor]] <- x_seq
  
  probs <- as_tibble(predict(model, newdata = newdat, type = "probs"))
  
  # Create the effect data frame first, then rename
  effect_df <- bind_cols(
    tibble(
      predictor_value = x_seq,
      predictor_name  = predictor,
      x_label         = x_label,
      panel_label     = panel_label
    ),
    probs
  )
  
  # Get original column names from probs
  original_cols <- names(probs)
  
  # Pivot longer using original column names
  effect_df <- effect_df %>%
    pivot_longer(
      cols = all_of(original_cols),
      names_to  = "trial_status_category",
      values_to = "predicted_prob"
    )
  
  # Map original names to labels
  status_labels_map <- c(
    "completed"           = "Completed",
    "terminated_accrual"  = "Terminated: poor accrual",
    "terminated_other"    = "Terminated: other reasons"
  )
  
  effect_df <- effect_df %>%
    mutate(
      trial_status_category = factor(
        status_labels_map[trial_status_category],
        levels = c("Completed", "Terminated: poor accrual", "Terminated: other reasons")
      )
    )
  
  effect_df
}

eff_clarity <- make_effect_data(
  trials_model, multinom_fit,
  "ethical_clarity_score",
  "Ethical clarity score",
  "A. Ethical clarity"
)

eff_lcs <- make_effect_data(
  trials_model, multinom_fit,
  "linguistic_comprehensibility_score",
  "Linguistic comprehensibility score",
  "B. Linguistic comprehensibility"
)

eff_burden <- make_effect_data(
  trials_model, multinom_fit,
  "cognitive_burden_score",
  "Cognitive burden score",
  "C. Cognitive burden"
)

# ---- Function to build each panel WITHOUT data points ----

plot_effect_panel <- function(effect_df) {
  
  ggplot(effect_df, aes(x = predictor_value, y = predicted_prob,
                        color = trial_status_category,
                        fill = trial_status_category,
                        group = trial_status_category)) +
    # 1. Add filled areas under curves
    geom_ribbon(
      aes(ymin = 0, ymax = predicted_prob),
      alpha = 0.25,
      color = NA
    ) +
    # 2. Add probability curves
    geom_line(linewidth = 1.2) +
    scale_colour_manual(
      values = status_palette, 
      name = "Trial status"
    ) +
    scale_fill_manual(
      values = status_palette, 
      name = "Trial status"
    ) +
    scale_y_continuous(
      breaks = seq(0, 1, 0.2),
      limits = c(0, 1),
      expand = c(0.01, 0),
      labels = scales::label_percent(accuracy = 1)
    ) +
    labs(
      x     = unique(effect_df$x_label),
      y     = "Predicted probability",
      title = unique(effect_df$panel_label)
    ) +
    pub_theme
}

p_clarity <- plot_effect_panel(eff_clarity)
p_lcs     <- plot_effect_panel(eff_lcs)
p_burden  <- plot_effect_panel(eff_burden)

# Combine plots with shared legend at top
combined_plot <- (
  p_clarity + p_lcs + p_burden +
    plot_layout(nrow = 1, guides = "collect")
) & theme(legend.position = "bottom")


# 5. Save figure
# -------------------------------------------------------------------------

plot_dir <- file.path("icf_2", "tabular_data", "plots")
if (!dir.exists(plot_dir)) {
  dir.create(plot_dir, recursive = TRUE)
}

fig_path <- file.path(plot_dir, "multinomial_ethics_effects.png")

ggsave(
  filename = fig_path,
  plot     = combined_plot,
  width    = 14,
  height   = 5,
  dpi      = 600,
  bg       = "white"
)

cat("\n multinomial effect plot saved to:", fig_path, "\n")