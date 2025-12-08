#!/usr/bin/env Rscript
# Secondary model: binary logistic regression for accrual-related failure.
#
# Outcome:
#   poor_accrual_termination (1 = terminated_accrual, 0 = otherwise)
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
# Data source:
#   icf_2/tabular_data/trials_modelling_dataset.csv
#
# Outputs:
#   - Console summary with odds ratios and 95% CIs
#   - Three-panel predicted probability plot:
#       icf_2/tabular_data/plots/binary_accrual_ethics_effects.png

suppressPackageStartupMessages({
  library(tidyverse)
  library(broom)
  library(patchwork)
})


# 1. Load data
# -------------------------------------------------------------------------

data_path <- file.path("icf_2", "tabular_data", "trials_modelling_dataset.csv")
if (!file.exists(data_path)) {
  stop("Could not find modelling dataset at: ", data_path)
}

trials <- readr::read_csv(data_path, show_col_types = FALSE)

required_cols <- c(
  "nct_id",
  "trial_status_category",
  "poor_accrual_termination",
  "start_year",
  "log_enrollment",
  "ethical_clarity_score",
  "linguistic_comprehensibility_score",
  "cognitive_burden_score"
)
missing_cols <- setdiff(required_cols, names(trials))
if (length(missing_cols) > 0L) {
  stop("Missing columns in dataset: ", paste(missing_cols, collapse = ", "))
}


# 2. Prepare variables
# -------------------------------------------------------------------------

trials <- trials %>%
  mutate(
    poor_accrual_termination = as.integer(poor_accrual_termination),
    start_year_c             = start_year - mean(start_year, na.rm = TRUE),
    log_enrollment_c         = log_enrollment - mean(log_enrollment, na.rm = TRUE)
  )

model_vars <- c(
  "poor_accrual_termination",
  "ethical_clarity_score",
  "linguistic_comprehensibility_score",
  "cognitive_burden_score",
  "start_year_c",
  "log_enrollment_c"
)

trials_model <- trials %>%
  drop_na(all_of(model_vars)) %>%
  mutate(
    accrual_outcome = factor(
      if_else(
        poor_accrual_termination == 1L,
        "Terminated for poor accrual",
        "Not terminated for poor accrual"
      ),
      levels = c("Not terminated for poor accrual",
                 "Terminated for poor accrual")
    )
  )

cat("Number of trials included in binary model:",
    nrow(trials_model), "\n\n")


# 3. Fit binary logistic regression
# -------------------------------------------------------------------------

logit_formula <- poor_accrual_termination ~
  ethical_clarity_score +
  linguistic_comprehensibility_score +
  cognitive_burden_score +
  start_year_c +
  log_enrollment_c

logit_fit <- glm(
  formula = logit_formula,
  data    = trials_model,
  family  = binomial(link = "logit")
)

cat("Binary logistic regression fitted.\n\n")

or_table <- broom::tidy(logit_fit, exponentiate = TRUE, conf.int = TRUE)
cat("Odds ratios (terminated_accrual vs other):\n")
print(or_table)


# 4. Effect curves – both classes with confidence intervals
# -------------------------------------------------------------------------

status_palette <- c(
  "Not terminated for poor accrual" = "#2C7BB6",
  "Terminated for poor accrual"     = "#D7191C"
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

make_effect_data_bin <- function(data, model, predictor,
                                 x_label, panel_label) {
  
  x_seq <- seq(
    from = min(data[[predictor]], na.rm = TRUE),
    to   = max(data[[predictor]], na.rm = TRUE),
    length.out = 100L
  )
  
  med_clarity <- median(data$ethical_clarity_score, na.rm = TRUE)
  med_lcs     <- median(data$linguistic_comprehensibility_score, na.rm = TRUE)
  med_burden  <- median(data$cognitive_burden_score, na.rm = TRUE)
  
  newdat <- tibble(
    ethical_clarity_score              = med_clarity,
    linguistic_comprehensibility_score = med_lcs,
    cognitive_burden_score             = med_burden,
    start_year_c                       = 0,
    log_enrollment_c                   = 0
  )
  
  newdat <- newdat[rep(1, length(x_seq)), ]
  newdat[[predictor]] <- x_seq
  
  # Get predictions with standard errors
  pred_obj <- predict(model, newdata = newdat, type = "link", se.fit = TRUE)
  
  # Calculate confidence intervals on logit scale
  logit_fit <- pred_obj$fit
  logit_se  <- pred_obj$se.fit
  
  logit_lower <- logit_fit - 1.96 * logit_se
  logit_upper <- logit_fit + 1.96 * logit_se
  
  # Transform to probability scale
  p1 <- plogis(logit_fit)
  p1_lower <- plogis(logit_lower)
  p1_upper <- plogis(logit_upper)
  
  p0 <- 1 - p1
  p0_lower <- 1 - p1_upper
  p0_upper <- 1 - p1_lower
  
  bind_rows(
    tibble(
      predictor_value = x_seq,
      predicted_prob  = p0,
      prob_lower      = p0_lower,
      prob_upper      = p0_upper,
      accrual_outcome = "Not terminated for poor accrual"
    ),
    tibble(
      predictor_value = x_seq,
      predicted_prob  = p1,
      prob_lower      = p1_lower,
      prob_upper      = p1_upper,
      accrual_outcome = "Terminated for poor accrual"
    )
  ) %>%
    mutate(
      accrual_outcome = factor(
        accrual_outcome,
        levels = c("Not terminated for poor accrual",
                   "Terminated for poor accrual")
      ),
      x_label     = x_label,
      panel_label = panel_label
    )
}

eff_clarity <- make_effect_data_bin(
  trials_model, logit_fit,
  "ethical_clarity_score",
  "Ethical clarity score",
  "A. Ethical clarity"
)

eff_lcs <- make_effect_data_bin(
  trials_model, logit_fit,
  "linguistic_comprehensibility_score",
  "Linguistic comprehensibility score",
  "B. Linguistic comprehensibility"
)

eff_burden <- make_effect_data_bin(
  trials_model, logit_fit,
  "cognitive_burden_score",
  "Cognitive burden score",
  "C. Cognitive burden"
)

plot_effect_panel_bin <- function(effect_df) {
  
  ggplot(effect_df, aes(x = predictor_value, y = predicted_prob, 
                        color = accrual_outcome, fill = accrual_outcome,
                        group = accrual_outcome)) +
    # Confidence interval ribbons
    geom_ribbon(
      aes(ymin = prob_lower, ymax = prob_upper),
      alpha = 0.25,
      color = NA,
      linewidth = 0
    ) +
    # Main lines
    geom_line(linewidth = 1.2) +
    scale_colour_manual(
      values = status_palette, 
      name = "Outcome"
    ) +
    scale_fill_manual(
      values = status_palette, 
      name = "Outcome"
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

p_clarity <- plot_effect_panel_bin(eff_clarity)
p_lcs     <- plot_effect_panel_bin(eff_lcs)
p_burden  <- plot_effect_panel_bin(eff_burden)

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

fig_path <- file.path(plot_dir, "binary_accrual_ethics_effects.png")

ggsave(
  filename = fig_path,
  plot     = combined_plot,
  width    = 14,
  height   = 5,
  dpi      = 600,
  bg       = "white"
)

cat("\nbinary accrual effect plot saved to:", fig_path, "\n")