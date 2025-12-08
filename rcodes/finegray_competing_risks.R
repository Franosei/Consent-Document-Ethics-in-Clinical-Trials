#!/usr/bin/env Rscript
# Advanced validation model:
# Fine–Gray subdistribution hazard model for accrual-related failure
# with competing risks.
#
# Event time:
#   duration_operational_days
#
# Cause indicator:
#   1 = terminated_accrual      (event of interest)
#   2 = terminated_other        (competing event)
#   0 = completed               (censored)
#
# Predictors:
#   ethical_clarity_score
#   linguistic_comprehensibility_score
#   cognitive_burden_score
#   start_year (centred)
#   log_enrollment (centred)
#
# Data source:
#   icf_2/tabular_data/trials_modelling_dataset.csv
#
# Outputs:
#   - Subdistribution hazard ratios (console)
#   - Cumulative incidence plot:
#       icf_2/tabular_data/plots/cif_poor_accrual_vs_other.png

suppressPackageStartupMessages({
  library(tidyverse)
  library(cmprsk)
  library(scales)
})

# Optional but helpful if running interactively:
rm(list = ls())


# 1. Load and check data
# -------------------------------------------------------------------------

data_path <- file.path("icf_2", "tabular_data", "trials_modelling_dataset.csv")
if (!file.exists(data_path)) {
  stop("Could not find modelling dataset at: ", data_path)
}

trials <- readr::read_csv(data_path, show_col_types = FALSE)

required_cols <- c(
  "nct_id",
  "trial_status_category",
  "duration_operational_days",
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


# 2. Construct time and cause variables for Fine–Gray
# -------------------------------------------------------------------------

trials_fg <- trials %>%
  mutate(
    # Cause indicator for Fine–Gray
    fg_status = case_when(
      trial_status_category == "terminated_accrual" ~ 1L,
      trial_status_category == "terminated_other"   ~ 2L,
      trial_status_category == "completed"          ~ 0L,
      TRUE                                          ~ NA_integer_
    ),
    # Centre design-stage covariates
    start_year_c     = start_year - mean(start_year, na.rm = TRUE),
    log_enrollment_c = log_enrollment - mean(log_enrollment, na.rm = TRUE)
  ) %>%
  drop_na(
    fg_status,
    duration_operational_days,
    ethical_clarity_score,
    linguistic_comprehensibility_score,
    cognitive_burden_score,
    start_year_c,
    log_enrollment_c
  )

cat("Number of trials included in Fine–Gray model:",
    nrow(trials_fg), "\n\n")

ftime   <- trials_fg$duration_operational_days
fstatus <- trials_fg$fg_status


# 3. Fit Fine–Gray subdistribution hazard model (event = poor accrual)
# -------------------------------------------------------------------------

covariate_matrix <- trials_fg %>%
  transmute(
    ethical_clarity_score,
    linguistic_comprehensibility_score,
    cognitive_burden_score,
    start_year_c,
    log_enrollment_c
  ) %>%
  as.matrix()

fg_fit <- cmprsk::crr(
  ftime    = ftime,
  fstatus  = fstatus,
  cov1     = covariate_matrix,
  failcode = 1,   # event of interest: terminated_accrual
  cencode  = 0    # completed = censored
)

cat("Fine–Gray model fitted (event of interest: termination for poor accrual).\n\n")


# 4. Summarise subdistribution hazard ratios
# -------------------------------------------------------------------------

beta <- fg_fit$coef
se   <- sqrt(diag(fg_fit$var))
z    <- beta / se
p    <- 2 * pnorm(-abs(z))

HR      <- exp(beta)
HR_low  <- exp(beta - 1.96 * se)
HR_high <- exp(beta + 1.96 * se)

fg_summary <- tibble(
  covariate   = names(beta),
  coef        = as.numeric(beta),
  se          = as.numeric(se),
  z_stat      = as.numeric(z),
  p_value     = as.numeric(p),
  subHR       = as.numeric(HR),
  subHR_lower = as.numeric(HR_low),
  subHR_upper = as.numeric(HR_high)
)

cat("Subdistribution hazard ratios for termination due to poor accrual\n",
    "(Fine–Gray model, competing event = other termination, completion censored):\n\n")

print(fg_summary)


# 5. Descriptive cumulative incidence plot (unadjusted) with confidence intervals
# -------------------------------------------------------------------------

ci_obj <- cmprsk::cuminc(ftime = ftime, fstatus = fstatus)

# Build tidy data frame with confidence intervals
cif1 <- tibble(
  time      = ci_obj$`1 1`$time,
  cif       = ci_obj$`1 1`$est,
  cif_lower = ci_obj$`1 1`$est - 1.96 * sqrt(ci_obj$`1 1`$var),
  cif_upper = ci_obj$`1 1`$est + 1.96 * sqrt(ci_obj$`1 1`$var),
  event     = "Terminated for poor accrual"
)

cif2 <- tibble(
  time      = ci_obj$`1 2`$time,
  cif       = ci_obj$`1 2`$est,
  cif_lower = ci_obj$`1 2`$est - 1.96 * sqrt(ci_obj$`1 2`$var),
  cif_upper = ci_obj$`1 2`$est + 1.96 * sqrt(ci_obj$`1 2`$var),
  event     = "Terminated for other reasons"
)

cif_df <- bind_rows(cif1, cif2)

# Ensure confidence bounds are within [0, 1]
cif_df <- cif_df %>%
  mutate(
    cif_lower = pmax(0, cif_lower),
    cif_upper = pmin(1, cif_upper)
  )

cat("\nFirst few rows of CIF data with confidence intervals:\n")
print(head(cif_df))

# Publication-ready color palette
status_colors <- c(
  "Terminated for poor accrual"  = "#E41A1C",
  "Terminated for other reasons" = "#377EB8"
)

# Publication-ready theme
pub_theme <- theme_bw(base_size = 14, base_family = "sans") +
  theme(
    # Panel
    panel.grid.major = element_line(color = "grey90", linewidth = 0.3),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(color = "black", linewidth = 0.8),
    panel.background = element_rect(fill = "white"),
    
    # Plot
    plot.title = element_text(size = 16, face = "bold", hjust = 0, 
                              margin = margin(b = 10)),
    plot.margin = margin(10, 15, 10, 10),
    
    # Axes
    axis.title = element_text(size = 13, face = "bold"),
    axis.text = element_text(size = 12, color = "black"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.15, "cm"),
    
    # Legend (updated for ggplot2 3.5.0+)
    legend.position.inside = c(0.75, 0.25),
    legend.background = element_rect(fill = "white", color = "black", 
                                     linewidth = 0.5),
    legend.title = element_text(size = 12, face = "bold"),
    legend.text = element_text(size = 11),
    legend.key.size = unit(1.2, "lines"),
    legend.spacing.y = unit(0.3, "cm"),
    legend.margin = margin(6, 8, 6, 8)
  )

# Create publication-ready plot
cif_plot <- ggplot(cif_df, aes(x = time, y = cif, color = event, fill = event)) +
  # Confidence intervals as ribbons
  geom_ribbon(
    aes(ymin = cif_lower, ymax = cif_upper),
    alpha = 0.2,
    color = NA
  ) +
  # Main CIF lines
  geom_step(
    linewidth = 1.1
  ) +
  # Color scales
  scale_color_manual(
    values = status_colors,
    name = "Event type"
  ) +
  scale_fill_manual(
    values = status_colors,
    name = "Event type"
  ) +
  # Axes
  scale_x_continuous(
    breaks = seq(0, 3500, 500),
    limits = c(0, 3500),
    expand = c(0.01, 0)
  ) +
  scale_y_continuous(
    breaks = seq(0, 1, 0.1),
    limits = c(0, 1),
    expand = c(0.01, 0),
    labels = scales::label_percent(accuracy = 1)
  ) +
  # Labels
  labs(
    x = "Operational duration (days)",
    y = "Cumulative incidence",
    title = "Cumulative incidence of trial termination by reason"
  ) +
  # Theme
  pub_theme

# Save plot
plot_dir <- file.path("icf_2", "tabular_data", "plots")
if (!dir.exists(plot_dir)) {
  dir.create(plot_dir, recursive = TRUE)
}

fig_path <- file.path(plot_dir, "cif_poor_accrual_vs_other.png")

ggsave(
  filename = fig_path,
  plot     = cif_plot,
  width    = 9,
  height   = 6,
  dpi      = 600,
  bg = "white"
)

cat("\ncumulative incidence plot saved to:", fig_path, "\n")