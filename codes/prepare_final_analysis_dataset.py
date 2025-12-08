#!/usr/bin/env python3
"""
Prepare final minimal dataset for modelling ethical–linguistic predictors
of trial outcomes.

Source:
    icf_2/tabular_data/trials_with_operational_duration.json

Kept columns in final dataset:
    nct_id
    trial_status_category
    poor_accrual_termination

    duration_operational_days
    start_year

    actual_enrollment
    log_enrollment

    ethical_clarity_score
    linguistic_comprehensibility_score
    cognitive_burden_score

Steps:
  1. Load source JSON.
  2. Filter out trials with ethical_clarity_score == 0.0.
  3. De-duplicate on nct_id.
  4. Recode overall_status -> trial_status_category:
        "COMPLETED"          -> "completed"
        "TERMINATED_accrual" -> "terminated_accrual"
        "TERMINATED_other"   -> "terminated_other"
     Drop any records that do not map cleanly.
  5. Convert numeric fields.
  6. Restrict to trials with start_year >= 2013.
  7. Remove outliers in actual_enrollment (upper IQR rule).
  8. Derive:
        poor_accrual_termination = 1 if trial_status_category == "terminated_accrual"
                                   0 otherwise
        log_enrollment           = ln(actual_enrollment)
                                   (rows with non-positive or missing enrolment are dropped)
  9. Enforce non-missingness for all required fields.
 10. Print summary statistics of the final dataset.
 11. Save JSON and CSV with only the required columns.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, List, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path("icf_2")
TABULAR_DIR = BASE_DIR / "tabular_data"

INPUT_FILE = TABULAR_DIR / "trials_with_operational_duration.json"

OUTPUT_JSON = TABULAR_DIR / "trials_modelling_dataset.json"
OUTPUT_CSV = TABULAR_DIR / "trials_modelling_dataset.csv"

MISSING_LABEL = "MISSING"

# Final column order for modelling
FINAL_COLUMNS: List[str] = [
    "nct_id",
    "trial_status_category",
    "poor_accrual_termination",
    "duration_operational_days",
    "start_year",
    "actual_enrollment",
    "log_enrollment",
    "ethical_clarity_score",
    "linguistic_comprehensibility_score",
    "cognitive_burden_score",
]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def load_trials(path: Path) -> pd.DataFrame:
    """
    Load the trial-level JSON file into a pandas DataFrame.
    """
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        records = json.load(fh)

    if not isinstance(records, list):
        raise ValueError("Expected a list of records in the JSON file.")

    return pd.DataFrame(records)


def is_scalar_missing(value: Any) -> bool:
    """
    Treat common NA-like scalar values as missing.

    Missing if:
        - None
        - NaN (pandas missing)
        - empty string
        - 'NA', 'N/A', 'NOT APPLICABLE' (case-insensitive)
    """
    if value is None:
        return True

    if isinstance(value, str):
        s = value.strip()
        if not s:
            return True
        s_upper = s.upper()
        if s_upper in {"NA", "N/A", "NOT APPLICABLE", "NOT_APPLICABLE"}:
            return True

    try:
        if bool(pd.isna(value)):
            return True
    except Exception:
        # If pd.isna cannot handle the type, treat as not missing.
        pass

    return False


def recode_trial_status(overall_status: Any) -> Optional[str]:
    """
    Recode ClinicalTrials.gov overall_status into the analysis category.

    Mapping:
        "COMPLETED"          -> "completed"
        "TERMINATED_accrual" -> "terminated_accrual"
        "TERMINATED_other"   -> "terminated_other"

    Returns None if the status does not fit one of the three categories.
    """
    if overall_status is None:
        return None

    s = str(overall_status).strip()
    if not s:
        return None

    if s.upper() == "COMPLETED":
        return "completed"
    if s == "TERMINATED_accrual":
        return "terminated_accrual"
    if s == "TERMINATED_other":
        return "terminated_other"

    # Any other status is not part of the primary modelling dataset.
    return None


def compute_log_enrolment(value: Any) -> Optional[float]:
    """
    Compute natural logarithm of actual enrolment.

    Returns None if:
        - value is missing
        - value is non-numeric
        - value <= 0
    """
    if value is None:
        return None

    try:
        v = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(v) or v <= 0:
        return None

    return math.log(v)


def is_missing_covariate(value: Any) -> bool:
    """
    Helper to detect missing covariate values for the final dataset.
    """
    return is_scalar_missing(value)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    logging.info("Loading trial data from %s", INPUT_FILE)
    df = load_trials(INPUT_FILE)
    logging.info("Loaded %d records", len(df))

    # Snapshot: initial counts by raw overall_status
    if "overall_status" in df.columns:
        logging.info("Initial trial counts by overall_status (raw):")
        print(
            df["overall_status"]
            .fillna(MISSING_LABEL)
            .astype(str)
            .str.strip()
            .replace({"": MISSING_LABEL})
            .value_counts()
            .sort_index()
            .to_string()
        )

    # ------------------------------------------------------------------
    # 1. Filter out trials with ethical_clarity_score == 0.0
    # ------------------------------------------------------------------
    if "ethical_clarity_score" not in df.columns:
        raise ValueError(
            "Column 'ethical_clarity_score' is required for filtering but is missing."
        )

    before_clarity = len(df)
    clarity = pd.to_numeric(df["ethical_clarity_score"], errors="coerce")
    keep_mask = clarity.isna() | (clarity != 0.0)
    df = df.loc[keep_mask].copy()
    after_clarity = len(df)

    logging.info(
        "Filtered out %d trials with ethical_clarity_score == 0.0 (%d -> %d).",
        before_clarity - after_clarity,
        before_clarity,
        after_clarity,
    )

    # ------------------------------------------------------------------
    # 2. De-duplicate on nct_id
    # ------------------------------------------------------------------
    if "nct_id" not in df.columns:
        raise ValueError("Column 'nct_id' is required but missing from the dataset.")

    before_dedup = len(df)
    df = df.sort_values("nct_id").drop_duplicates(subset=["nct_id"], keep="first")
    after_dedup = len(df)

    logging.info(
        "De-duplicated NCT IDs: %d duplicates removed (%d -> %d).",
        before_dedup - after_dedup,
        before_dedup,
        after_dedup,
    )

    # ------------------------------------------------------------------
    # 3. Recode overall_status -> trial_status_category
    # ------------------------------------------------------------------
    if "overall_status" not in df.columns:
        raise ValueError(
            "Column 'overall_status' is required for recoding but is missing."
        )

    df["trial_status_category"] = df["overall_status"].apply(recode_trial_status)

    before_status_filter = len(df)
    df = df[df["trial_status_category"].notna()].copy()
    after_status_filter = len(df)

    logging.info(
        "Dropped %d trials with non-modellable overall_status (%d -> %d).",
        before_status_filter - after_status_filter,
        before_status_filter,
        after_status_filter,
    )

    logging.info("Trial counts by trial_status_category (after status recoding):")
    print(
        df["trial_status_category"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # ------------------------------------------------------------------
    # 4. Convert numeric columns
    # ------------------------------------------------------------------
    df["duration_operational_days"] = pd.to_numeric(
        df.get("duration_operational_days"), errors="coerce"
    )
    df["start_year"] = pd.to_numeric(df.get("start_year"), errors="coerce")
    df["actual_enrollment"] = pd.to_numeric(df.get("actual_enrollment"), errors="coerce")
    df["ethical_clarity_score"] = pd.to_numeric(
        df.get("ethical_clarity_score"), errors="coerce"
    )

    if "linguistic_comprehensibility_score" not in df.columns:
        raise ValueError(
            "Column 'linguistic_comprehensibility_score' is required but missing."
        )
    if "cognitive_burden_score" not in df.columns:
        raise ValueError(
            "Column 'cognitive_burden_score' is required but missing."
        )

    df["linguistic_comprehensibility_score"] = pd.to_numeric(
        df.get("linguistic_comprehensibility_score"), errors="coerce"
    )
    df["cognitive_burden_score"] = pd.to_numeric(
        df.get("cognitive_burden_score"), errors="coerce"
    )

    # ------------------------------------------------------------------
    # 5. Restrict to contemporary trials (start_year >= 2013)
    # ------------------------------------------------------------------
    before_year_filter = len(df)
    df = df[df["start_year"] >= 2013].copy()
    after_year_filter = len(df)

    logging.info(
        "Filtered out %d trials with start_year < 2013 (%d -> %d).",
        before_year_filter - after_year_filter,
        before_year_filter,
        after_year_filter,
    )

    # ------------------------------------------------------------------
    # 6. Remove outliers in actual_enrollment (upper IQR rule)
    # ------------------------------------------------------------------
    enrol_series = df["actual_enrollment"].dropna()

    q1 = enrol_series.quantile(0.25)
    q3 = enrol_series.quantile(0.75)
    iqr = q3 - q1
    upper_cutoff = q3 + 1.5 * iqr

    outlier_mask = df["actual_enrollment"] > upper_cutoff
    n_outliers = int(outlier_mask.sum())

    if n_outliers > 0:
        logging.info(
            "Detected %d enrolment outliers using upper IQR rule "
            "(Q1=%.2f, Q3=%.2f, IQR=%.2f, upper_cutoff=%.2f).",
            n_outliers, q1, q3, iqr, upper_cutoff,
        )
        logging.info("Trial status categories of removed enrolment outliers:")
        print(
            df.loc[outlier_mask, "trial_status_category"]
            .value_counts()
            .sort_index()
            .to_string()
        )
        df = df.loc[~outlier_mask].copy()
        logging.info(
            "Dataset size after removing enrolment outliers: %d trials.",
            len(df),
        )
    else:
        logging.info(
            "No enrolment outliers detected using upper IQR rule "
            "(Q1=%.2f, Q3=%.2f, IQR=%.2f, upper_cutoff=%.2f).",
            q1, q3, iqr, upper_cutoff,
        )

    # ------------------------------------------------------------------
    # 7. Derive poor_accrual_termination and log_enrollment
    # ------------------------------------------------------------------
    df["poor_accrual_termination"] = (
        df["trial_status_category"] == "terminated_accrual"
    ).astype(int)

    df["log_enrollment"] = df["actual_enrollment"].apply(compute_log_enrolment)

    # ------------------------------------------------------------------
    # 8. Enforce non-missingness on required fields
    # ------------------------------------------------------------------
    required_cols = [
        "nct_id",
        "trial_status_category",
        "poor_accrual_termination",
        "duration_operational_days",
        "start_year",
        "actual_enrollment",
        "log_enrollment",
        "ethical_clarity_score",
        "linguistic_comprehensibility_score",
        "cognitive_burden_score",
    ]

    missing_required = [c for c in required_cols if c not in df.columns]
    if missing_required:
        raise ValueError(
            f"The following required columns are missing from the dataset: {missing_required}"
        )

    before_cov_filter = len(df)

    missing_any = pd.Series(False, index=df.index)
    for col in required_cols:
        missing_col = df[col].apply(is_missing_covariate)
        missing_any |= missing_col

    df_final = df.loc[~missing_any].copy()
    after_cov_filter = len(df_final)

    logging.info(
        "Removed %d trials with at least one missing required field (%d -> %d).",
        before_cov_filter - after_cov_filter,
        before_cov_filter,
        after_cov_filter,
    )

    # ------------------------------------------------------------------
    # 9. Final status counts and summary statistics
    # ------------------------------------------------------------------
    logging.info("Final trial counts by trial_status_category:")
    print(
        df_final["trial_status_category"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    n_poor = int(df_final["poor_accrual_termination"].sum())
    n_total = len(df_final)
    logging.info(
        "Final number of poor_accrual_termination = 1: %d of %d trials",
        n_poor,
        n_total,
    )

    # Numeric summary statistics
    logging.info("Summary statistics for numeric variables in final dataset:")
    numeric_summary = df_final.describe().T
    print(numeric_summary.to_string())

    # ------------------------------------------------------------------
    # 10. Keep only the required columns, in the specified order
    # ------------------------------------------------------------------
    df_final = df_final[FINAL_COLUMNS].copy()

    # ------------------------------------------------------------------
    # 11. Save final dataset (JSON + CSV)
    # ------------------------------------------------------------------
    logging.info(
        "Writing final modelling dataset to %s and %s",
        OUTPUT_JSON,
        OUTPUT_CSV,
    )

    # JSON
    records_out = df_final.to_dict(orient="records")
    with OUTPUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(records_out, fh, indent=2, ensure_ascii=False)

    # CSV
    df_final.to_csv(OUTPUT_CSV, index=False)

    logging.info("Final modelling dataset contains %d trials", len(df_final))


if __name__ == "__main__":
    main()
