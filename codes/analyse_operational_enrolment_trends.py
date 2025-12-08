#!/usr/bin/env python3
"""
Operational duration, enrolment, and temporal trends for ICF trials.

This script uses:
    icf_2/tabular_data/trials_with_operational_duration.json

It focuses on:
  (1) Operational duration by overall_status
  (2) Actual enrolment by overall_status
  (3) Temporal trends by start_year, stratified by overall_status:
        - number of trials per year
        - median operational duration per year
        - median actual enrolment per year

All plots are stratified by overall_status; there are no overall-only plots.

Outputs
-------
  Summary tables (CSV) under:
      icf_2/tabular_data/analysis/

  Publication-ready plots (PNG) under:
      icf_2/tabular_data/analysis_plots/
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path("icf_2")
TABULAR_DIR = BASE_DIR / "tabular_data"
INPUT_FILE = TABULAR_DIR / "trials_with_operational_duration.json"

ANALYSIS_TABLE_DIR = TABULAR_DIR / "analysis"
ANALYSIS_PLOT_DIR = TABULAR_DIR / "analysis_plots"

MISSING_LABEL = "MISSING"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


# ---------------------------------------------------------------------------
# Data loading / cleaning helpers
# ---------------------------------------------------------------------------

def load_data(path: Path) -> pd.DataFrame:
    """
    Load the JSON file of trial records into a pandas DataFrame.
    """
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        records = json.load(fh)

    if not isinstance(records, list):
        raise ValueError("Expected a list of records in the JSON file.")

    df = pd.DataFrame(records)
    return df


def normalise_status(df: pd.DataFrame) -> pd.Series:
    """
    Return a clean overall_status Series with missing values labelled.
    """
    status = df.get("overall_status").copy()
    status = status.fillna("").astype(str).str.strip()
    status = status.replace({"": MISSING_LABEL})
    return status


def ensure_numeric(series: pd.Series) -> pd.Series:
    """
    Coerce a Series to numeric, preserving NaN for non-convertible values.
    """
    return pd.to_numeric(series, errors="coerce")


# ---------------------------------------------------------------------------
# Analysis 1: Numeric summaries by status
# ---------------------------------------------------------------------------

def summarise_numeric_by_status(
    df: pd.DataFrame,
    value_col: str,
    status_col: str = "overall_status_clean",
) -> pd.DataFrame:
    """
    Summary statistics for a numeric column stratified by overall_status.

    Statistics:
        - count (non-missing)
        - median
        - 25th percentile (q1)
        - 75th percentile (q3)
        - min
        - max
    """
    working = df[[status_col, value_col]].copy()
    working = working.dropna(subset=[value_col])

    if working.empty:
        logging.warning("No non-missing values for %s; summary will be empty.", value_col)
        return pd.DataFrame()

    grouped = working.groupby(status_col)[value_col]

    summary = grouped.agg(
        count="count",
        median="median",
        q1=lambda s: s.quantile(0.25),
        q3=lambda s: s.quantile(0.75),
        min="min",
        max="max",
    ).reset_index()

    return summary


def boxplot_by_status(
    df: pd.DataFrame,
    value_col: str,
    status_col: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    """
    Produce a boxplot of a numeric variable stratified by status.
    """
    working = df[[status_col, value_col]].dropna(subset=[value_col]).copy()
    if working.empty:
        logging.warning("No data for boxplot %s; skipping.", value_col)
        return

    statuses = sorted(working[status_col].unique())
    data = [working.loc[working[status_col] == s, value_col].values for s in statuses]

    plt.figure(figsize=(8, 5))
    plt.boxplot(data, labels=statuses, showmeans=False)
    plt.xlabel("Overall status")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# Analysis 2: Time trends by year, stratified by status
# ---------------------------------------------------------------------------

def summarise_trials_per_year_by_status(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute trial counts per start_year, stratified by overall_status_clean.
    """
    working = df[["start_year", "overall_status_clean"]].copy()
    working = working.dropna(subset=["start_year"])
    working["start_year"] = working["start_year"].astype(int)

    if working.empty:
        logging.warning("No non-missing start_year; trial-count summary will be empty.")
        return pd.DataFrame()

    by_status = (
        working.groupby(["start_year", "overall_status_clean"])
        .size()
        .reset_index(name="n_trials")
        .sort_values(["start_year", "overall_status_clean"])
    )

    return by_status


def summarise_numeric_per_year_by_status(
    df: pd.DataFrame,
    value_col: str,
) -> pd.DataFrame:
    """
    Compute the median of a numeric column per start_year and status.

    Returns a DataFrame with:
        start_year, overall_status_clean, median_<value_col>
    """
    working = df[["start_year", "overall_status_clean", value_col]].copy()
    working = working.dropna(subset=["start_year", value_col])
    working["start_year"] = working["start_year"].astype(int)

    if working.empty:
        logging.warning(
            "No non-missing start_year/%s; yearly median summary will be empty.",
            value_col,
        )
        return pd.DataFrame()

    by_status = (
        working.groupby(["start_year", "overall_status_clean"])[value_col]
        .median()
        .reset_index(name=f"median_{value_col}")
        .sort_values(["start_year", "overall_status_clean"])
    )

    return by_status


def lineplot_per_year_by_status(
    df: pd.DataFrame,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """
    Line plot of a value over start_year, separate line per status.

    Expects columns:
        - start_year
        - overall_status_clean
        - one value column (e.g. 'n_trials' or 'median_duration_operational_days')
    """
    if df.empty:
        logging.warning("Empty dataframe for %s; skipping plot.", title)
        return

    x_col = "start_year"
    status_col = "overall_status_clean"
    value_cols = [c for c in df.columns if c not in {x_col, status_col}]
    if not value_cols:
        logging.warning("No value column found for %s; skipping plot.", title)
        return
    value_col = value_cols[0]

    plt.figure(figsize=(9, 6))

    for status in sorted(df[status_col].unique()):
        subset = df[df[status_col] == status]
        plt.plot(
            subset[x_col],
            subset[value_col],
            marker="o",
            label=status,
        )

    plt.xlabel("Start year")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(sorted(df[x_col].unique()), rotation=45, ha="right")
    plt.legend(title="Overall status")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# Main analysis pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    logging.info("Loading data from %s", INPUT_FILE)
    df = load_data(INPUT_FILE)
    logging.info("Loaded %d records", len(df))

    # Normalise status and ensure numeric fields
    df["overall_status_clean"] = normalise_status(df)

    if "duration_operational_days" in df.columns:
        df["duration_operational_days"] = ensure_numeric(
            df["duration_operational_days"]
        )
    else:
        df["duration_operational_days"] = np.nan

    if "actual_enrollment" in df.columns:
        df["actual_enrollment"] = ensure_numeric(df["actual_enrollment"])
    else:
        df["actual_enrollment"] = np.nan

    if "start_year" not in df.columns:
        logging.warning("Column 'start_year' not present; year-based analyses will be empty.")
        df["start_year"] = np.nan

    ANALYSIS_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Operational duration by status
    # ------------------------------------------------------------------
    logging.info("Summarising operational duration by overall_status")
    dur_summary = summarise_numeric_by_status(
        df,
        value_col="duration_operational_days",
        status_col="overall_status_clean",
    )
    dur_summary.to_csv(
        ANALYSIS_TABLE_DIR / "duration_operational_by_status.csv",
        index=False,
    )
    logging.info("Operational duration summary by status:")
    print(dur_summary.to_string(index=False))

    boxplot_by_status(
        df,
        value_col="duration_operational_days",
        status_col="overall_status_clean",
        ylabel="Operational duration (days)",
        title="Operational duration by overall status",
        output_path=ANALYSIS_PLOT_DIR / "duration_by_status_boxplot.png",
    )

    # ------------------------------------------------------------------
    # 2. Actual enrolment by status
    # ------------------------------------------------------------------
    logging.info("Summarising actual enrolment by overall_status")
    enrol_summary = summarise_numeric_by_status(
        df,
        value_col="actual_enrollment",
        status_col="overall_status_clean",
    )
    enrol_summary.to_csv(
        ANALYSIS_TABLE_DIR / "actual_enrolment_by_status.csv",
        index=False,
    )
    logging.info("Actual enrolment summary by status:")
    print(enrol_summary.to_string(index=False))

    boxplot_by_status(
        df,
        value_col="actual_enrollment",
        status_col="overall_status_clean",
        ylabel="Actual enrolment (participants)",
        title="Actual enrolment by overall status",
        output_path=ANALYSIS_PLOT_DIR / "enrolment_by_status_boxplot.png",
    )

    # ------------------------------------------------------------------
    # 3. Temporal trends by year (all stratified by status)
    # ------------------------------------------------------------------
    logging.info("Summarising time trends by start_year (stratified by status)")

    # 3a. Number of trials per year by status
    trials_year_status = summarise_trials_per_year_by_status(df)
    trials_year_status.to_csv(
        ANALYSIS_TABLE_DIR / "trials_per_year_by_status.csv",
        index=False,
    )

    lineplot_per_year_by_status(
        trials_year_status,
        title="Number of trials initiated per year by overall status",
        ylabel="Number of trials (per year, per status)",
        output_path=ANALYSIS_PLOT_DIR / "trials_per_year_by_status.png",
    )

    # 3b. Median operational duration per year by status
    dur_year_status = summarise_numeric_per_year_by_status(
        df,
        value_col="duration_operational_days",
    )
    dur_year_status.to_csv(
        ANALYSIS_TABLE_DIR / "median_duration_per_year_by_status.csv",
        index=False,
    )

    lineplot_per_year_by_status(
        dur_year_status,
        title="Median operational duration by start year and overall status",
        ylabel="Median operational duration (days)",
        output_path=ANALYSIS_PLOT_DIR / "median_duration_per_year_by_status.png",
    )

    # 3c. Median actual enrolment per year by status
    enrol_year_status = summarise_numeric_per_year_by_status(
        df,
        value_col="actual_enrollment",
    )
    enrol_year_status.to_csv(
        ANALYSIS_TABLE_DIR / "median_enrolment_per_year_by_status.csv",
        index=False,
    )

    lineplot_per_year_by_status(
        enrol_year_status,
        title="Median actual enrolment by start year and overall status",
        ylabel="Median actual enrolment (participants)",
        output_path=ANALYSIS_PLOT_DIR / "median_enrolment_per_year_by_status.png",
    )

    logging.info("Operational/enrolment analysis complete.")
    logging.info("Summary tables: %s", ANALYSIS_TABLE_DIR)
    logging.info("Plots:          %s", ANALYSIS_PLOT_DIR)


if __name__ == "__main__":
    main()
