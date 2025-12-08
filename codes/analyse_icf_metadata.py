#!/usr/bin/env python3
"""
Descriptive analysis of ICF-derived trial metadata.

This script:

1. Loads:
       icf_2/tabular_data/trials_with_operational_duration.json

2. Produces summary tables and plots for:

   (1) Intervention type distribution by overall_status
       - Handles trials with multiple intervention types per trial
         by exploding the list.
       - Includes explicit reporting of missing intervention_types.

   (2) Phase distribution by overall_status
       - Combines multiple phases into a single label, e.g. ["PHASE2",
         "PHASE3"] → "PHASE2/PHASE3".
       - Treats NA-like values as missing and reports missing phases.

   (3) Number of observations per overall_status
       - Includes a "MISSING" category for records with no status.
       - Also reports missingness of overall_status, intervention_types,
         and phases by overall_status.

Outputs:
   - Prints summary tables to stdout.
   - Saves plots to:
         icf_2/tabular_data/plots/
       as PNG files suitable for publication.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path("icf_2")
TABULAR_DIR = BASE_DIR / "tabular_data"
INPUT_FILE = TABULAR_DIR / "trials_with_operational_duration.json"
PLOT_DIR = TABULAR_DIR / "plots"

MISSING_LABEL = "MISSING"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


# ---------------------------------------------------------------------------
# Data loading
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


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def normalise_status(df: pd.DataFrame) -> pd.Series:
    """
    Return a clean overall_status Series with missing values labelled.
    """
    status = df.get("overall_status").copy()
    status = status.fillna("").astype(str).str.strip()
    status = status.replace({"": MISSING_LABEL})
    return status


def is_scalar_missing(value: Any) -> bool:
    """
    Determine whether a scalar value should be treated as missing.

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
        pass

    return False


def has_missing_list_field(value: Any) -> bool:
    """
    Determine whether a list-like field should be treated as missing.

    Missing if:
        - scalar that is missing according to is_scalar_missing
        - empty list
        - list where all elements are missing according to is_scalar_missing
    """
    if isinstance(value, list):
        if len(value) == 0:
            return True
        non_missing = [v for v in value if not is_scalar_missing(v)]
        return len(non_missing) == 0

    return is_scalar_missing(value)


def build_phase_combo(phases_value: Any) -> str:
    """
    Convert the 'phases' field into a single combined label.

    Rules:
        - Any value that is missing or NA-like is mapped to 'MISSING'.
        - A list of phases is cleaned by removing missing/NA-like elements;
          if nothing remains, 'MISSING' is returned.
        - Multiple remaining phases are joined with '/', preserving order.
    """
    # List of phases
    if isinstance(phases_value, list):
        cleaned: List[str] = []
        for p in phases_value:
            if is_scalar_missing(p):
                continue
            s = str(p).strip()
            if s:
                cleaned.append(s)

        if not cleaned:
            return MISSING_LABEL
        return "/".join(cleaned)

    # Scalars: treat NA-like as missing
    if is_scalar_missing(phases_value):
        return MISSING_LABEL

    label = str(phases_value).strip()
    return label if label else MISSING_LABEL


# ---------------------------------------------------------------------------
# Analysis 1: Intervention distribution by overall_status
# ---------------------------------------------------------------------------

def intervention_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute intervention type counts by overall_status.
    """
    status_clean = normalise_status(df)

    temp = df[["nct_id", "intervention_types"]].copy()
    temp["overall_status"] = status_clean

    temp["intervention_missing"] = temp["intervention_types"].apply(
        has_missing_list_field
    )

    exploded_rows: List[pd.DataFrame] = []

    # Non-missing intervention types
    non_missing = temp[~temp["intervention_missing"]].copy()
    if not non_missing.empty:
        non_missing["intervention_types"] = non_missing["intervention_types"].apply(
            lambda x: x if isinstance(x, list) else [x]
        )
        non_missing = non_missing.explode("intervention_types")
        non_missing["intervention_type_label"] = (
            non_missing["intervention_types"].astype(str).str.strip()
        )
        exploded_rows.append(non_missing)

    # Missing intervention types
    missing = temp[temp["intervention_missing"]].copy()
    if not missing.empty:
        missing["intervention_type_label"] = MISSING_LABEL
        exploded_rows.append(missing)

    if not exploded_rows:
        logging.warning("No intervention data found.")
        return pd.DataFrame(
            columns=["overall_status", "intervention_type", "count"]
        )

    combined = pd.concat(exploded_rows, ignore_index=True)

    summary = (
        combined.groupby(["overall_status", "intervention_type_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["overall_status", "intervention_type_label"])
    )

    return summary


def plot_intervention_distribution(summary: pd.DataFrame, output_path: Path) -> None:
    """
    Create a bar plot of intervention type counts by overall_status.
    """
    if summary.empty:
        logging.warning("Intervention summary is empty; skipping plot.")
        return

    pivot = summary.pivot(
        index="overall_status",
        columns="intervention_type_label",
        values="count",
    ).fillna(0)

    plt.figure(figsize=(10, 6))
    pivot.plot(kind="bar", ax=plt.gca())
    plt.xlabel("Overall status")
    plt.ylabel("Number of trials")
    plt.title("Intervention type distribution by overall status")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# Analysis 2: Phase distribution by overall_status
# ---------------------------------------------------------------------------

def phase_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute phase combination counts by overall_status.

    Each trial's 'phases' list is collapsed into a single label, e.g.
    ["PHASE2", "PHASE3"] -> "PHASE2/PHASE3".
    """
    status_clean = normalise_status(df)

    temp = df[["nct_id", "phases"]].copy()
    temp["overall_status"] = status_clean

    temp["phase_combination"] = temp["phases"].apply(build_phase_combo)

    summary = (
        temp.groupby(["overall_status", "phase_combination"])
        .size()
        .reset_index(name="count")
        .sort_values(["overall_status", "phase_combination"])
    )

    return summary


def plot_phase_distribution(summary: pd.DataFrame, output_path: Path) -> None:
    """
    Create a bar plot of phase combination counts by overall_status.
    """
    if summary.empty:
        logging.warning("Phase summary is empty; skipping plot.")
        return

    pivot = summary.pivot(
        index="overall_status",
        columns="phase_combination",
        values="count",
    ).fillna(0)

    plt.figure(figsize=(10, 6))
    pivot.plot(kind="bar", ax=plt.gca())
    plt.xlabel("Overall status")
    plt.ylabel("Number of trials")
    plt.title("Phase combination distribution by overall status")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# Analysis 3: Counts and missingness by overall_status
# ---------------------------------------------------------------------------

def status_counts_and_missingness(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Compute counts of observations and missingness by overall_status.
    """
    status_clean = normalise_status(df)
    df_local = df.copy()
    df_local["overall_status_clean"] = status_clean

    # Base counts per status
    status_counts = (
        df_local.groupby("overall_status_clean")
        .size()
        .reset_index(name="total_trials")
        .sort_values("overall_status_clean")
    )

    # Missingness flags
    df_local["intervention_missing"] = df_local["intervention_types"].apply(
        has_missing_list_field
    )
    df_local["phases_missing"] = df_local["phases"].apply(
        has_missing_list_field
    )

    missing_summary = (
        df_local.groupby("overall_status_clean")[["intervention_missing", "phases_missing"]]
        .agg(["sum", "mean"])
    )

    missing_summary.columns = [
        f"{col[0]}_{col[1]}" for col in missing_summary.columns.to_flat_index()
    ]
    missing_summary = missing_summary.reset_index()

    missing_by_status = status_counts.merge(
        missing_summary,
        on="overall_status_clean",
        how="left",
    )

    overall_missing = pd.DataFrame(
        {
            "field": ["overall_status", "intervention_types", "phases"],
            "missing_count": [
                (df["overall_status"].isna()
                 | (df["overall_status"].astype(str).str.strip() == "")).sum(),
                df["intervention_types"].apply(has_missing_list_field).sum(),
                df["phases"].apply(has_missing_list_field).sum(),
            ],
            "total_records": [len(df)] * 3,
        }
    )
    overall_missing["missing_proportion"] = (
        overall_missing["missing_count"] / overall_missing["total_records"]
    )

    return {
        "status_counts": status_counts,
        "missing_by_status": missing_by_status,
        "overall_missing": overall_missing,
    }


def plot_status_counts(status_counts: pd.DataFrame, output_path: Path) -> None:
    """
    Create a bar plot showing the number of trials per overall_status.
    """
    if status_counts.empty:
        logging.warning("Status counts are empty; skipping plot.")
        return

    plt.figure(figsize=(8, 5))
    plt.bar(status_counts["overall_status_clean"], status_counts["total_trials"])
    plt.xlabel("Overall status")
    plt.ylabel("Number of trials")
    plt.title("Number of trials by overall status")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Run the full descriptive analysis and generate summary tables and plots.
    """
    logging.info("Loading data from %s", INPUT_FILE)
    df = load_data(INPUT_FILE)
    logging.info("Loaded %d records", len(df))

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Intervention distribution
    logging.info("Computing intervention distribution by overall_status")
    interv_summary = intervention_distribution(df)
    logging.info("Intervention distribution (first 20 rows):")
    print(interv_summary.to_string(index=False))

    plot_intervention_distribution(
        interv_summary,
        PLOT_DIR / "intervention_distribution_by_status.png",
    )

    # 2. Phase distribution
    logging.info("Computing phase distribution by overall_status")
    phase_summary = phase_distribution(df)
    logging.info("Phase distribution (first 20 rows):")
    print(phase_summary.head(20).to_string(index=False))

    plot_phase_distribution(
        phase_summary,
        PLOT_DIR / "phase_distribution_by_status.png",
    )

    # 3. Status counts and missingness
    logging.info("Computing counts and missingness by overall_status")
    missing_info = status_counts_and_missingness(df)

    status_counts = missing_info["status_counts"]
    missing_by_status = missing_info["missing_by_status"]
    overall_missing = missing_info["overall_missing"]

    logging.info("Number of trials by overall_status:")
    print(status_counts.to_string(index=False))

    logging.info("Missingness by overall_status (intervention_types, phases):")
    print(missing_by_status.to_string(index=False))

    logging.info("Overall missingness across fields:")
    print(overall_missing.to_string(index=False))

    plot_status_counts(
        status_counts,
        PLOT_DIR / "trials_per_overall_status.png",
    )

    logging.info("Analysis complete. Plots saved to: %s", PLOT_DIR)


if __name__ == "__main__":
    main()
