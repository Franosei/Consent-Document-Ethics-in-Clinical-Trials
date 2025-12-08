#!/usr/bin/env python3
"""
Compute 'duration 1' (operational duration) for completed and terminated trials.

Operational duration is defined as:

    start = startDateStruct
    end   = completionDateStruct
            or primaryCompletionDateStruct if completionDateStruct is missing

Duration is measured in days as:

    duration_1_operational_days = (end - start).days

Inputs:
    icf_2/tabular_data/completed.json
    icf_2/tabular_data/terminated_updated.json   # preferred
    (fallback to terminated.json if the updated file is not present)

Output:
    icf_2/tabular_data/trials_with_operational_duration.json

Each record in the output contains only:
    - nct_id
    - overall_status
    - phases
    - intervention_types
    - duration_1_operational_days
    - actual_enrollment
    - start_year
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional


# Configuration

ROOT_DIR = Path("icf_2") / "tabular_data"

COMPLETED_FILE = ROOT_DIR / "completed.json"
TERMINATED_UPDATED_FILE = ROOT_DIR / "terminated_updated.json"
TERMINATED_RAW_FILE = ROOT_DIR / "terminated.json"

OUTPUT_FILE = ROOT_DIR / "trials_with_operational_duration.json"


# Logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


# Date utilities

def parse_ctgov_date(date_str: Optional[str]) -> Optional[date]:
    """
    Parse a ClinicalTrials.gov date string into a date object.

    Expected formats include:
        - YYYY-MM-DD
        - YYYY-MM
        - YYYY

    For partial dates we approximate as the first day of the month/year.
    If the string is missing or cannot be parsed, None is returned.
    """
    if not date_str:
        return None

    date_str = date_str.strip()
    if not date_str:
        return None

    # Full date
    try:
        year = int(date_str[0:4])
        if len(date_str) >= 7 and date_str[4] == "-":
            month = int(date_str[5:7])
        else:
            month = 1
        if len(date_str) == 10 and date_str[7] == "-":
            day = int(date_str[8:10])
        else:
            day = 1
        return date(year, month, day)
    except Exception:
        logging.warning("Could not parse date string '%s'", date_str)
        return None


def compute_operational_duration_days(dates: Dict[str, Any]) -> Optional[int]:
    """
    Compute operational duration in days from a 'dates' dictionary.

    Uses:
        start  = dates['startDateStruct']
        end    = dates['completionDateStruct']
                 or dates['primaryCompletionDateStruct'] if completion is missing.

    Returns None if either start or end cannot be parsed.
    """
    start_str = dates.get("startDateStruct")
    end_str = dates.get("completionDateStruct") or dates.get("primaryCompletionDateStruct")

    start_dt = parse_ctgov_date(start_str)
    end_dt = parse_ctgov_date(end_str)

    if start_dt is None or end_dt is None:
        return None

    return (end_dt - start_dt).days


# File utilities

def load_json_file(path: Path) -> List[Dict[str, Any]]:
    """
    Load a JSON list of records from the given path.

    Raises FileNotFoundError if the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Expected JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list):
        raise ValueError(f"JSON in {path} is not a list of records.")

    return data


# Main processing

def main() -> None:
    """
    Build a combined dataset of completed and terminated trials with
    operational duration (duration 1) in days.
    """
    logging.info("Loading completed trials from %s", COMPLETED_FILE)
    completed_records = load_json_file(COMPLETED_FILE)

    # Prefer the LLM-classified file if available.
    terminated_path = TERMINATED_UPDATED_FILE if TERMINATED_UPDATED_FILE.exists() else TERMINATED_RAW_FILE
    logging.info("Loading terminated trials from %s", terminated_path)
    terminated_records = load_json_file(terminated_path)

    all_records: List[Dict[str, Any]] = []
    all_records.extend(completed_records)
    all_records.extend(terminated_records)

    logging.info("Total records to process: %d", len(all_records))

    output_records: List[Dict[str, Any]] = []

    for rec in all_records:
        nct_id = rec.get("nct_id")
        status = rec.get("overall_status")
        phases = rec.get("phases")
        intervention_types = rec.get("intervention_types")
        dates = rec.get("dates") or {}
        actual_enrollment = rec.get("actual_enrollment")

        duration_days = compute_operational_duration_days(dates)

        if duration_days is None:
            logging.warning(
                "Could not compute duration for %s (missing or invalid dates)",
                nct_id,
            )

        # Extract start year from startDateStruct, if available
        start_str = dates.get("startDateStruct")
        start_dt = parse_ctgov_date(start_str)
        start_year: Optional[int] = start_dt.year if start_dt is not None else None

        output_records.append(
            {
                "nct_id": nct_id,
                "overall_status": status,
                "phases": phases,
                "intervention_types": intervention_types,
                "duration_operational_days": duration_days,
                "actual_enrollment": actual_enrollment,
                "start_year": start_year,
            }
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as fh:
        json.dump(output_records, fh, indent=2, ensure_ascii=False)

    logging.info("Wrote %d records with operational duration to %s",
                 len(output_records), OUTPUT_FILE)


if __name__ == "__main__":
    main()
