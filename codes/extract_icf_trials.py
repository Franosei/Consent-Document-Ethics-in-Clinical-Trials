#!/usr/bin/env python3
"""
Extract metadata for ICF trials from the ClinicalTrials.gov API v2.

Expected directory structure (under ROOT_DIR):

    icf_2/
        completed/
            NCT0529205.pdf
            NCT04870606.pdf
            ...
        terminated/
            NCT01234567.pdf
            ...
        tabular_data/   # created automatically

For each group ("completed", "terminated") the script:
    - derives NCT IDs from the PDF filenames;
    - queries ClinicalTrials.gov API v2 for each trial;
    - extracts phases, intervention types, all available dates, and
      (for terminated trials) the reason for termination;
    - writes the aggregated records to:
          icf_2/tabular_data/completed.json
          icf_2/tabular_data/terminated.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CTGOV_BASE_URL: str = "https://clinicaltrials.gov/api/v2/studies"
DEFAULT_TIMEOUT: int = 15  # seconds

ROOT_DIR: Path = Path("icf_2")  # adjust if needed
COMPLETED_DIR: Path = ROOT_DIR / "completed"
TERMINATED_DIR: Path = ROOT_DIR / "terminated"
OUTPUT_DIR: Path = ROOT_DIR / "tabular_data"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


# ---------------------------------------------------------------------------
# HTTP session with basic retry behaviour
# ---------------------------------------------------------------------------

def _build_http_session() -> requests.Session:
    """
    Construct a shared HTTP session with sensible retry behaviour.

    Retries are applied to common transient failures (e.g. 429, 5xx).
    """
    session = requests.Session()
    retry = Retry(
        total=5,
        read=5,
        connect=5,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


SESSION: requests.Session = _build_http_session()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def get_nested(data: Dict[str, Any], path: Iterable[str],
               default: Any = None) -> Any:
    """
    Safely retrieve a nested value from a dictionary.

    Parameters
    ----------
    data
        The dictionary to traverse.
    path
        Iterable of keys forming the path.
    default
        Value to return if any key along the path is missing.

    Returns
    -------
    Any
        The value at the nested path, or `default` if not present.
    """
    current: Any = data
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def extract_dates(status_module: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """
    Extract all date-like fields from the status module.

    ClinicalTrials.gov v2 frequently encodes dates in sub-documents with
    names ending in 'DateStruct'. This function collects these, plus any
    top-level string fields whose names end with 'Date'.

    Parameters
    ----------
    status_module
        protocolSection.statusModule from the API response.

    Returns
    -------
    Dict[str, Optional[str]]
        Mapping from field name to simple date string (if available).
    """
    dates: Dict[str, Optional[str]] = {}

    for key, value in status_module.items():
        # Structures such as startDateStruct, completionDateStruct, etc.
        if isinstance(value, dict) and key.endswith("DateStruct"):
            dates[key] = value.get("date")

        # Occasionally there are plain date strings as well.
        elif isinstance(value, str) and key.lower().endswith("date"):
            dates[key] = value

    return dates


def extract_phases(design_module: Dict[str, Any],
                   derived: Dict[str, Any]) -> List[str]:
    """
    Robust extraction of study phase information.

    Phases may appear as:
        designModule.phaseList.phases
        designModule.phases
    and similarly within derivedSection.

    Returns a de-duplicated list of phase labels (e.g. ['PHASE3']).
    """
    candidates: List[Any] = []

    for container in (design_module, derived):
        if not isinstance(container, dict):
            continue

        # Pattern 1: phaseList.phases
        phase_list_struct = container.get("phaseList")
        if isinstance(phase_list_struct, dict):
            phase_list = phase_list_struct.get("phases")
            if phase_list:
                candidates.append(phase_list)

        # Pattern 2: direct 'phases' field (as seen in CT.gov v2 payloads)
        direct_phases = container.get("phases")
        if direct_phases:
            candidates.append(direct_phases)

    phases: List[str] = []
    for c in candidates:
        if isinstance(c, list):
            phases.extend(c)
        elif isinstance(c, str):
            phases.append(c)

    # Deduplicate whilst preserving order
    seen = set()
    unique_phases: List[str] = []
    for ph in phases:
        if ph not in seen:
            seen.add(ph)
            unique_phases.append(ph)

    return unique_phases


def extract_enrollment(design_module: Dict[str, Any]) -> Dict[str, Optional[int]]:
    """
    Extract planned vs actual enrollment from designModule.enrollmentInfo.

    ClinicalTrials.gov v2 encodes this as:
        designModule.enrollmentInfo.count
        designModule.enrollmentInfo.type ∈ {'ACTUAL', 'ESTIMATED'}

    Returns
    -------
    Dict[str, Optional[int]]
        Dictionary with keys 'planned_enrollment' and 'actual_enrollment'.
    """
    planned_enrollment: Optional[int] = None
    actual_enrollment: Optional[int] = None

    enrollment_info = design_module.get("enrollmentInfo") or {}
    count = enrollment_info.get("count")
    etype = enrollment_info.get("type")

    if isinstance(count, int):
        if etype == "ACTUAL":
            actual_enrollment = count
        elif etype == "ESTIMATED":
            planned_enrollment = count

    return {
        "planned_enrollment": planned_enrollment,
        "actual_enrollment": actual_enrollment,
    }


def extract_trial_metadata(study: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract the fields of interest from a single study payload.

    Parameters
    ----------
    study
        Single study entry from the ClinicalTrials.gov API v2 response.

    Returns
    -------
    Dict[str, Any]
        Canonical representation of the trial metadata.
    """
    protocol = study.get("protocolSection", {})
    derived = study.get("derivedSection", {})

    identification = protocol.get("identificationModule", {})
    status_module = protocol.get("statusModule", {})
    design_module = protocol.get("designModule", {})
    arms_interventions = protocol.get("armsInterventionsModule", {})

    nct_id = identification.get("nctId")
    overall_status = status_module.get("overallStatus")

    # Phase can appear either in designModule or derivedSection.
    phases = extract_phases(design_module, derived)

    # Intervention types are listed under armsInterventionsModule.
    interventions = arms_interventions.get("interventions", []) or []
    intervention_types: List[str] = []
    for intervention in interventions:
        # v2 usually exposes 'type'; keep 'interventionType' as a fallback.
        itype = intervention.get("type") or intervention.get("interventionType")
        if itype:
            intervention_types.append(itype)

    # Deduplicate whilst preserving order.
    intervention_types = list(dict.fromkeys(intervention_types))

    # Collect all date information.
    dates = extract_dates(status_module)

    # Termination reason (empty for non-terminated trials).
    termination_reason = status_module.get("whyStopped")

    # Enrollment information (planned vs actual).
    enrollment = extract_enrollment(design_module)

    return {
        "nct_id": nct_id,
        "overall_status": overall_status,
        "phases": phases,
        "intervention_types": intervention_types,
        "dates": dates,
        "termination_reason": termination_reason,
        "planned_enrollment": enrollment["planned_enrollment"],
        "actual_enrollment": enrollment["actual_enrollment"],
    }


# ---------------------------------------------------------------------------
# API access helpers
# ---------------------------------------------------------------------------

def _http_get(url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """
    Perform a GET request and return the JSON payload, or None on error.
    """
    try:
        resp = SESSION.get(url, params=params, timeout=DEFAULT_TIMEOUT)
    except requests.RequestException as exc:
        logging.warning("HTTP request failed for %s: %s", url, exc)
        return None

    if not (200 <= resp.status_code < 300):
        logging.warning("Non-success status %s for %s", resp.status_code, resp.url)
        return None

    try:
        return resp.json()
    except ValueError as exc:
        logging.warning("Invalid JSON for %s: %s", resp.url, exc)
        return None


def _fetch_via_single_study_endpoint(nct_id: str) -> Optional[Dict[str, Any]]:
    """
    Try to retrieve a study via the single-study endpoint /studies/{nctId}.
    """
    url = f"{CTGOV_BASE_URL}/{nct_id}"
    payload = _http_get(url)
    if not payload:
        return None

    studies = payload.get("studies") or []
    if not studies:
        return None

    return studies[0]


def _fetch_via_search_endpoint(nct_id: str) -> Optional[Dict[str, Any]]:
    """
    Fallback: retrieve a study via the search endpoint with query.id.

    This is useful when the single-study endpoint behaves inconsistently
    for certain NCT IDs.
    """
    params = {
        "query.id": nct_id,
        "pageSize": 1,
    }
    payload = _http_get(CTGOV_BASE_URL, params=params)
    if not payload:
        return None

    studies = payload.get("studies") or []
    if not studies:
        return None

    return studies[0]


def fetch_study_by_nct_id(nct_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieve a single study from ClinicalTrials.gov by NCT ID.

    Strategy:
      1. Attempt /api/v2/studies/{nctId}.
      2. If that yields no study, fall back to
         /api/v2/studies?query.id={nctId}.
    """
    study = _fetch_via_single_study_endpoint(nct_id)
    if study is not None:
        return study

    logging.debug(
        "Single-study endpoint returned no data for %s, "
        "falling back to query.id search",
        nct_id,
    )

    study = _fetch_via_search_endpoint(nct_id)
    if study is None:
        logging.warning("Trial %s not found via ClinicalTrials.gov v2 API", nct_id)

    return study


# ---------------------------------------------------------------------------
# Local file / directory helpers
# ---------------------------------------------------------------------------

def nct_id_from_filename(path: Path) -> Optional[str]:
    """
    Derive NCT ID from a PDF file name.

    Assumes names such as 'NCT0529205.pdf'. Returns `None` for anything
    that does not look like an NCT identifier.
    """
    stem = path.stem.strip()
    if stem.upper().startswith("NCT"):
        return stem.upper()
    logging.warning("File %s does not look like an NCT file name", path.name)
    return None


def process_group(pdf_dir: Path, expected_status: str) -> List[Dict[str, Any]]:
    """
    Process one group of trials (completed or terminated).

    Parameters
    ----------
    pdf_dir
        Directory containing the PDF files for this group.
    expected_status
        Expected overall status, e.g. "COMPLETED" or "TERMINATED".
        Used only for light validation; records are still kept if they
        do not exactly match, but a warning is logged.

    Returns
    -------
    List[Dict[str, Any]]
        List of trial metadata dictionaries.
    """
    if not pdf_dir.exists():
        logging.warning("Directory %s does not exist; skipping", pdf_dir)
        return []

    records: List[Dict[str, Any]] = []

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        logging.info("No PDF files found in %s", pdf_dir)
        return []

    for pdf in pdf_files:
        nct_id = nct_id_from_filename(pdf)
        if not nct_id:
            continue

        logging.info("Processing %s (%s)", nct_id, pdf.name)
        study = fetch_study_by_nct_id(nct_id)
        if study is None:
            # Already logged inside fetch_study_by_nct_id.
            continue

        meta = extract_trial_metadata(study)

        status = (meta.get("overall_status") or "").upper()
        if expected_status and expected_status not in status:
            logging.warning(
                "Trial %s has status '%s', expected to contain '%s'",
                nct_id,
                meta.get("overall_status"),
                expected_status,
            )

        records.append(meta)

    return records


def save_records(records: List[Dict[str, Any]], output_path: Path) -> None:
    """
    Persist the list of trial metadata dictionaries as a JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, ensure_ascii=False)

    logging.info("Wrote %d records to %s", len(records), output_path)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Run the full extraction pipeline for completed and terminated trials.
    """
    logging.info("Starting ClinicalTrials.gov metadata extraction")

    completed_records = process_group(COMPLETED_DIR, expected_status="COMPLETED")
    terminated_records = process_group(TERMINATED_DIR, expected_status="TERMINATED")

    save_records(completed_records, OUTPUT_DIR / "completed.json")
    save_records(terminated_records, OUTPUT_DIR / "terminated.json")

    logging.info(
        "Extraction finished: %d completed, %d terminated",
        len(completed_records),
        len(terminated_records),
    )


if __name__ == "__main__":
    main()
