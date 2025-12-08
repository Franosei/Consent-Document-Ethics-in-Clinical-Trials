#!/usr/bin/env python3
"""
Classify termination reasons for terminated clinical trials using an LLM.

Reads:
    icf_2/tabular_data/terminated.json

Produces:
    icf_2/tabular_data/terminated_updated.json

Logic:
    - Use OpenAI GPT-4o-mini to classify termination reason into:
          • TERMINATED_accrual
          • TERMINATED_other
    - Update the field "overall_status" accordingly.

Environment:
    Requires .env file containing:
        OPENAI_API_KEY="your_key"
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

from dotenv import load_dotenv
import os
from openai import OpenAI


# Configuration

ROOT_DIR = Path("icf_2") / "tabular_data"
INPUT_FILE = ROOT_DIR / "terminated.json"
OUTPUT_FILE = ROOT_DIR / "terminated_updated.json"

MODEL_NAME = "gpt-4o-mini"


# Logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


# LLM Classification

def classify_reason(client: OpenAI, reason: Optional[str]) -> str:
    """
    Classify the termination reason using GPT-4o-mini.

    Parameters
    ----------
    client : OpenAI
        Authenticated OpenAI client.
    reason : Optional[str]
        Reason for termination from ClinicalTrials.gov. May be None.

    Returns
    -------
    str
        "TERMINATED_accrual" or "TERMINATED_other".
    """

    # If CT.gov does not provide any reason we treat it as "other".
    if not reason or not reason.strip():
        return "TERMINATED_other"

    prompt = f"""
You are classifying termination reasons for clinical trials.

Reason:
    \"\"\"{reason.strip()}\"\"\"

Decide which category it belongs to:

1. TERMINATED_accrual
        – Use this when the reason clearly relates to recruitment,
          enrolment, slow accrual, inability to recruit participants,
          low site activation, or insufficient sample size.

2. TERMINATED_other
        – All other reasons (safety issues, sponsor decision, strategic
          decisions, administrative issues, protocol changes, funding,
          manufacturing, regulatory feedback, COVID interruptions, etc.).

Respond with only one label: TERMINATED_accrual or TERMINATED_other.
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You classify reasons precisely and conservatively."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
        )
        label = response.choices[0].message.content.strip()
        if label not in {"TERMINATED_accrual", "TERMINATED_other"}:
            logging.warning("Unexpected label '%s'; defaulting to TERMINATED_other", label)
            return "TERMINATED_other"
        return label

    except Exception as exc:
        logging.warning("LLM classification failed: %s", exc)
        return "TERMINATED_other"


# Main Processing

def main() -> None:
    """
    Load the terminated trials JSON, classify each reason,
    update the status, and write an updated file.
    """

    # Load API key
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found in environment.")

    client = OpenAI(api_key=api_key)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Expected input file not found: {INPUT_FILE}")

    logging.info("Loading terminated trial records from %s", INPUT_FILE)

    with INPUT_FILE.open("r", encoding="utf-8") as fh:
        records = json.load(fh)

    updated_records = []

    for rec in records:
        nct_id = rec.get("nct_id")
        reason = rec.get("termination_reason")

        logging.info("Classifying %s", nct_id)

        label = classify_reason(client, reason)

        # Update status
        rec_updated = dict(rec)
        rec_updated["overall_status"] = label

        updated_records.append(rec_updated)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as fh:
        json.dump(updated_records, fh, indent=2, ensure_ascii=False)

    logging.info(
        "Updated termination classifications written to %s (%d records)",
        OUTPUT_FILE,
        len(updated_records),
    )


if __name__ == "__main__":
    main()
