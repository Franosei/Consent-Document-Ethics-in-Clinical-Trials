#!/usr/bin/env python3
"""
Score ICF ethical clarity for completed and terminated trials.

For each NCT ID in:
    icf_2/tabular_data/trials_with_operational_duration.json

this script:

    1. Locates the corresponding ICF PDF:
           icf_2/completed/<NCTID>.pdf
           icf_2/terminated/<NCTID>.pdf

    2. Extracts the text using:
         - pdfplumber (if available), then
         - PyPDF2 (fallback), and
         - OCR via pdf2image + pytesseract (optional, if installed)
       in that order.

    3. Sends the ICF text to GPT-4o-mini, asking it to score 10 ethical
       disclosure items, each on a 0–2 scale:
           0 = absent
           1 = present but incomplete or unclear
           2 = fully present and clearly described

       Items:
           1. Trial involves research
           2. Purpose of the trial
           3. Trial procedures explained
           4. Risks and inconveniences disclosed
           5. Benefits or lack thereof explained
           6. Alternatives described
           7. Participation is voluntary
           8. Right to withdraw at any time
           9. Confidentiality explained
          10. Contact information provided

    4. Computes:
           total_points = sum of the 10 scores
           ethical_clarity_score = total_points / 20.0

    5. Updates the original JSON file, adding:
           "ethical_clarity_score": <float or null>,
           "ethical_clarity_breakdown": { per-item integer scores }

Input:
    icf_2/tabular_data/trials_with_operational_duration.json

Output (overwrites input file):
    icf_2/tabular_data/trials_with_operational_duration.json
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

# OpenAI official client (v1-style)
from openai import OpenAI

# Optional PDF libraries
try:
    import pdfplumber  # type: ignore
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

try:
    from PyPDF2 import PdfReader  # type: ignore
    HAS_PYPDF2 = True
except ImportError:
    HAS_PYPDF2 = False

# Optional OCR stack
try:
    from pdf2image import convert_from_path  # type: ignore
    import pytesseract  # type: ignore
    HAS_OCR = True
except ImportError:
    HAS_OCR = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path("icf_2")
COMPLETED_DIR = BASE_DIR / "completed"
TERMINATED_DIR = BASE_DIR / "terminated"
TABULAR_DIR = BASE_DIR / "tabular_data"
MASTER_FILE = TABULAR_DIR / "trials_with_operational_duration.json"

MODEL_NAME = "gpt-4o-mini"
# Limit on characters sent to the model to avoid extremely large prompts
MAX_ICF_CHARS = 30000


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EthicalScoreResult:
    """
    Container for the ethical clarity scoring result.
    """
    breakdown: Dict[str, int]
    total_points: int
    ethical_clarity_score: float


# ---------------------------------------------------------------------------
# PDF text extraction
# ---------------------------------------------------------------------------

def extract_text_with_pdfplumber(pdf_path: Path) -> str:
    """
    Extract text from a PDF using pdfplumber, if available.

    Returns an empty string if pdfplumber is not installed or extraction fails.
    """
    if not HAS_PDFPLUMBER:
        return ""

    try:
        text_chunks: List[str] = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text:
                    text_chunks.append(page_text)
        return "\n".join(text_chunks)
    except Exception as exc:
        logging.warning("pdfplumber failed for %s: %s", pdf_path, exc)
        return ""


def extract_text_with_pypdf2(pdf_path: Path) -> str:
    """
    Extract text from a PDF using PyPDF2, if available.

    Returns an empty string if PyPDF2 is not installed or extraction fails.
    """
    if not HAS_PYPDF2:
        return ""

    try:
        reader = PdfReader(str(pdf_path))
        text_chunks: List[str] = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text:
                text_chunks.append(page_text)
        return "\n".join(text_chunks)
    except Exception as exc:
        logging.warning("PyPDF2 failed for %s: %s", pdf_path, exc)
        return ""


def extract_text_with_ocr(pdf_path: Path) -> str:
    """
    Extract text from a PDF using OCR (pdf2image + pytesseract), if available.

    This is a last-resort method and may be slower. Returns an empty string
    if OCR stack is not installed or any step fails.
    """
    if not HAS_OCR:
        return ""

    try:
        images = convert_from_path(str(pdf_path))
        text_chunks: List[str] = []
        for img in images:
            page_text = pytesseract.image_to_string(img) or ""
            if page_text:
                text_chunks.append(page_text)
        return "\n".join(text_chunks)
    except Exception as exc:
        logging.warning("OCR extraction failed for %s: %s", pdf_path, exc)
        return ""


def extract_icf_text(pdf_path: Path) -> str:
    """
    Extract text from an ICF PDF using a cascade of methods:

        1. pdfplumber
        2. PyPDF2
        3. OCR (pdf2image + pytesseract)

    Returns an empty string if everything fails.
    """
    logging.info("Extracting text from %s", pdf_path)

    text = extract_text_with_pdfplumber(pdf_path)
    if not text.strip():
        text = extract_text_with_pypdf2(pdf_path)

    if not text.strip():
        logging.info("No text extracted from %s; attempting OCR", pdf_path)
        text = extract_text_with_ocr(pdf_path)

    if not text.strip():
        logging.warning("Failed to extract any text from %s", pdf_path)

    return text


# ---------------------------------------------------------------------------
# OpenAI scoring
# ---------------------------------------------------------------------------

def build_scoring_prompt(icf_text: str) -> str:
    """
    Build the LLM prompt for scoring the ICF ethical clarity.
    """
    return f"""
You are an expert in research ethics and informed consent.

You will read an informed consent form (ICF) and score the clarity and completeness
of TEN critical ethical disclosure items. For EACH item, score using this rubric:

0 = Absent
1 = Present but incomplete or unclear
2 = Fully present and clearly described

The ten items are:

1. trial_involves_research:
   Does the document clearly state that this is research / a clinical trial
   (not standard clinical care)?

2. purpose_of_trial:
   Does it clearly explain the purpose / aim of the study?

3. trial_procedures_explained:
   Are the trial procedures and what will happen to the participant clearly described?

4. risks_inconveniences:
   Are the reasonably foreseeable risks, side-effects, and inconveniences explained?

5. benefits_explained:
   Are the potential benefits (or lack of direct benefit) explained?

6. alternatives_described:
   Are alternative treatments or options described (if relevant)?

7. participation_voluntary:
   Does it clearly state that participation is voluntary?

8. right_to_withdraw:
   Does it clearly explain that the participant can withdraw at any time without penalty
   or loss of benefits?

9. confidentiality_explained:
   Does it explain how confidentiality and privacy will be protected, and who has access?

10. contact_information_provided:
   Does it provide contact details (e.g. investigator, study team, ethics committee)
   for questions, concerns, or in case of injury?

IMPORTANT:
- Be conservative and evidence-based. If the wording is vague or incomplete, use 1.
- If the element is clearly missing, use 0.
- Only use 2 when the element is clearly and explicitly present.

Return ONLY a JSON object with exactly these integer fields:

{{
  "trial_involves_research": 0,
  "purpose_of_trial": 0,
  "trial_procedures_explained": 0,
  "risks_inconveniences": 0,
  "benefits_explained": 0,
  "alternatives_described": 0,
  "participation_voluntary": 0,
  "right_to_withdraw": 0,
  "confidentiality_explained": 0,
  "contact_information_provided": 0
}}

Do NOT include any explanations or extra text, only the JSON.

Now here is the ICF text:

\"\"\"{icf_text}\"\"\"
"""


def score_icf_ethics(client: OpenAI, icf_text: str) -> Optional[EthicalScoreResult]:
    """
    Use GPT-4o-mini to score the ethical clarity of an ICF.

    Returns an EthicalScoreResult on success, or None if scoring fails
    in a way that cannot be safely recovered.
    """
    icf_excerpt = icf_text.strip()
    if not icf_excerpt:
        logging.warning("ICF text is empty; cannot score.")
        return None

    # Truncate extremely long forms to keep prompt size manageable.
    if len(icf_excerpt) > MAX_ICF_CHARS:
        logging.info(
            "ICF text is very long (%d chars); truncating to %d characters",
            len(icf_excerpt),
            MAX_ICF_CHARS,
        )
        icf_excerpt = icf_excerpt[:MAX_ICF_CHARS]

    prompt = build_scoring_prompt(icf_excerpt)

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a rigorous research ethics reviewer. "
                        "You only respond with valid JSON when asked."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        logging.warning("OpenAI API call failed: %s", exc)
        return None

    try:
        content = response.choices[0].message.content
        data = json.loads(content)
    except Exception as exc:
        logging.warning("Failed to parse JSON from model output: %s", exc)
        return None

    # Expected keys
    keys = [
        "trial_involves_research",
        "purpose_of_trial",
        "trial_procedures_explained",
        "risks_inconveniences",
        "benefits_explained",
        "alternatives_described",
        "participation_voluntary",
        "right_to_withdraw",
        "confidentiality_explained",
        "contact_information_provided",
    ]

    breakdown: Dict[str, int] = {}
    total_points = 0

    for key in keys:
        raw_value = data.get(key, 0)
        try:
            value = int(raw_value)
        except Exception:
            logging.warning(
                "Non-integer score for '%s' (%r); coercing to 0", key, raw_value
            )
            value = 0

        if value < 0 or value > 2:
            logging.warning(
                "Score for '%s' out of range (%d); clipping to valid range 0–2",
                key,
                value,
            )
            value = max(0, min(2, value))

        breakdown[key] = value
        total_points += value

    ethical_clarity_score = total_points / 20.0

    return EthicalScoreResult(
        breakdown=breakdown,
        total_points=total_points,
        ethical_clarity_score=ethical_clarity_score,
    )


# ---------------------------------------------------------------------------
# File utilities
# ---------------------------------------------------------------------------

def load_master_records(path: Path) -> List[Dict[str, Any]]:
    """
    Load the master JSON list of trial records.
    """
    if not path.exists():
        raise FileNotFoundError(f"Master file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list):
        raise ValueError(f"Master JSON is not a list of records: {path}")

    return data


def find_icf_pdf(nct_id: str) -> Optional[Path]:
    """
    Locate the ICF PDF for a given NCT ID in completed or terminated directories.

    Returns the path if found, otherwise None.
    """
    candidates = [
        COMPLETED_DIR / f"{nct_id}.pdf",
        TERMINATED_DIR / f"{nct_id}.pdf",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Compute ethical clarity scores for all trials in the master dataset and
    update the JSON in-place.
    """
    # Load environment and prepare OpenAI client
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in environment or .env")

    client = OpenAI(api_key=api_key)

    logging.info("Loading master records from %s", MASTER_FILE)
    records = load_master_records(MASTER_FILE)
    logging.info("Total records: %d", len(records))

    updated_records: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records, start=1):
        nct_id = rec.get("nct_id")
        if not nct_id:
            logging.warning("Record %d is missing nct_id; skipping", idx)
            updated_records.append(rec)
            continue

        logging.info("(%d/%d) Scoring ethical clarity for %s",
                     idx, len(records), nct_id)

        pdf_path = find_icf_pdf(nct_id)
        if pdf_path is None:
            logging.warning(
                "No PDF found for %s in completed/terminated directories; "
                "ethical_clarity_score will be null",
                nct_id,
            )
            rec["ethical_clarity_score"] = None
            rec["ethical_clarity_breakdown"] = None
            updated_records.append(rec)
            continue

        icf_text = extract_icf_text(pdf_path)
        if not icf_text.strip():
            logging.warning(
                "No text extracted from %s; ethical_clarity_score will be null",
                pdf_path,
            )
            rec["ethical_clarity_score"] = None
            rec["ethical_clarity_breakdown"] = None
            updated_records.append(rec)
            continue

        result = score_icf_ethics(client, icf_text)
        if result is None:
            logging.warning(
                "Scoring failed for %s; ethical_clarity_score will be null",
                nct_id,
            )
            rec["ethical_clarity_score"] = None
            rec["ethical_clarity_breakdown"] = None
        else:
            rec["ethical_clarity_score"] = result.ethical_clarity_score
            rec["ethical_clarity_breakdown"] = result.breakdown

        updated_records.append(rec)

    # Persist the updated records back to the master file
    MASTER_FILE.parent.mkdir(parents=True, exist_ok=True)
    with MASTER_FILE.open("w", encoding="utf-8") as fh:
        json.dump(updated_records, fh, indent=2, ensure_ascii=False)

    logging.info(
        "Updated master file with ethical_clarity_score for %d records: %s",
        len(updated_records),
        MASTER_FILE,
    )


if __name__ == "__main__":
    main()
