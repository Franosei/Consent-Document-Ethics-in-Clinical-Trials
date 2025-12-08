#!/usr/bin/env python3
"""
Compute Cognitive Burden Score (CBS) for ICFs and update the master dataset.

H3 – Cognitive Burden Hypothesis:
    Studies whose PIFs/ICFs contain a higher density of technical or
    specialised medical terminology (i.e. greater cognitive burden on
    participants) are more likely to be terminated due to poor accrual.

Operationalisation for each ICF:

    total_word_count
    technical_word_count
    cognitive_burden_score (CBS)

Formally:
    CBS = technical_word_count / total_word_count

Where:
    - total_word_count: number of word tokens in the ICF text.
    - technical_word_count: approximate number of words that are part of
      a predefined technical/specialised biomedical lexicon, including
      both single-word and multi-word terms.

This script:

1. Loads:
       icf_2/tabular_data/trials_with_operational_duration.json

2. For each record (by nct_id):
       - Locates the corresponding PDF:
             icf_2/completed/<NCTID>.pdf
             icf_2/terminated/<NCTID>.pdf
       - Extracts text via:
             pdfplumber (if available),
             PyPDF2 (fallback),
             OCR via pdf2image + pytesseract (last resort).

3. Preprocesses text, tokenises words, and computes:
       total_word_count
       technical_word_count
       cognitive_burden_score

4. Updates each record with:
       "total_word_count": <int or null>,
       "technical_word_count": <int or null>,
       "cognitive_burden_score": <float or null>

5. Writes back to:
       icf_2/tabular_data/trials_with_operational_duration.json
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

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


# Configuration

BASE_DIR = Path("icf_2")
COMPLETED_DIR = BASE_DIR / "completed"
TERMINATED_DIR = BASE_DIR / "terminated"
TABULAR_DIR = BASE_DIR / "tabular_data"
MASTER_FILE = TABULAR_DIR / "trials_with_operational_duration.json"


# Technical terms lexicon (H3)
TECHNICAL_TERMS: List[str] = [
    "investigational",
    "biologic",
    "pharmacokinetics",
    "pharmacodynamics",
    "intravenous",
    "subcutaneous",
    "placebo",
    "double-blind",
    "open-label",
    "crossover",
    "randomization",
    "randomisation",
    "endpoint",
    "efficacy",
    "tolerability",
    "adverse",
    "serious adverse event",
    "sae",
    "dose escalation",
    "biomarker",
    "assay",
    "cytokine",
    "chemotherapy",
    "neoplasm",
    "malignant",
    "carcinoma",
    "myocardial",
    "cardiovascular",
    "hypertension",
    "hypotension",
    "glycemic",
    "hyperglycemia",
    "immunogenicity",
    "immunosuppression",
    "metastasis",
    "oncology",
    "hematology",
    "endocrine",
    "neurological",
    "gastrointestinal",
    "hepatic",
    "renal",
    "protocol deviation",
    "protocol amendment",
    "seroconversion",
    "placebo-controlled",
    "parallel group",
    "noninferiority",
    "superiority",
    "statistically significant",
    "confidence interval",
    "hazard ratio",
    "survival analysis",
    "adjuvant therapy",
    "palliative",
    "exclusion criteria",
    "inclusion criteria",
    "screening visit",
    "baseline assessment",
    "follow-up",
    "study arm",
    "titration",
    "bolus",
    "infusion",
    "injection",
    "subcutaneous injection",
    "intramuscular",
    "intradermal",
    "biopsy",
    "computed tomography",
    "magnetic resonance imaging",
    "angiography",
    "electrocardiogram",
    "echocardiogram",
    "spirometry",
    "endoscopy",
    "placebo washout",
    "washout period",
    "adherence",
    "compliance",
    "concomitant medications",
    "contraindicated",
    "metabolism",
    "elimination half-life",
    "dose-response",
    "cytotoxic",
    "genotype",
    "phenotype",
    "mutation",
    "variant",
    "inflammation",
    "autoimmune",
    "biodegradable",
    "morbidity",
    "mortality",
    "incidence",
    "prevalence",
    "stratification",
    "blinding",
    "masking",
    "allocation",
    "per-protocol",
    "intention-to-treat",
    "adjudication committee",
    "data monitoring committee",
    "serology",
    "pathology",
    "histopathology",
    "phlebotomy",
    "lymphocyte",
    "erythrocyte",
    "platelet",
    "placebo arm",
    "treatment arm",
    "study cohort",
    "vascular",
    "atherosclerosis",
    "bronchodilator",
    "immunotherapy",
    "analgesic",
    "anxiolytic",
    "anticoagulant",
    "anti-inflammatory",
    "antiviral",
    "bactericidal",
    "microbiome",
    "metabolite",
    "cytotoxicity",
    "neurotoxicity",
    "hepatotoxicity",
    "nephrotoxicity",
    "cardiotoxicity",
    "bioavailability",
    "absorption",
    "distribution",
    "excretion",
    "serum concentration",
    "adverse drug reaction",
    "pharmacovigilance",
]


# Logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


# PDF text extraction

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


# Lexicon preparation and counting

WORD_TOKEN_REGEX = re.compile(r"[A-Za-z']+")


def prepare_lexicon(terms: List[str]) -> Dict[str, Any]:
    """
    Split the technical lexicon into single-word and multi-word terms and
    precompile regex patterns for the latter.

    Returns a dictionary with:
        - "single_terms": set of single-word terms (lowercase)
        - "multi_terms": list of (phrase, regex_pattern, word_count)
    """
    single_terms = set()
    multi_terms: List[Dict[str, Any]] = []

    for term in terms:
        term_clean = term.strip().lower()
        if not term_clean:
            continue

        if " " in term_clean:
            # Multi-word phrase; build a regex for case-insensitive word-boundary match
            # Replace spaces with \s+ to allow flexible whitespace
            words = term_clean.split()
            word_count = len(words)
            pattern = r"\b" + r"\s+".join(re.escape(w) for w in words) + r"\b"
            regex = re.compile(pattern, flags=re.IGNORECASE)
            multi_terms.append(
                {
                    "phrase": term_clean,
                    "regex": regex,
                    "word_count": word_count,
                }
            )
        else:
            single_terms.add(term_clean)

    return {
        "single_terms": single_terms,
        "multi_terms": multi_terms,
    }


LEXICON = prepare_lexicon(TECHNICAL_TERMS)


def tokenise_words(text: str) -> List[str]:
    """
    Tokenise text into word-like units (alphabetic tokens), lowercased.
    """
    return [m.group(0).lower() for m in WORD_TOKEN_REGEX.finditer(text)]


def count_technical_terms(text: str) -> Dict[str, int]:
    """
    Count total words and approximate technical word count in the text.

    Approach:
        - total_word_count:
              number of word tokens identified by WORD_TOKEN_REGEX.
        - technical_word_count:
              sum of:
                  * occurrences of single-word technical terms (per token),
                  * occurrences of multi-word phrases, weighted by their
                    number of words (phrase length).
          Note: multi-word phrases are counted via regex matching and may
          overlap with single-word term counts. For a density measure, this
          mild double-counting is acceptable and consistent across ICFs.

    Returns:
        {
            "total_word_count": int,
            "technical_word_count": int,
        }
    """
    tokens = tokenise_words(text)
    total_word_count = len(tokens)

    # Single-word term matches
    single_terms = LEXICON["single_terms"]
    technical_word_count = sum(1 for t in tokens if t in single_terms)

    # Multi-word phrase matches (add word_count per match)
    multi_terms = LEXICON["multi_terms"]
    lower_text = text.lower()

    for entry in multi_terms:
        regex = entry["regex"]
        word_count = entry["word_count"]
        matches = list(regex.finditer(lower_text))
        technical_word_count += len(matches) * word_count

    return {
        "total_word_count": total_word_count,
        "technical_word_count": technical_word_count,
    }


def compute_cognitive_burden_score(total_word_count: int,
                                   technical_word_count: int) -> Optional[float]:
    """
    Compute CBS = technical_word_count / total_word_count.

    Returns None if total_word_count is zero.
    """
    if total_word_count <= 0:
        return None
    return technical_word_count / float(total_word_count)


# File utilities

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


# Main processing

def main() -> None:
    """
    Compute the Cognitive Burden Score (CBS) for all trials in the master
    dataset and update the JSON in-place.
    """
    logging.info("Loading master records from %s", MASTER_FILE)
    records = load_master_records(MASTER_FILE)
    logging.info("Total records: %d", len(records))

    updated_records: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records, start=1):
        nct_id = rec.get("nct_id")
        if not nct_id:
            logging.warning("Record %d is missing nct_id; skipping CBS", idx)
            updated_records.append(rec)
            continue

        logging.info("(%d/%d) Computing cognitive burden for %s",
                     idx, len(records), nct_id)

        pdf_path = find_icf_pdf(nct_id)
        if pdf_path is None:
            logging.warning(
                "No PDF found for %s in completed/terminated directories; "
                "CBS will be null",
                nct_id,
            )
            rec["total_word_count"] = None
            rec["technical_word_count"] = None
            rec["cognitive_burden_score"] = None
            updated_records.append(rec)
            continue

        icf_text = extract_icf_text(pdf_path)
        if not icf_text.strip():
            logging.warning(
                "No text extracted from %s; CBS will be null",
                pdf_path,
            )
            rec["total_word_count"] = None
            rec["technical_word_count"] = None
            rec["cognitive_burden_score"] = None
            updated_records.append(rec)
            continue

        counts = count_technical_terms(icf_text)
        total_word_count = counts["total_word_count"]
        technical_word_count = counts["technical_word_count"]
        cbs = compute_cognitive_burden_score(total_word_count, technical_word_count)

        rec["total_word_count"] = total_word_count
        rec["technical_word_count"] = technical_word_count
        rec["cognitive_burden_score"] = cbs

        updated_records.append(rec)

    # Persist the updated records back to the master file
    MASTER_FILE.parent.mkdir(parents=True, exist_ok=True)
    with MASTER_FILE.open("w", encoding="utf-8") as fh:
        json.dump(updated_records, fh, indent=2, ensure_ascii=False)

    logging.info(
        "Updated master file with Cognitive Burden Scores for %d records: %s",
        len(updated_records),
        MASTER_FILE,
    )


if __name__ == "__main__":
    main()
