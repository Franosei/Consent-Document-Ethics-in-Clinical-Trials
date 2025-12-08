#!/usr/bin/env python3
"""
Compute Linguistic Comprehensibility Score (LCS) for ICFs and update the
master trial dataset.

For each NCT ID in:
    icf_2/tabular_data/trials_with_operational_duration.json

this script:

1. Locates the corresponding ICF PDF:
       icf_2/completed/<NCTID>.pdf
       icf_2/terminated/<NCTID>.pdf

2. Extracts plain text using:
       - pdfplumber (if available), then
       - PyPDF2 (fallback), then
       - OCR via pdf2image + pytesseract (optional, if installed)

3. Constructs the Linguistic Comprehensibility Score (LCS) as:

   Component 1 – Readability (0–1)
       - Flesch Reading Ease (FRE)
       - Flesch-Kincaid Grade Level (FK)
       - SMOG Index (SMOG)
     Normalisation:
       - FRE:   0 (very hard) .. 100 (very easy) → FRE_norm = clip(FRE / 100, 0, 1)
       - Grade: 0–2 scale inverted (easier = higher score):
           grade <=  6 → 1.0
           grade >= 14 → 0.0
           otherwise   → linear interpolation between 6 and 14
     readability_score = mean(FRE_norm, FK_norm, SMOG_norm)

   Component 2 – Semantic Coherence (0–1)
       - Split text into sentences.
       - Compute sentence embeddings (SBERT).
       - Compute cosine similarity of each sentence to the document mean
         embedding; average across sentences.
       - Map from [-1, 1] to [0, 1] via (sim + 1) / 2.

   Component 3 – Structural Coherence (0–1)
       - Split text into paragraphs (by blank lines).
       - Paragraph cohesion:
           * Within each paragraph, compute sentence embeddings.
           * Compute similarity of each sentence to the paragraph mean.
           * Average across sentences and paragraphs.
       - Section ordering:
           * Compute embeddings for each whole paragraph.
           * Compute cosine similarity between adjacent paragraph embeddings.
           * Average across pairs.
       - Map both cohesion and ordering scores from [-1, 1] to [0, 1] and
         take their mean as structural_coherence_score.

4. LCS:
       LCS = (readability_score + semantic_coherence_score
              + structural_coherence_score) / 3

5. Updates each record in the master JSON with:
       "linguistic_comprehensibility_score": <float or null>,
       "lcs_readability": <float or null>,
       "lcs_semantic_coherence": <float or null>,
       "lcs_structural_coherence": <float or null>

Input:
    icf_2/tabular_data/trials_with_operational_duration.json

Output (overwrites input file):
    icf_2/tabular_data/trials_with_operational_duration.json
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import textstat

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

# Embedding model – compact but strong enough for coherence analysis
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Limits to avoid pathological computation on extremely long documents
MAX_SENTENCES_FOR_SEMANTICS = 300
MAX_SENTENCES_PER_PARAGRAPH = 50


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


# Text segmentation

SENTENCE_SPLIT_REGEX = re.compile(r"(?<=[.!?])\s+")


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into rough sentences using a simple regex heuristic.

    For this application we do not need perfect sentence boundaries.
    """
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    sentences = SENTENCE_SPLIT_REGEX.split(text)
    # Clean and filter very short "sentences"
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences


def split_into_paragraphs(text: str) -> List[str]:
    """
    Split text into paragraphs based on blank lines.
    """
    # Normalise line endings and split on double newlines
    blocks = re.split(r"\n\s*\n", text)
    paragraphs = []
    for block in blocks:
        block_clean = block.strip()
        if len(block_clean) > 20:
            paragraphs.append(block_clean)
    return paragraphs


# Readability component

def normalise_grade(grade: float) -> float:
    """
    Normalise a grade-level metric to [0, 1] where higher is easier to read.

        grade <=  6 → 1.0
        grade >= 14 → 0.0
        6 < grade < 14 → linear interpolation between 6 and 14
    """
    if grade <= 6.0:
        return 1.0
    if grade >= 14.0:
        return 0.0
    # Linear interpolation: grade 6 → 1, grade 14 → 0
    return (14.0 - grade) / (14.0 - 6.0)


def compute_readability_score(text: str) -> float:
    """
    Compute the readability component (0–1) from FRE, FK, and SMOG.

    Returns 0.5 if text is too short or metrics cannot be computed reliably.
    """
    # Very short text is not meaningful for these metrics
    if len(text.split()) < 50:
        return 0.5

    try:
        fre = textstat.flesch_reading_ease(text)
    except Exception:
        fre = None

    try:
        fk = textstat.flesch_kincaid_grade(text)
    except Exception:
        fk = None

    try:
        smog = textstat.smog_index(text)
    except Exception:
        smog = None

    # Normalise FRE – higher is easier, typical range 0–100
    if fre is None or math.isnan(fre):
        fre_norm = 0.5
    else:
        fre_clamped = max(0.0, min(100.0, fre))
        fre_norm = fre_clamped / 100.0

    # Normalise grade-based metrics – invert so higher score means easier
    if fk is None or math.isnan(fk):
        fk_norm = 0.5
    else:
        fk_norm = normalise_grade(fk)

    if smog is None or math.isnan(smog):
        smog_norm = 0.5
    else:
        smog_norm = normalise_grade(smog)

    return float((fre_norm + fk_norm + smog_norm) / 3.0)


# Embedding utilities

def cosine_to_unit_interval(values: np.ndarray) -> np.ndarray:
    """
    Convert cosine similarity values in [-1, 1] to [0, 1].
    """
    return np.clip((values + 1.0) / 2.0, 0.0, 1.0)


# Semantic coherence component

def compute_semantic_coherence_score(
    model: SentenceTransformer,
    text: str,
) -> float:
    """
    Compute semantic coherence (0–1) based on sentence embeddings.

    Implementation:
        - Split into sentences.
        - Limit to MAX_SENTENCES_FOR_SEMANTICS for efficiency.
        - Compute embeddings.
        - Compute similarity of each sentence embedding to the document
          mean embedding; average and map from [-1, 1] → [0, 1].
    """
    sentences = split_into_sentences(text)
    if len(sentences) < 3:
        # Not enough material to meaningfully measure coherence
        return 0.5

    if len(sentences) > MAX_SENTENCES_FOR_SEMANTICS:
        logging.info(
            "Truncating sentences for semantic coherence from %d to %d",
            len(sentences),
            MAX_SENTENCES_FOR_SEMANTICS,
        )
        sentences = sentences[:MAX_SENTENCES_FOR_SEMANTICS]

    embeddings = model.encode(sentences, batch_size=32, show_progress_bar=False)
    doc_mean = embeddings.mean(axis=0, keepdims=True)

    sims = cosine_similarity(embeddings, doc_mean).flatten()
    sims_norm = cosine_to_unit_interval(sims)

    return float(sims_norm.mean())


# Structural coherence component

def compute_structural_coherence_score(
    model: SentenceTransformer,
    text: str,
) -> float:
    """
    Compute structural coherence (0–1), combining:

        - Paragraph cohesion: sentence-to-paragraph-mean similarity.
        - Section ordering: similarity between adjacent paragraph embeddings.

    Returns 0.5 if the structure is too minimal to assess.
    """
    paragraphs = split_into_paragraphs(text)
    if not paragraphs:
        return 0.5

    # Paragraph cohesion
    cohesion_scores: List[float] = []
    for para in paragraphs:
        para_sentences = split_into_sentences(para)
        if len(para_sentences) < 2:
            # Single-sentence paragraph – trivially cohesive
            continue

        # Limit per paragraph to avoid excessive computation
        if len(para_sentences) > MAX_SENTENCES_PER_PARAGRAPH:
            para_sentences = para_sentences[:MAX_SENTENCES_PER_PARAGRAPH]

        sent_emb = model.encode(para_sentences, batch_size=16, show_progress_bar=False)
        para_mean = sent_emb.mean(axis=0, keepdims=True)
        sims = cosine_similarity(sent_emb, para_mean).flatten()
        sims_norm = cosine_to_unit_interval(sims)
        cohesion_scores.append(float(sims_norm.mean()))

    if cohesion_scores:
        paragraph_cohesion_score = float(np.mean(cohesion_scores))
    else:
        paragraph_cohesion_score = 0.5

    # Section ordering – similarities between adjacent paragraph embeddings
    para_embeddings = model.encode(paragraphs, batch_size=16, show_progress_bar=False)
    if para_embeddings.shape[0] < 2:
        section_ordering_score = 0.5
    else:
        sims_adjacent: List[float] = []
        for i in range(para_embeddings.shape[0] - 1):
            v1 = para_embeddings[i : i + 1]
            v2 = para_embeddings[i + 1 : i + 2]
            sim = cosine_similarity(v1, v2)[0, 0]
            sims_adjacent.append(sim)
        sims_adjacent_norm = cosine_to_unit_interval(np.array(sims_adjacent))
        section_ordering_score = float(sims_adjacent_norm.mean())

    # Structural coherence is the mean of cohesion and ordering
    return float((paragraph_cohesion_score + section_ordering_score) / 2.0)


# LCS computation

def compute_lcs_for_text(
    model: SentenceTransformer,
    text: str,
) -> Dict[str, Optional[float]]:
    """
    Compute all components of the Linguistic Comprehensibility Score (LCS)
    for a given text.

    Returns a dictionary with:
        - lcs_readability
        - lcs_semantic_coherence
        - lcs_structural_coherence
        - linguistic_comprehensibility_score
    """
    text_clean = text.strip()
    if not text_clean:
        return {
            "lcs_readability": None,
            "lcs_semantic_coherence": None,
            "lcs_structural_coherence": None,
            "linguistic_comprehensibility_score": None,
        }

    readability = compute_readability_score(text_clean)
    semantic = compute_semantic_coherence_score(model, text_clean)
    structural = compute_structural_coherence_score(model, text_clean)

    lcs = float((readability + semantic + structural) / 3.0)

    return {
        "lcs_readability": readability,
        "lcs_semantic_coherence": semantic,
        "lcs_structural_coherence": structural,
        "linguistic_comprehensibility_score": lcs,
    }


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
    Compute the Linguistic Comprehensibility Score (LCS) for all trials in the
    master dataset and update the JSON in-place.
    """
    logging.info("Loading master records from %s", MASTER_FILE)
    records = load_master_records(MASTER_FILE)
    logging.info("Total records: %d", len(records))

    logging.info("Loading sentence-transformers model: %s", EMBEDDING_MODEL_NAME)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    updated_records: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records, start=1):
        nct_id = rec.get("nct_id")
        if not nct_id:
            logging.warning("Record %d is missing nct_id; skipping LCS", idx)
            updated_records.append(rec)
            continue

        logging.info("(%d/%d) Computing LCS for %s",
                     idx, len(records), nct_id)

        pdf_path = find_icf_pdf(nct_id)
        if pdf_path is None:
            logging.warning(
                "No PDF found for %s in completed/terminated directories; "
                "LCS will be null",
                nct_id,
            )
            rec["lcs_readability"] = None
            rec["lcs_semantic_coherence"] = None
            rec["lcs_structural_coherence"] = None
            rec["linguistic_comprehensibility_score"] = None
            updated_records.append(rec)
            continue

        icf_text = extract_icf_text(pdf_path)
        lcs_results = compute_lcs_for_text(model, icf_text)

        rec.update(lcs_results)
        updated_records.append(rec)

    # Persist the updated records back to the master file
    MASTER_FILE.parent.mkdir(parents=True, exist_ok=True)
    with MASTER_FILE.open("w", encoding="utf-8") as fh:
        json.dump(updated_records, fh, indent=2, ensure_ascii=False)

    logging.info(
        "Updated master file with Linguistic Comprehensibility Scores for %d records: %s",
        len(updated_records),
        MASTER_FILE,
    )


if __name__ == "__main__":
    main()
