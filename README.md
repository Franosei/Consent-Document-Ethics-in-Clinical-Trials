# Measuring Clinical Trial Consent Documents with AI

A computational framework that converts unstructured consent documents into measurable variables, then tests those variables against what happened in the trials.

[![DOI](https://img.shields.io/badge/DOI-10.1007%2Fs11673--026--10588--y-blue)](https://doi.org/10.1007/s11673-026-10588-y)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0005--6584--8453-green)](https://orcid.org/0009-0005-6584-8453)
[![License: MIT](https://img.shields.io/badge/Code-MIT-lightgrey)](LICENSE)

This repository holds the code, prompts and processed data for:

> Osei, F. (2026). *Ethical and Linguistic Quality of Participant Information Sheets and Their Association with Recruitment Outcomes: An Empirical Bioethics Study of Clinical Trials.* Journal of Bioethical Inquiry. https://doi.org/10.1007/s11673-026-10588-y

## Why I built this

Many clinical trials stop because they cannot find enough participants. People often assume that clearer consent forms would help. I wanted to test that with data.

The difficulty is that a consent form is not data. It is a long PDF, written differently by every sponsor and sometimes scanned. You cannot put "is the risk section clear?" into a regression model.

So the real problem was measurement: how do you turn a document like that into numbers that mean something, can be checked, and can be compared across hundreds of trials? This framework is my answer.

## What I found

**In 236 industry-sponsored trials, consent quality did not predict termination for poor recruitment.** Three different statistical models gave the same answer.

| Measure | Multinomial model | Binary logistic model | Fine–Gray model |
|---|---|---|---|
| Ethical clarity | p = 0.276 | p = 0.235 | p = 0.328 |
| Linguistic comprehensibility | p = 0.175 | p = 0.899 | p = 0.686 |
| Cognitive burden | p = 0.874 | p = 0.657 | p = 0.857 |

The multinomial column compares trials terminated for poor accrual with completed trials. Full estimates and confidence intervals are in Tables 2–4 of the article.

This does not mean consent quality is unimportant. Clear consent matters because people deserve to understand what they are agreeing to. The result says it should not be treated as a fix for recruitment.

## How the framework works

```mermaid
flowchart LR
    A[Consent PDFs] --> B[Text extraction<br/>two parsers, then OCR]
    B --> C[LLM scoring<br/>10 disclosures, 0-2]
    B --> D[Embeddings and<br/>readability]
    B --> E[Terminology<br/>lexicon]
    C --> F[Ethical clarity]
    D --> G[Linguistic<br/>comprehensibility]
    E --> H[Cognitive burden]
    F --> I[Three statistical models]
    G --> I
    H --> I
    J[ClinicalTrials.gov<br/>outcomes] --> I
```

### 1. Ethical clarity: turning judgement into a score

A constrained language model (GPT-4o-mini, temperature 0) checks each document for ten disclosures drawn from ICH E6(R3): research status, purpose, procedures, risks, benefits, alternatives, voluntariness, withdrawal, confidentiality and contacts.

Each is scored 0 (absent), 1 (partial or unclear) or 2 (clear and complete):

```
ethical_clarity = sum of 10 scores / 20
```

The model may return only a JSON object with ten named integer fields. The code then checks that each value is a whole number between 0 and 2. The output is a set of scores you can inspect, not a paragraph you have to interpret.

### 2. Linguistic comprehensibility: more than readability

Readability formulas count syllables and sentence length. They cannot tell whether a document stays on topic or follows a sensible order. I combined three components:

- **Readability:** Flesch Reading Ease, Flesch–Kincaid and SMOG, each rescaled to 0–1
- **Semantic coherence:** average cosine similarity between each sentence embedding and the document's mean embedding
- **Structural coherence:** how closely sentences fit their paragraph, and how closely each paragraph follows the last

```
comprehensibility = mean(readability, semantic coherence, structural coherence)
```

Embeddings come from `all-MiniLM-L6-v2` (Sentence-Transformers).

### 3. Cognitive burden: the weight of technical language

A predefined lexicon of single-word and multi-word biomedical terms is matched against the text:

```
cognitive_burden = technical words / total words
```

### 4. Testing the measures

| Model | Why it is there |
|---|---|
| Multinomial logistic regression | Separates completed trials, poor-accrual terminations and other terminations |
| Binary logistic regression | Asks the direct question: did this trial stop for poor accrual? |
| Fine–Gray competing risks | Accounts for time, and for trials that stop for another reason first |

## One document, start to finish

Trial `NCT03971643`, an 8,169-word consent form:

| Measure | Score | How it was reached |
|---|---|---|
| Ethical clarity | 0.80 | 16 of 20 points. Confidentiality and contacts scored 1, alternatives scored 0, the rest scored 2 |
| Comprehensibility | 0.60 | Readability 0.33, semantic coherence 0.72, structural coherence 0.76 |
| Cognitive burden | 0.0045 | 37 technical words out of 8,169 |

## What makes this work distinctive

The language model is an existing tool. So are embeddings, readability formulas and regression. The contribution is the design that joins them into one measurement system.

- **It measures documents instead of rewriting them.** Much of the work on language models and consent forms generates or simplifies text. Here the model is a measuring instrument with a fixed scale.
- **It looks at three dimensions together.** What a document discloses, how well it holds together and how technical it is are measured separately, by different techniques.
- **Hypothesis testing stays outside the language model.** The model produces scores and labels. Conventional statistical models test the hypotheses, and anyone can rerun them.
- **It connects documents to outcomes.** Scores are linked to registry records, so document quality can be tested against what happened to the trial.
- **Every step is open.** Prompts, scoring rules, code and processed data are all here.

### Where it sits among related work

| Study | Focus |
|---|---|
| [eClinicalMedicine, 2024](https://doi.org/10.1016/j.eclinm.2024.102814) | Readability of consent forms and participant dropout |
| [Amugongo et al., JMIR Medical Informatics, 2026](https://doi.org/10.2196/95417) | Language model review of consent forms for data-reuse terms |
| **This work** | Disclosure, coherence and terminology, tested against termination for poor recruitment |

## Repository map

| Path | Contents |
|---|---|
| `codes/` | Python pipeline: extraction, scoring and dataset preparation |
| `rcodes/` | R scripts for the three models |
| `icf_2/completed/`, `icf_2/terminated/` | Source consent documents, named by NCT ID |
| `icf_2/tabular_data/` | Processed data, including `trials_modelling_dataset.csv` |
| `logs/` | Logs from the scoring runs |

## Reproduce the results

**To check the published models, you need only R.** The scored dataset is included, so no API key is required. Run from the repository root:

```bash
Rscript -e 'install.packages(c("tidyverse", "nnet", "broom", "cmprsk", "patchwork", "scales"))'

Rscript rcodes/primary_multinomial_ethics.R
Rscript rcodes/secondary_binary_accrual.R
Rscript rcodes/finegray_competing_risks.R
```

**To rebuild everything from the PDFs,** install the Python packages and add an `OPENAI_API_KEY` to a `.env` file:

```bash
pip install openai python-dotenv sentence-transformers scikit-learn textstat \
            pandas numpy matplotlib requests pdfplumber PyPDF2 pdf2image pytesseract
```

OCR also needs Tesseract and Poppler on your system. Then run, in order:

| Step | Script | What it does |
|---|---|---|
| 1 | `extract_icf_trials.py` | Gets trial records from the ClinicalTrials.gov API |
| 2 | `classify_termination_reasons.py` | Sorts each stated termination reason into poor accrual or other, using GPT-4o-mini |
| 3 | `build_operational_duration_dataset.py` | Calculates trial duration |
| 4 | `score_icf_ethics.py` | Scores the ten disclosures |
| 5 | `compute_lcs.py` | Calculates comprehensibility |
| 6 | `compute_cognitive_burden.py` | Calculates terminology density |
| 7 | `prepare_final_analysis_dataset.py` | Applies the exclusions and writes the modelling dataset |

All seven are in `codes/`. Hosted language models change over time, so rebuilt scores may differ slightly from the published ones.

## Use it on your own documents

1. Put your PDFs in `icf_2/completed/` and `icf_2/terminated/`, named by NCT ID.
2. Edit the ten items in `score_icf_ethics.py` if your documents need different disclosures.
3. Edit the word list in `compute_cognitive_burden.py` for your field.
4. Run the steps above.

The same approach could be adapted to protocols, patient leaflets or other regulated documents, with a scoring scheme checked for that purpose. If you try it, please open an issue. I would like to know what worked and what did not.

## Limits to know about

- **Association, not cause.** This is an observational study of English-language, industry-sponsored trials.
- **Long documents are shortened before LLM scoring.** The logged run used the first 20,000 characters. The current script allows 30,000.
- **LLM scores have not yet been compared with human raters.** The breakdown for every document is in the data, so this can be done.
- **Enrolment is the registry's enrolment figure,** which for nearly all these trials is the actual number enrolled, not the planned number.

## Citation

```bibtex
@article{osei2026consent,
  author  = {Osei, Francis},
  title   = {Ethical and Linguistic Quality of Participant Information Sheets
             and Their Association with Recruitment Outcomes:
             An Empirical Bioethics Study of Clinical Trials},
  journal = {Journal of Bioethical Inquiry},
  year    = {2026},
  doi     = {10.1007/s11673-026-10588-y}
}
```

## Licence and contact

The code is released under the [MIT License](LICENSE). Consent documents come from public registry records and remain the property of their owners.

**Francis Osei**, Bayezian Limited | [ORCID](https://orcid.org/0009-0005-6584-8453) | [francis@bayezian.com](mailto:francis@bayezian.com)

---

*README rewritten in December 2026 to match the published article. The earlier version described a previous stage of the analysis.*
