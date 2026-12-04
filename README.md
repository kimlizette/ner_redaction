# Scalable Corporate Entity Redaction (NER) for GDPR & DSAR Audits

[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-FFD21E?logoColor=black)](https://huggingface.co/spaces/kimlizette/ner-redaction-demo)
[![PyPI version](https://img.shields.io/pypi/v/ner-redaction)](https://pypi.org/project/ner-redaction/)
[![CI](https://github.com/kimlizette/ner_redaction/actions/workflows/ci.yml/badge.svg)](https://github.com/kimlizette/ner_redaction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-3.7%2B-09A3D5?logo=spacy&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-CRF%20%2F%20SVM-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end Named Entity Recognition (NER) benchmark and installable Python library (`ner-redaction`) for identifying and masking third-party corporate client names (`ORG`) in unstructured text to support **Data Subject Access Request (DSAR)** and **UK GDPR** compliance workflows.

> **Try it live (in-browser, privacy-first):** [ner-redaction-demo on Hugging Face Spaces](https://huggingface.co/spaces/kimlizette/ner-redaction-demo) — runs Transformer NER locally in WebAssembly so no text leaves your browser.

---

## Business Problem

Organisations responding to DSARs must locate and redact third-party Personally Identifiable Information (PII) and confidential corporate client names within a strict **30-day statutory window**. Manual redaction across large email and document archives is slow and error-prone, while non-compliance under UK GDPR carries fines of up to **£17.5 million or 4% of global annual turnover** (ICO, 2025).

This project evaluates the **accuracy vs. latency trade-off** across four ML architectures—two traditional models and two deep learning models—on the **CoNLL-2003** held-out test set, and packages the winning pipeline into an auditable redaction library with automated **human-in-the-loop (HITL)** compliance flags.

---

## Benchmark Results (CoNLL-2003 Test Set)

All four architectures were evaluated identically on the held-out **CoNLL-2003 test split (3,453 sentences)** using strict entity-level precision, recall, and F1-score (`seqeval` / `spacy evaluate`), and timed end-to-end on the same 500 raw test sentences (including feature extraction/tokenisation).

| Model Family | Architecture | `ORG` Precision | `ORG` Recall | `ORG` F1-Score | Overall F1 | End-to-End Latency (ms/sent) | Target Met? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Traditional ML | **CRF** (`sklearn-crfsuite`, tuned L-BFGS) | 0.789 | 0.697 | **0.740** | 0.814 | 0.102 ms | Yes (≥ 0.70) |
| Traditional ML | **SVM** (`LinearSVC`, hinge loss) | 0.647 | 0.691 | **0.668** | 0.759 | 0.186 ms | No (< 0.70) |
| Deep Learning | **spaCy** (Transition-based CNN) | 0.801 | 0.741 | **0.770** | 0.818 | 0.476 ms | No (< 0.85) |
| Deep Learning | **DistilRoBERTa** (`distilroberta-base`, 3 epochs) | **0.891** | **0.843** | **0.866** | **0.886** | 11.461 ms | **Yes (≥ 0.85)** |

![The DSAR Efficiency-Privacy Frontier](assets/efficiency_privacy_frontier.png)

### Key Takeaways
- **Best accuracy for compliance:** Fine-tuned **DistilRoBERTa** (3 epochs) surpassed the 0.85 target with **86.6% `ORG` F1** (**89.1% precision**, **84.3% recall**) and **88.6% overall F1** on the unseen test set—a +9.6 F1-point jump over spaCy CNN and +12.6 points over tuned CRF.
- **Strong lightweight baselines:** Removing gold POS-tag dependencies and using shared ±2-window morphological features (`ner_redaction.features`) lifted the tuned **CRF** to **74.0% `ORG` F1** at just **0.102 ms/sentence** (~9,800 sentences/sec on CPU), while **spaCy CNN** reached **77.0% `ORG` F1** at **0.476 ms/sentence**.
- **Clear accuracy–latency trade-off:** DistilRoBERTa processes ~87 sentences/second on CPU (11.46 ms/sentence)—fast enough to audit tens of thousands of DSAR documents well inside the 30-day statutory deadline while minimising missed corporate entities.

---

## Error Analysis (Confusion Matrix)

Token-level evaluation of **DistilRoBERTa** on pre-tokenised CoNLL-2003 test documents (1-to-1 token alignment) reveals where remaining `ORG` errors occur:

![Normalised Confusion Matrix: DistilRoBERTa (CoNLL-2003 Test Set)](assets/confusion_matrix.png)

- **Strong diagonal performance:** `PER` (96%), `LOC` (95%), `O` (99%), `ORG` (86%), and `MISC` (84%).
- **Primary `ORG` confusion is `ORG → LOC` (8%) and `ORG → MISC` (4%):** Corporate names containing geographic terms or acronyms are occasionally tagged as locations or miscellaneous entities, while true misses to non-entity (`ORG → O`) are only **2%**.
- **Design implication:** Because `ORG → LOC` accounts for the largest share of missed organisations, [`ner_redaction.redactor`](src/ner_redaction/redactor.py) automatically triggers a **human-in-the-loop review flag** whenever `LOC` entities or residual corporate cues (`Ltd`, `Holdings`, `PLC`, etc.) appear in a document.

---

## Dataset & Exploratory Data Analysis

The project uses the [CoNLL-2003](https://huggingface.co/datasets/eriktks/conll2003) dataset (14,041 train / 3,250 validation / 3,453 test sentences) annotated in IOB2 format across `PER`, `ORG`, `LOC`, `MISC`, and `O`. No lowercasing or stop-word removal is applied so models retain orthographic cues critical for entity boundaries.

Because non-entity (`O`) tokens account for **~83% of the training corpus** (169,578 tokens vs. 10,025 `ORG` tokens), simple accuracy is misleading; entity-level **F1-score** is used as the primary metric.

<p align="center">
  <img src="assets/eda_tag_distribution.png" alt="Distribution of NER Tags in CoNLL-2003 Train" width="48%" />
  <img src="assets/eda_org_wordcloud.png" alt="Most Frequent ORG Entities in Training Set" width="48%" />
</p>

---

## Qualitative Comparison & Redaction Output

On an unseen DSAR sentence — `"I am writing to request a DSAR for Microsoft and the University of Hull"`:

| Token | CRF | SVM | spaCy CNN | DistilRoBERTa |
| :--- | :---: | :---: | :---: | :---: |
| `DSAR` | `B-ORG` *(FP)* | `B-ORG` *(FP)* | `B-ORG` *(FP)* | `B-MISC` |
| `Microsoft` | `B-ORG` | `B-ORG` | `B-ORG` | `B-ORG` |
| `and` / `the` | `O` | `O` | `O` | `O` |
| `University of Hull` | `B-ORG I-ORG I-ORG` | `B-ORG I-ORG I-ORG` | `B-ORG I-ORG I-ORG` | `B-ORG I-ORG I-ORG` |

While CRF, SVM, and spaCy CNN misclassify the uppercase acronym `DSAR` as an organisation, **DistilRoBERTa** uses sentence-level context to distinguish the regulatory process (`B-MISC`) from actual corporate entities.

Passing a multi-organisation DSAR request through [`SpacyEntityRedactor`](src/ner_redaction/redactor.py) masks each corporate span with a consistent pseudonym and emits a JSON compliance audit log (without storing raw PII):

```text
Original:
 I am writing to request a DSAR covering all correspondence between Microsoft, the University of Hull, and Microsoft UK regarding my account.

Redacted:
 I am writing to request a DSAR covering all correspondence between [ORG_1], the [ORG_2], and [ORG_3] regarding my account.
```

```json
{
  "redacted_text": "I am writing to request a DSAR covering all correspondence between [ORG_1], the [ORG_2], and [ORG_3] regarding my account.",
  "redacted_count": 3,
  "redacted_entities": [
    { "text": "Microsoft", "label": "ORG", "start_char": 67, "end_char": 76, "placeholder": "[ORG_1]" },
    { "text": "University of Hull", "label": "ORG", "start_char": 82, "end_char": 100, "placeholder": "[ORG_2]" },
    { "text": "Microsoft UK", "label": "ORG", "start_char": 106, "end_char": 118, "placeholder": "[ORG_3]" }
  ],
  "review_required": false,
  "review_reasons": []
}
```

---

## Quick Start

### 1. Install the Library

Install directly from [PyPI](https://pypi.org/project/ner-redaction/):

```bash
# Core redaction & feature extraction library (lightweight, zero heavy deps)
pip install ner-redaction

# With spaCy or Transformer inference support
pip install "ner-redaction[spacy]"
pip install "ner-redaction[transformers]"

# With the interactive Gradio web demo
pip install "ner-redaction[demo]"
```

Or install locally from source (including notebook training dependencies):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[train]"
```

### 2. Run Experiments & Train Models

Open and run [project.ipynb](project.ipynb) (**Kernel → Restart & Run All**) to reproduce EDA, CRF/SVM training, spaCy CNN + DistilRoBERTa fine-tuning, test-set evaluation, and plots in `assets/`.

### 3. Redact Text via CLI or Python API

Installing the package registers the `ner-redact` command. Point `--model` at either a fine-tuned model directory (`./output_distil/model-best`) or any installed spaCy pipeline (`en_core_web_sm` / `en_core_web_trf`):

```bash
ner-redact \
  --model ./output_distil/model-best \
  --text "I am writing to request a DSAR for Microsoft and the University of Hull." \
  --audit-log audit_summary.json
```

Or use the Python API directly:

```python
from ner_redaction import SpacyEntityRedactor

redactor = SpacyEntityRedactor("./output_distil/model-best", target_labels=("ORG",))
result = redactor.redact("Please share records involving Acme Corp and Acme Corp.")

print(result.redacted_text)      # "Please share records involving [ORG_1] and [ORG_1]."
print(result.review_required)    # True if residual corporate cues or ambiguous LOCs remain
print(result.to_audit_dict())    # JSON-serialisable DSAR audit summary
```

### 4. Interactive Web Demos (Live & Local)

- **Live in-browser demo (Hugging Face Spaces):** [huggingface.co/spaces/kimlizette/ner-redaction-demo](https://huggingface.co/spaces/kimlizette/ner-redaction-demo) — powered by [`docs/index.html`](docs/index.html) and Transformers.js (`Xenova/bert-base-NER` running locally in WebAssembly; zero server cost, no text leaves the browser).
- **Local Gradio UI** (auto-detects `./output_distil/model-best` if trained, or falls back to `en_core_web_sm`):

```bash
pip install -e ".[demo]"
python app.py
```

You can also point the local Gradio demo to a specific model directory or spaCy package:

```bash
NER_REDACTION_MODEL=./output_distil/model-best python app.py
```

### 5. Run Unit Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
# Or, after `pip install -e .`:
python3 -m unittest discover -s tests -v
```

### 6. Publish a Release to PyPI

This repository includes an automated PyPI **Trusted Publishing** workflow ([`.github/workflows/publish.yml`](.github/workflows/publish.yml)) that tests, builds (`sdist` + `wheel`), validates with `twine check`, and publishes automatically without storing API tokens:

1. Register `kimlizette/ner_redaction` as a Trusted Publisher on [PyPI](https://pypi.org/manage/account/publishing/) (and optionally [TestPyPI](https://test.pypi.org/manage/account/publishing/)) with workflow `publish.yml` and environment `pypi` (`testpypi`).
2. Bump `version` in [`pyproject.toml`](pyproject.toml) and [`src/ner_redaction/__init__.py`](src/ner_redaction/__init__.py) and update [`CHANGELOG.md`](CHANGELOG.md).
3. Test first via **Actions → Publish to PyPI → Run workflow (`testpypi`)**, then create a GitHub Release (e.g., `v0.1.0`) to publish live to PyPI.

---

## Repository Structure

```text
ner_redaction/
├── .github/workflows/
│   ├── ci.yml                           # Automated unit tests, CLI & notebook checks
│   └── publish.yml                      # Automated TestPyPI / PyPI Trusted Publishing workflow
├── assets/
│   ├── confusion_matrix.png             # Normalised DistilRoBERTa confusion matrix (test set)
│   ├── eda_org_wordcloud.png            # Most frequent ORG tokens in CoNLL-2003
│   ├── eda_tag_distribution.png         # Class imbalance across NER tags
│   └── efficiency_privacy_frontier.png  # ORG F1-score vs. end-to-end latency (test set)
├── docs/
│   └── index.html                       # Static in-browser Transformers.js demo (HF Spaces / GH Pages)
├── src/ner_redaction/
│   ├── __init__.py                      # Public package exports & version
│   ├── features.py                      # Shared lexical/orthographic NER features (CRF & SVM)
│   └── redactor.py                      # Span redaction, consistent pseudonyms, HITL flags & CLI
├── tests/
│   ├── test_app.py                      # Unit tests for Gradio demo UI helpers
│   └── test_redactor.py                 # Unit tests for feature extraction & redaction pipeline
├── app.py                               # Interactive Gradio web demo (local / Hugging Face Spaces)
├── CHANGELOG.md                         # Release history
├── project.ipynb                        # Full exploratory analysis, training & benchmarking notebook
├── pyproject.toml                       # PyPI packaging metadata, optional extras & `ner-redact` CLI
├── requirements.txt                     # Flat dependency list for notebook reproduction
├── .gitignore
├── LICENSE
└── README.md
```

---

## Limitations & Future Work

- **Domain shift:** CoNLL-2003 consists of 1996–1997 Reuters newswire text; production DSAR corpora (emails, chat logs, invoices, legal contracts) contain noisier formatting and modern company names. Fine-tuning on domain-specific legal/enterprise corpora is the primary next step.
- **Model optimisation:** Exporting the fine-tuned Transformer to **ONNX Runtime** with INT8 quantisation can significantly reduce CPU inference latency while retaining Transformer-level recall.
- **Expanded PII coverage:** Extending redaction rules to combine NER (`ORG`, `PER`) with regex/Presidio detectors for emails, account numbers, and UK National Insurance numbers.

---

## Key References

- Devlin, J., Chang, M., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT.
- Tjong Kim Sang, E. F., & De Meulder, F. (2003). *Introduction to the CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition*.
- Sutton, C., & McCallum, A. (2010). *An Introduction to Conditional Random Fields*. Foundations and Trends in Machine Learning.
- Mainetti, L., & Elia, A. (2025). *Detecting Personally Identifiable Information Through Natural Language Processing: A Step Forward*. Applied System Innovation, 8(2), 55.
- Information Commissioner's Office (ICO) (2025). *UK GDPR Guidance and Enforcement*.

## License

This project is released under the [MIT License](LICENSE).
