# Changelog

All notable changes to `ner-redaction` are documented in this file.

## [0.1.0] - 2026-12-04

### Added
- Packaged `ner_redaction` under the standard `src/` layout with `pyproject.toml` and optional extras (`[spacy]`, `[transformers]`, `[demo]`, `[train]`, `[dev]`).
- `ner_redaction.features`: shared ±2-window morphological and orthographic feature extractor for CRF/SVM NER baselines without requiring gold POS tags at inference time.
- `ner_redaction.redactor`: deterministic span redaction with consistent entity pseudonyms (`[ORG_1]`, `[ORG_2]`), JSON DSAR audit summaries, human-in-the-loop (HITL) review flags (`ORG → LOC` ambiguity & residual corporate cues), `SpacyEntityRedactor`, and `ner-redact` CLI.
- `app.py`: interactive Gradio web demo for DSAR corporate entity redaction (ready for local launch or Hugging Face Spaces deployment).
- Unified CoNLL-2003 test-set benchmarking in `project.ipynb` across CRF, SVM, spaCy CNN, and DistilRoBERTa (3 epochs) with aligned token-level confusion matrix and end-to-end latency comparison.
- GitHub Actions CI (`ci.yml`) and PyPI Trusted Publishing release workflow (`publish.yml`).
