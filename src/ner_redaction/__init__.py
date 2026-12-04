"""Corporate entity NER feature extraction and GDPR/DSAR redaction utilities."""

__version__ = "0.1.0"

__all__ = [
    "EntitySpan",
    "RedactionResult",
    "SpacyEntityRedactor",
    "__version__",
    "extract_sentence_features",
    "redact_spans",
    "spans_from_iob",
    "word2features",
]


def __getattr__(name: str):
    if name in ("extract_sentence_features", "word2features"):
        from ner_redaction import features

        return getattr(features, name)
    if name in (
        "EntitySpan",
        "RedactionResult",
        "SpacyEntityRedactor",
        "redact_spans",
        "spans_from_iob",
    ):
        from ner_redaction import redactor

        return getattr(redactor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
