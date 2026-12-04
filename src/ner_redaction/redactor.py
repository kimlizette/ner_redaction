"""Corporate entity redaction pipeline for DSAR and GDPR compliance workflows.

Provides:
- Span-based deterministic redaction with consistent entity pseudonyms
  (e.g. ``[ORG_1]``, ``[ORG_2]``) so document readability is preserved.
- Conversion helpers from IOB2 token sequences (CRF/SVM outputs) to character spans.
- A spaCy / Transformer wrapper with human-in-the-loop review flagging for
  ambiguous entities (e.g., LOC/MISC near organisational cues).
- A command-line interface for redacting text or files and emitting audit logs.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Terms frequently appearing alongside corporate entities that warrant
# human-in-the-loop verification if tagged as non-ORG or left unredacted.
CORPORATE_CUE_PATTERN = re.compile(
    r"\b(?:Ltd\.?|Limited|Inc\.?|Corp\.?|Corporation|PLC|LLC|LLP|GmbH|Bank|Group|Holdings|University)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EntitySpan:
    """A single detected entity span inside a document."""

    text: str
    label: str
    start_char: int
    end_char: int


@dataclass
class RedactionResult:
    """Structured output of a redaction run, suitable for DSAR audit trails."""

    original_text: str
    redacted_text: str
    redacted_entities: list[dict[str, object]] = field(default_factory=list)
    review_required: bool = False
    review_reasons: list[str] = field(default_factory=list)

    def to_audit_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable audit record (omitting raw original text)."""
        return {
            "redacted_text": self.redacted_text,
            "redacted_count": len(self.redacted_entities),
            "redacted_entities": self.redacted_entities,
            "review_required": self.review_required,
            "review_reasons": self.review_reasons,
        }


def spans_from_iob(
    tokens: Sequence[str],
    tags: Sequence[str],
    text: str | None = None,
) -> list[EntitySpan]:
    """Convert IOB2 token-level tags into character-offset ``EntitySpan`` objects.

    If ``text`` is omitted, tokens are joined with single spaces.
    """
    if len(tokens) != len(tags):
        raise ValueError(
            f"tokens and tags must have the same length ({len(tokens)} != {len(tags)})"
        )

    reconstructed = text if text is not None else " ".join(tokens)

    # Compute character start/end for each token sequentially in `reconstructed`.
    token_offsets: list[tuple[int, int]] = []
    cursor = 0
    for tok in tokens:
        idx = reconstructed.find(tok, cursor)
        if idx == -1:
            raise ValueError(
                f"Token {tok!r} could not be aligned in text starting at offset {cursor}."
            )
        end = idx + len(tok)
        token_offsets.append((idx, end))
        cursor = end

    spans: list[EntitySpan] = []
    i = 0
    while i < len(tags):
        tag = tags[i]
        if tag.startswith(("B-", "I-")):
            label = tag[2:]
            start_idx = i
            i += 1
            while i < len(tags) and tags[i] == f"I-{label}":
                i += 1
            start_char = token_offsets[start_idx][0]
            end_char = token_offsets[i - 1][1]
            spans.append(
                EntitySpan(
                    text=reconstructed[start_char:end_char],
                    label=label,
                    start_char=start_char,
                    end_char=end_char,
                )
            )
        else:
            i += 1

    return spans


def redact_spans(
    text: str,
    spans: Iterable[EntitySpan],
    target_labels: Sequence[str] = ("ORG",),
    consistent_mapping: bool = True,
    flag_unredacted_cues: bool = True,
) -> RedactionResult:
    """Redact matching entity spans from ``text`` and return an auditable result.

    Args:
        text: Input unstructured text.
        spans: Detected entity spans (may include non-target entity types).
        target_labels: Entity types to mask (defaults to ``("ORG",)``).
        consistent_mapping: When ``True``, identical entity strings receive the
            same indexed placeholder (e.g. ``[ORG_1]``) to preserve readability
            in redacted DSAR responses.
        flag_unredacted_cues: When ``True``, flags documents for human review
            if corporate suffixes remain unmasked or if ``LOC`` entities appear
            (common ORG/LOC confusion in NER).
    """
    target_set = set(target_labels)
    all_spans = sorted(spans, key=lambda s: (s.start_char, s.end_char))

    # Filter target spans and remove overlaps (keep earlier/longer span).
    selected: list[EntitySpan] = []
    last_end = -1
    for span in all_spans:
        if span.label not in target_set:
            continue
        if (
            span.start_char < 0
            or span.end_char > len(text)
            or span.start_char >= span.end_char
        ):
            continue
        if span.start_char < last_end:
            continue
        selected.append(span)
        last_end = span.end_char

    # Assign placeholders in reading order.
    placeholder_map: dict[tuple[str, str], str] = {}
    label_counters: dict[str, int] = {}
    replacements: list[tuple[EntitySpan, str]] = []

    for span in selected:
        key = (span.label, span.text.strip().lower())
        if consistent_mapping and key in placeholder_map:
            placeholder = placeholder_map[key]
        else:
            count = label_counters.get(span.label, 0) + 1
            label_counters[span.label] = count
            placeholder = f"[{span.label}_{count}]"
            if consistent_mapping:
                placeholder_map[key] = placeholder
        replacements.append((span, placeholder))

    # Apply replacements from right to left so character offsets remain valid.
    redacted = text
    for span, placeholder in reversed(replacements):
        redacted = redacted[: span.start_char] + placeholder + redacted[span.end_char :]

    audit_entities = [
        {
            **asdict(span),
            "placeholder": placeholder,
        }
        for span, placeholder in replacements
    ]

    # Human-in-the-loop compliance checks.
    review_reasons: list[str] = []
    if flag_unredacted_cues:
        residual_cues = CORPORATE_CUE_PATTERN.findall(redacted)
        if residual_cues:
            unique_cues = sorted(set(residual_cues))
            review_reasons.append(
                f"Residual corporate cue(s) remain unredacted: {', '.join(unique_cues)}"
            )

        non_target_loc = [s.text for s in all_spans if s.label == "LOC"]
        if non_target_loc:
            review_reasons.append(
                "LOC entity detected (verify not an organisation/brand name): "
                + ", ".join(sorted(set(non_target_loc)))
            )

    return RedactionResult(
        original_text=text,
        redacted_text=redacted,
        redacted_entities=audit_entities,
        review_required=bool(review_reasons),
        review_reasons=review_reasons,
    )


class SpacyEntityRedactor:
    """Wrapper around a trained spaCy / spaCy-Transformers NER pipeline."""

    def __init__(
        self,
        model_path: str | Path,
        target_labels: Sequence[str] = ("ORG",),
        consistent_mapping: bool = True,
    ) -> None:
        try:
            import spacy
        except ImportError as exc:
            raise ImportError(
                "spaCy is required to load a trained pipeline. "
                'Install it with `pip install "ner-redaction[spacy]"` '
                '(or `pip install "ner-redaction[transformers]"` for RoBERTa models).'
            ) from exc

        self.model_path = str(model_path)
        try:
            self.nlp = spacy.load(self.model_path)
        except OSError as exc:
            raise OSError(
                f"Could not load spaCy model {self.model_path!r}. "
                "Pass a local trained model directory (e.g. './output_distil/model-best') "
                "or an installed spaCy package (e.g. run `python -m spacy download en_core_web_sm`)."
            ) from exc
        self.target_labels = tuple(target_labels)
        self.consistent_mapping = consistent_mapping

    def redact(self, text: str) -> RedactionResult:
        """Run NER on ``text`` and redact all target entity spans."""
        doc = self.nlp(text)
        spans = [
            EntitySpan(
                text=ent.text,
                label=ent.label_,
                start_char=ent.start_char,
                end_char=ent.end_char,
            )
            for ent in doc.ents
        ]
        return redact_spans(
            text=text,
            spans=spans,
            target_labels=self.target_labels,
            consistent_mapping=self.consistent_mapping,
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Redact corporate entities (ORG) from text for GDPR/DSAR compliance."
    )
    parser.add_argument(
        "--model",
        required=True,
        help=(
            "Path to a trained spaCy model directory (e.g. ./output_distil/model-best) "
            "or an installed spaCy model name (e.g. en_core_web_sm)."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Raw text string to redact.")
    source.add_argument(
        "--input-file", type=Path, help="Path to a UTF-8 text file to redact."
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        help="Optional path to write the redacted text.",
    )
    parser.add_argument(
        "--audit-log",
        type=Path,
        help="Optional path to write a JSON audit summary.",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["ORG"],
        help="Entity labels to redact (default: ORG).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    raw_text = (
        args.text
        if args.text is not None
        else args.input_file.read_text(encoding="utf-8")
    )

    redactor = SpacyEntityRedactor(args.model, target_labels=args.labels)
    result = redactor.redact(raw_text)

    if args.output_file:
        args.output_file.write_text(result.redacted_text, encoding="utf-8")
    else:
        print(result.redacted_text)

    if args.audit_log:
        args.audit_log.write_text(
            json.dumps(result.to_audit_dict(), indent=2),
            encoding="utf-8",
        )

    if result.review_required:
        print("\n[HUMAN REVIEW RECOMMENDED]")
        for reason in result.review_reasons:
            print(f" - {reason}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
