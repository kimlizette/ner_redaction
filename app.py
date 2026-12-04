"""Interactive Gradio web demo for GDPR/DSAR corporate entity redaction.

Run locally:
    pip install -e ".[demo]"
    python app.py

Or specify a custom model path / spaCy pipeline name:
    NER_REDACTION_MODEL=./output_distil/model-best python app.py

Ready for 1-click deployment on Hugging Face Spaces (Gradio SDK).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from collections.abc import Sequence

from ner_redaction.redactor import EntitySpan, RedactionResult, redact_spans

# Map OntoNotes labels (used by en_core_web_*) onto CoNLL-2003 labels
# so the UI checkboxes work identically for both fine-tuned and pretrained models.
LABEL_NORMALISATION: dict[str, str] = {
    "PERSON": "PER",
    "GPE": "LOC",
    "NORP": "MISC",
}

DEFAULT_MODEL_CANDIDATES: tuple[str, ...] = (
    "./output_distil/model-best",
    "./output_bert/model-best",
    "./output/model-best",
)

SAMPLE_EXAMPLES: list[list[object]] = [
    [
        "I am writing to request a DSAR covering all correspondence between "
        "Microsoft, the University of Hull, and Microsoft UK regarding my account.",
        ["ORG"],
        True,
        True,
    ],
    [
        "Please provide every email exchanged with Acme Holdings Ltd. and Barclays Bank "
        "involving Jane Smith. Note that Barclays Bank confirmed the transfer last month.",
        ["ORG"],
        True,
        True,
    ],
    [
        "Under UK GDPR Article 15, please disclose internal audit notes referencing "
        "Great British Energy, Reuters Newsroom, and our London office.",
        ["ORG"],
        True,
        True,
    ],
]


def resolve_default_model() -> str:
    """Resolve the best available NER model (env var -> local trained -> en_core_web_sm)."""
    env_model = os.environ.get("NER_REDACTION_MODEL")
    if env_model:
        return env_model

    for candidate in DEFAULT_MODEL_CANDIDATES:
        if Path(candidate).exists():
            return candidate

    return "en_core_web_sm"


@lru_cache(maxsize=4)
def _load_spacy_pipeline(model_name_or_path: str):
    import spacy

    try:
        return spacy.load(model_name_or_path)
    except OSError as exc:
        raise OSError(
            f"Could not load spaCy model {model_name_or_path!r}. "
            "Train a model via `project.ipynb`, set NER_REDACTION_MODEL, "
            "or install a pretrained model with `python -m spacy download en_core_web_sm`."
        ) from exc


def extract_spacy_spans(text: str, model_name_or_path: str) -> list[EntitySpan]:
    """Run a spaCy/Transformer NER pipeline and return normalised EntitySpans."""
    nlp = _load_spacy_pipeline(model_name_or_path)
    doc = nlp(text)
    return [
        EntitySpan(
            text=ent.text,
            label=LABEL_NORMALISATION.get(ent.label_, ent.label_),
            start_char=ent.start_char,
            end_char=ent.end_char,
        )
        for ent in doc.ents
    ]


def build_highlighted_segments(
    text: str,
    spans: Sequence[EntitySpan],
) -> list[tuple[str, str | None]]:
    """Convert raw text and character spans into Gradio HighlightedText segments."""
    if not text:
        return []

    ordered = sorted(spans, key=lambda s: (s.start_char, s.end_char))
    segments: list[tuple[str, str | None]] = []
    cursor = 0

    for span in ordered:
        if span.start_char < cursor or span.end_char > len(text):
            continue
        if span.start_char > cursor:
            segments.append((text[cursor : span.start_char], None))
        segments.append((text[span.start_char : span.end_char], span.label))
        cursor = span.end_char

    if cursor < len(text):
        segments.append((text[cursor:], None))

    return segments


def format_review_status(result: RedactionResult) -> str:
    """Format a Markdown compliance banner for human-in-the-loop triage."""
    if not result.review_required:
        return (
            "### Compliance Status: Ready for Automated Disclosure\n"
            f"Redacted **{len(result.redacted_entities)}** entity mention(s) with no "
            "residual corporate cues or ambiguous `LOC` entities detected."
        )

    bullets = "\n".join(f"- {reason}" for reason in result.review_reasons)
    return (
        "### Compliance Status: Human-in-the-Loop Review Recommended\n"
        f"Redacted **{len(result.redacted_entities)}** entity mention(s), "
        "but the following potential edge case(s) should be verified before DSAR release:\n"
        f"{bullets}"
    )


def analyze_and_redact(
    text: str,
    spans: Sequence[EntitySpan],
    target_labels: Sequence[str] = ("ORG",),
    consistent_mapping: bool = True,
    flag_unredacted_cues: bool = True,
) -> tuple[list[tuple[str, str | None]], str, str, dict[str, object]]:
    """Core UI pipeline decoupled from model loading for deterministic unit testing."""
    if not text or not text.strip():
        empty_audit: dict[str, object] = {
            "redacted_text": "",
            "redacted_count": 0,
            "redacted_entities": [],
            "review_required": False,
            "review_reasons": [],
        }
        return [], "", "Enter text to inspect and redact corporate entities.", empty_audit

    result = redact_spans(
        text=text,
        spans=spans,
        target_labels=tuple(target_labels),
        consistent_mapping=consistent_mapping,
        flag_unredacted_cues=flag_unredacted_cues,
    )
    highlighted = build_highlighted_segments(text, spans)
    status_md = format_review_status(result)
    return highlighted, result.redacted_text, status_md, result.to_audit_dict()


def build_demo(model_name_or_path: str | None = None):
    """Build and return the Gradio Blocks application."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "Gradio is required to launch the web demo. "
            'Install it with `pip install -e ".[demo]"`.'
        ) from exc

    import inspect

    textbox_params = inspect.signature(gr.Textbox.__init__).parameters
    copy_kwargs: dict[str, object] = {}
    if "buttons" in textbox_params:
        copy_kwargs["buttons"] = ["copy"]
    elif "show_copy_button" in textbox_params:
        copy_kwargs["show_copy_button"] = True

    active_model = model_name_or_path or resolve_default_model()

    def _predict(
        text: str,
        target_labels: list[str],
        consistent_mapping: bool,
        flag_unredacted_cues: bool,
    ):
        spans = extract_spacy_spans(text, active_model) if text and text.strip() else []
        return analyze_and_redact(
            text=text,
            spans=spans,
            target_labels=target_labels or ["ORG"],
            consistent_mapping=consistent_mapping,
            flag_unredacted_cues=flag_unredacted_cues,
        )

    with gr.Blocks(title="GDPR / DSAR Corporate Entity Redaction") as demo:
        gr.Markdown(
            f"""# Scalable Corporate Entity Redaction (GDPR / DSAR)

Identify and redact third-party corporate client names (`ORG`) in unstructured text with consistent pseudonyms (`[ORG_1]`, `[ORG_2]`), structured JSON audit trails, and automated **human-in-the-loop** compliance checks.

**Active NER model:** `{active_model}`
"""
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_text = gr.Textbox(
                    label="DSAR Document / Email Text",
                    placeholder="Paste unstructured text containing corporate client names...",
                    lines=7,
                )
                target_labels = gr.CheckboxGroup(
                    choices=["ORG", "PER", "LOC", "MISC"],
                    value=["ORG"],
                    label="Entity Types to Redact",
                )
                with gr.Row():
                    consistent_mapping = gr.Checkbox(
                        value=True,
                        label="Consistent pseudonyms ([ORG_1])",
                    )
                    flag_unredacted_cues = gr.Checkbox(
                        value=True,
                        label="Human-in-the-loop compliance checks",
                    )
                submit_btn = gr.Button("Redact Entities", variant="primary")

            with gr.Column(scale=1):
                highlighted_out = gr.HighlightedText(
                    label="Detected Entities",
                    combine_adjacent=False,
                    color_map={
                        "ORG": "#ef4444",
                        "PER": "#3b82f6",
                        "LOC": "#f59e0b",
                        "MISC": "#8b5cf6",
                    },
                )
                redacted_out = gr.Textbox(
                    label="Redacted Output",
                    lines=5,
                    interactive=False,
                    **copy_kwargs,
                )
                status_out = gr.Markdown(label="Compliance Review Status")
                audit_out = gr.JSON(label="DSAR Audit Summary (Raw PII Omitted)")

        submit_btn.click(
            fn=_predict,
            inputs=[input_text, target_labels, consistent_mapping, flag_unredacted_cues],
            outputs=[highlighted_out, redacted_out, status_out, audit_out],
        )

        gr.Examples(
            examples=SAMPLE_EXAMPLES,
            inputs=[input_text, target_labels, consistent_mapping, flag_unredacted_cues],
            outputs=[highlighted_out, redacted_out, status_out, audit_out],
            fn=_predict,
            cache_examples=False,
            label="Sample DSAR Requests",
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch()
