"""Unit tests for Gradio web demo helper functions in app.py."""

import unittest

import app
from ner_redaction.redactor import EntitySpan


class TestGradioDemoHelpers(unittest.TestCase):
    def test_build_highlighted_segments(self) -> None:
        text = "Email Microsoft and London office."
        spans = [
            EntitySpan("Microsoft", "ORG", 6, 15),
            EntitySpan("London", "LOC", 20, 26),
        ]
        segments = app.build_highlighted_segments(text, spans)
        self.assertEqual(
            segments,
            [
                ("Email ", None),
                ("Microsoft", "ORG"),
                (" and ", None),
                ("London", "LOC"),
                (" office.", None),
            ],
        )

    def test_analyze_and_redact_flags_loc_and_masks_org(self) -> None:
        text = "Contact Microsoft in London."
        spans = [
            EntitySpan("Microsoft", "ORG", 8, 17),
            EntitySpan("London", "LOC", 21, 27),
        ]
        highlighted, redacted, status_md, audit = app.analyze_and_redact(
            text=text,
            spans=spans,
            target_labels=["ORG"],
            consistent_mapping=True,
            flag_unredacted_cues=True,
        )
        self.assertEqual(redacted, "Contact [ORG_1] in London.")
        self.assertEqual(audit["redacted_count"], 1)
        self.assertTrue(audit["review_required"])
        self.assertIn("Human-in-the-Loop Review Recommended", status_md)
        self.assertEqual(len(highlighted), 5)

    def test_analyze_and_redact_empty_input(self) -> None:
        highlighted, redacted, status_md, audit = app.analyze_and_redact(
            text="   ",
            spans=[],
        )
        self.assertEqual(highlighted, [])
        self.assertEqual(redacted, "")
        self.assertEqual(audit["redacted_count"], 0)
        self.assertIn("Enter text", status_md)


if __name__ == "__main__":
    unittest.main()
