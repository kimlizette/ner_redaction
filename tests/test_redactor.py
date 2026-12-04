"""Unit tests for NER feature extraction and corporate entity redaction."""

import unittest

from ner_redaction.features import extract_sentence_features, word2features, word_shape
from ner_redaction.redactor import EntitySpan, redact_spans, spans_from_iob


class TestFeatures(unittest.TestCase):
    def test_word_shape(self) -> None:
        self.assertEqual(word_shape("McDonald"), "XxXxxxxx")
        self.assertEqual(word_shape("IBM"), "XXX")
        self.assertEqual(word_shape("3M"), "dX")
        self.assertEqual(word_shape("Co."), "Xx.")

    def test_extract_sentence_features_without_pos(self) -> None:
        tokens = ["Microsoft", "and", "Hull", "Ltd."]
        feats = extract_sentence_features(tokens)
        self.assertEqual(len(feats), 4)
        self.assertTrue(feats[0]["BOS"])
        self.assertNotIn("postag", feats[0])
        self.assertTrue(feats[-1]["EOS"])
        self.assertTrue(feats[-1]["word.has_dots"])
        self.assertEqual(feats[1]["-1:word.lower()"], "microsoft")
        self.assertEqual(feats[1]["+1:word.lower()"], "hull")

    def test_word2features_with_optional_pos(self) -> None:
        tokens = ["Acme", "Corp"]
        feat = word2features(tokens, 0, pos_tags=["NNP", "NNP"])
        self.assertEqual(feat["postag"], "NNP")
        self.assertEqual(feat["+1:postag"], "NNP")


class TestRedactor(unittest.TestCase):
    def test_spans_from_iob_and_redact(self) -> None:
        text = "I am writing to request a DSAR for Microsoft and the University of Hull"
        tokens = text.split()
        tags = [
            "O",
            "O",
            "O",
            "O",
            "O",
            "O",
            "B-MISC",
            "O",
            "B-ORG",
            "O",
            "O",
            "B-ORG",
            "I-ORG",
            "I-ORG",
        ]
        spans = spans_from_iob(tokens, tags, text=text)
        result = redact_spans(text, spans, target_labels=("ORG",))

        self.assertEqual(
            result.redacted_text,
            "I am writing to request a DSAR for [ORG_1] and the [ORG_2]",
        )
        self.assertEqual(len(result.redacted_entities), 2)
        self.assertFalse(result.review_required)

    def test_consistent_entity_placeholders(self) -> None:
        text = "Microsoft emailed Acme Corp and Microsoft confirmed."
        spans = [
            EntitySpan("Microsoft", "ORG", 0, 9),
            EntitySpan("Acme Corp", "ORG", 18, 27),
            EntitySpan("Microsoft", "ORG", 32, 41),
        ]
        result = redact_spans(text, spans, consistent_mapping=True)
        self.assertEqual(
            result.redacted_text,
            "[ORG_1] emailed [ORG_2] and [ORG_1] confirmed.",
        )

    def test_human_review_flags_residual_corporate_cues(self) -> None:
        text = "Please remove records held by Zenith Holdings Ltd."
        result = redact_spans(text, spans=[])
        self.assertTrue(result.review_required)
        self.assertTrue(
            any("Holdings" in r or "Ltd" in r for r in result.review_reasons)
        )

    def test_human_review_flags_loc_ambiguity(self) -> None:
        text = "We transferred data to London."
        spans = [EntitySpan("London", "LOC", 23, 29)]
        result = redact_spans(text, spans=spans)
        self.assertEqual(result.redacted_text, text)
        self.assertTrue(result.review_required)
        self.assertTrue(any("LOC" in r for r in result.review_reasons))


if __name__ == "__main__":
    unittest.main()
