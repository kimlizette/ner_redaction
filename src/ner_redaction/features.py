"""Morphological and contextual feature extraction for sequence NER models.

Designed for traditional ML baselines (CRF and LinearSVC) so that training
and unseen raw-text inference use the exact same feature representation
without requiring gold-standard POS annotations at inference time.
"""

from __future__ import annotations

from collections.abc import Sequence

ORG_SUFFIXES: tuple[str, ...] = (
    "ltd",
    "inc",
    "corp",
    "plc",
    "llc",
    "gmbh",
    "agency",
    "bank",
    "group",
    "university",
)


def word_shape(word: str) -> str:
    """Map characters to coarse orthographic shape (e.g. 'McDonald' -> 'XxXxxxxx')."""
    return "".join(
        "X" if ch.isupper() else "x" if ch.islower() else "d" if ch.isdigit() else ch
        for ch in word
    )


def word2features(
    tokens: Sequence[str],
    index: int,
    pos_tags: Sequence[str | int] | None = None,
) -> dict[str, object]:
    """Extract lexical, orthographic, and ±2-window context features for a token.

    Args:
        tokens: Sequence of word tokens in a sentence.
        index: Position of the target token in ``tokens``.
        pos_tags: Optional sequence of POS tags aligned with ``tokens``.
            Omit when evaluating or deploying on raw unseen text so training
            and inference feature spaces remain identical.
    """
    word = tokens[index]
    lower = word.lower()

    features: dict[str, object] = {
        "bias": 1.0,
        "word.lower()": lower,
        "word[-4:]": word[-4:],
        "word[-3:]": word[-3:],
        "word[-2:]": word[-2:],
        "word[:3]": word[:3],
        "word.isupper()": word.isupper(),
        "word.istitle()": word.istitle(),
        "word.isdigit()": word.isdigit(),
        "word.isnumeric()": word.isnumeric(),
        "len(word)": len(word),
        "word.shape": word_shape(word),
        "word.is_org_suffix": any(lower.endswith(s) for s in ORG_SUFFIXES),
        "word.has_dots": "." in word,
    }

    if pos_tags is not None:
        features["postag"] = str(pos_tags[index])

    # Previous token(s)
    if index > 0:
        prev1 = tokens[index - 1]
        features.update(
            {
                "-1:word.lower()": prev1.lower(),
                "-1:word.istitle()": prev1.istitle(),
                "-1:word.isupper()": prev1.isupper(),
            }
        )
        if pos_tags is not None:
            features["-1:postag"] = str(pos_tags[index - 1])

        if index > 1:
            prev2 = tokens[index - 2]
            features.update(
                {
                    "-2:word.lower()": prev2.lower(),
                    "-2:word.istitle()": prev2.istitle(),
                }
            )
    else:
        features["BOS"] = True

    # Next token(s)
    if index < len(tokens) - 1:
        next1 = tokens[index + 1]
        features.update(
            {
                "+1:word.lower()": next1.lower(),
                "+1:word.istitle()": next1.istitle(),
                "+1:word.isupper()": next1.isupper(),
            }
        )
        if pos_tags is not None:
            features["+1:postag"] = str(pos_tags[index + 1])

        if index < len(tokens) - 2:
            next2 = tokens[index + 2]
            features.update(
                {
                    "+2:word.lower()": next2.lower(),
                    "+2:word.istitle()": next2.istitle(),
                }
            )
    else:
        features["EOS"] = True

    return features


def extract_sentence_features(
    tokens: Sequence[str],
    pos_tags: Sequence[str | int] | None = None,
) -> list[dict[str, object]]:
    """Extract feature dictionaries for every token in a sentence."""
    return [word2features(tokens, i, pos_tags=pos_tags) for i in range(len(tokens))]
