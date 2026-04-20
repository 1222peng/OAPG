"""Linguistic feature extraction and template-based natural language interpretations.

Used by the linguistic interpreter in InterpretARA (Zeng et al., 2024).
We deliberately keep this self-contained (no external linguistic toolkit)
so that the pipeline runs out-of-the-box. Features are chosen to be
informative for readability and language-appropriate for EN / ZH.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

# --------------------------------------------------------------------------- #
# English helpers
# --------------------------------------------------------------------------- #
_VOWEL_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_EN_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _count_syllables_word(word: str) -> int:
    word = word.lower()
    if not word:
        return 0
    groups = _VOWEL_RE.findall(word)
    n = len(groups)
    # silent trailing 'e'
    if word.endswith("e") and n > 1:
        n -= 1
    return max(n, 1)


def extract_features_en(text: str) -> Dict[str, float]:
    text = text.strip()
    sentences = [s for s in _EN_SENT_SPLIT.split(text) if s.strip()]
    if not sentences:
        sentences = [text] if text else [""]
    words = _WORD_RE.findall(text)
    if not words:
        words = [""]

    chars_total = sum(len(w) for w in words)
    sylls = [_count_syllables_word(w) for w in words]
    sylls_total = sum(sylls)
    n_words = max(len(words), 1)
    n_sents = max(len(sentences), 1)
    n_long = sum(1 for s in sylls if s >= 3)  # "hard" words (>=3 syllables)
    n_unique = len(set(w.lower() for w in words if w))

    avg_word_len = chars_total / n_words
    avg_sent_len_w = n_words / n_sents
    avg_sent_len_c = sum(len(s) for s in sentences) / n_sents
    avg_syll_word = sylls_total / n_words
    avg_syll_sent = sylls_total / n_sents
    ttr = n_unique / n_words
    hard_ratio = n_long / n_words

    # Flesch Reading Ease (classic formula, higher = easier)
    flesch = 206.835 - 1.015 * avg_sent_len_w - 84.6 * avg_syll_word
    # Flesch-Kincaid Grade Level
    fk_grade = 0.39 * avg_sent_len_w + 11.8 * avg_syll_word - 15.59
    # SMOG (approx)
    smog = 1.043 * (30 * n_long / n_sents) ** 0.5 + 3.1291

    return {
        "average count of characters per word": round(avg_word_len, 2),
        "average count of words per sentence": round(avg_sent_len_w, 2),
        "average count of characters per sentence": round(avg_sent_len_c, 2),
        "average count of syllables per word": round(avg_syll_word, 2),
        "average count of syllables per sentence": round(avg_syll_sent, 2),
        "type-token ratio of the text": round(ttr, 4),
        "ratio of complex words with at least three syllables": round(hard_ratio, 4),
        "Flesch reading ease score": round(flesch, 2),
        "Flesch-Kincaid grade level": round(fk_grade, 2),
        "SMOG readability index": round(smog, 2),
        "total number of sentences in the text": float(n_sents),
        "total number of words in the text": float(n_words),
    }


# --------------------------------------------------------------------------- #
# Chinese helpers
# --------------------------------------------------------------------------- #
_ZH_SENT_SPLIT = re.compile(r"[。！？!?\n]+")
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ZH_PUNCT_RE = re.compile(r"[，、；：,;:]")
_ZH_COMMA_RE = re.compile(r"[，,、]")


def extract_features_zh(text: str) -> Dict[str, float]:
    text = text.strip()
    sentences = [s.strip() for s in _ZH_SENT_SPLIT.split(text) if s.strip()]
    if not sentences:
        sentences = [text] if text else [""]

    chars = _ZH_CHAR_RE.findall(text)
    n_chars = max(len(chars), 1)
    n_sents = max(len(sentences), 1)
    n_unique_chars = len(set(chars))
    n_punct = len(_ZH_PUNCT_RE.findall(text))
    n_commas = len(_ZH_COMMA_RE.findall(text))

    # crude "word" proxy via character bigrams of consecutive CJK chars
    bigrams = [a + b for a, b in zip(chars, chars[1:])]
    n_bigrams = max(len(bigrams), 1)
    n_unique_bigrams = len(set(bigrams))

    avg_chars_sent = n_chars / n_sents
    avg_punct_sent = n_punct / n_sents
    ttr_char = n_unique_chars / n_chars
    ttr_bigram = n_unique_bigrams / n_bigrams
    long_sent_ratio = sum(1 for s in sentences if len(_ZH_CHAR_RE.findall(s)) >= 30) / n_sents
    comma_ratio = n_commas / max(n_punct, 1)

    return {
        "average count of Chinese characters per sentence": round(avg_chars_sent, 2),
        "average count of punctuation marks per sentence": round(avg_punct_sent, 2),
        "ratio of long sentences with at least thirty characters": round(long_sent_ratio, 4),
        "character level type-token ratio of the text": round(ttr_char, 4),
        "bigram level type-token ratio of the text": round(ttr_bigram, 4),
        "ratio of commas among all punctuation marks": round(comma_ratio, 4),
        "total number of Chinese characters in the text": float(n_chars),
        "total number of sentences in the text": float(n_sents),
        "total number of unique Chinese characters in the text": float(n_unique_chars),
        "total number of punctuation marks in the text": float(n_punct),
    }


# --------------------------------------------------------------------------- #
# Interpreter (template-based natural language descriptions)
# --------------------------------------------------------------------------- #
def interpret(features: Dict[str, float], language: str = "en") -> str:
    """Flatten the feature dict into a single natural-language description.

    Each feature becomes one sentence following the template
    ``"The {feature_name} is {value}."`` (Table 1 of Zeng 等, 2024).
    """
    parts: List[str] = []
    for name, value in features.items():
        if isinstance(value, float) and value.is_integer():
            v = str(int(value))
        else:
            v = str(value)
        parts.append(f"The {name} is {v}.")
    return " ".join(parts)


def extract_and_interpret(text: str, language: str) -> Tuple[Dict[str, float], str]:
    if language == "zh":
        feats = extract_features_zh(text)
    else:
        feats = extract_features_en(text)
    return feats, interpret(feats, language)


def split_segments(text: str, n_segments: int, language: str = "en") -> List[str]:
    """Split text into ``n_segments`` non-empty segments, each with roughly
    the same number of sentences (as described in the paper).
    """
    if language == "zh":
        # keep trailing punctuation by splitting but remembering indices
        raw = re.split(r"([。！？!?\n]+)", text)
        sents: List[str] = []
        buf = ""
        for chunk in raw:
            if not chunk:
                continue
            if re.match(r"[。！？!?\n]+", chunk):
                sents.append((buf + chunk).strip())
                buf = ""
            else:
                buf = chunk
        if buf.strip():
            sents.append(buf.strip())
    else:
        sents = [s.strip() for s in _EN_SENT_SPLIT.split(text.strip()) if s.strip()]

    if not sents:
        sents = [text.strip() or ""]

    # greedy equal-sentence split into n_segments
    n = len(sents)
    k = max(n_segments, 1)
    size = max(n // k, 1)
    segments: List[str] = []
    for i in range(k):
        start = i * size
        end = (i + 1) * size if i < k - 1 else n
        chunk = sents[start:end]
        if not chunk:
            chunk = [sents[-1]]  # pad with last sentence so we always have k segments
        segments.append(" ".join(chunk))
    return segments
