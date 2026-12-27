from __future__ import annotations

import itertools
import math
import re

import numpy as np

EN_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "if",
    "while",
    "with",
    "of",
    "to",
    "in",
    "on",
    "at",
    "for",
    "from",
    "by",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "may",
    "might",
    "can",
    "not",
    "no",
    "nor",
    "so",
    "than",
    "then",
    "that",
    "this",
    "these",
    "those",
    "i",
    "you",
    "he",
    "she",
    "it",
    "we",
    "they",
    "them",
    "his",
    "her",
    "its",
    "our",
    "their",
    "my",
    "your",
    "me",
    "him",
    "us",
    "about",
    "into",
    "over",
    "under",
    "up",
    "down",
    "out",
    "off",
    "again",
    "further",
    "once",
    "here",
    "there",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "own",
    "same",
    "too",
    "very",
    "just",
    "only",
}


def _count_syllables_en(word: str) -> int:
    word = word.lower()
    if not word:
        return 0
    if len(word) <= 3:
        return 1
    w = re.sub(r"e$", "", word)
    count = 0
    prev_v = False
    for c in w:
        is_v = c in "aeiouy"
        if is_v and not prev_v:
            count += 1
        prev_v = is_v
    return max(count, 1)


def _en_sentence_split(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]


def _en_word_split(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text)


def _zh_sentence_split(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[\u3002\uff01\uff1f!?]+", text) if s.strip()]


def _zh_chars(text: str) -> list[str]:
    return [c for c in text if "\u4e00" <= c <= "\u9fff"]


def feature_names(language: str) -> list[str]:
    if language == "en":
        return [
            "flesch",
            "fk_grade",
            "smog",
            "ari",
            "coleman_liau",
            "gunning_fog",
            "avg_sent_len",
            "avg_word_len",
            "num_words",
            "num_sents",
            "num_chars",
            "ttr",
            "root_ttr",
            "log_ttr",
            "corrected_ttr",
            "stopword_ratio",
            "syllables_per_word",
            "polysyllable_ratio",
            "pct_long_words",
            "pct_capitalised",
        ]
    return [
        "avg_sent_len_char",
        "num_chars",
        "num_sents",
        "char_ttr",
        "bigram_ttr",
        "trigram_ttr",
        "long_sent_ratio",
        "short_sent_ratio",
        "punct_density",
        "comma_density",
        "question_density",
        "exclaim_density",
        "quote_density",
        "digit_ratio",
    ]


def _en_features(text: str) -> list[float]:
    sents = _en_sentence_split(text)
    words = _en_word_split(text)
    n_sent = max(len(sents), 1)
    n_word = max(len(words), 1)
    n_char = sum(len(w) for w in words)
    syllables = [_count_syllables_en(w) for w in words]
    n_syl = sum(syllables)
    poly = sum(1 for s in syllables if s >= 3)
    long_words = sum(1 for w in words if len(w) >= 7)
    caps = sum(1 for w in words if w[:1].isupper())
    lowers = [w.lower() for w in words]
    unique = set(lowers)
    types = max(len(unique), 1)
    stopwords = sum(1 for w in lowers if w in EN_STOPWORDS)

    flesch = 206.835 - 1.015 * (n_word / n_sent) - 84.6 * (n_syl / n_word)
    fk_grade = 0.39 * (n_word / n_sent) + 11.8 * (n_syl / n_word) - 15.59
    smog = (1.0430 * math.sqrt(poly * (30.0 / n_sent)) + 3.1291) if n_sent > 0 else 0.0
    ari = 4.71 * (n_char / n_word) + 0.5 * (n_word / n_sent) - 21.43
    cl = 0.0588 * (100.0 * n_char / n_word) - 0.296 * (100.0 * n_sent / n_word) - 15.8

    gf = 0.4 * ((n_word / n_sent) + 100.0 * (poly / n_word))

    ttr = types / n_word
    root_ttr = types / math.sqrt(n_word)
    log_ttr = math.log(max(types, 2)) / math.log(max(n_word, 2))
    corrected_ttr = types / math.sqrt(2.0 * n_word)

    return [
        flesch,
        fk_grade,
        smog,
        ari,
        cl,
        gf,
        n_word / n_sent,
        n_char / n_word,
        float(n_word),
        float(n_sent),
        float(n_char),
        ttr,
        root_ttr,
        log_ttr,
        corrected_ttr,
        stopwords / n_word,
        n_syl / n_word,
        poly / n_word,
        long_words / n_word,
        caps / n_word,
    ]


def _zh_features(text: str) -> list[float]:
    sents = _zh_sentence_split(text)
    n_sent = max(len(sents), 1)
    chars = _zh_chars(text)
    n_char = max(len(chars), 1)
    char_set = set(chars)
    bigrams = set(itertools.pairwise(chars)) if len(chars) > 1 else set()
    trigrams = set(zip(chars, chars[1:], chars[2:])) if len(chars) > 2 else set()
    long_sents = sum(1 for s in sents if len(s) >= 30)
    short_sents = sum(1 for s in sents if len(s) <= 10)
    text_len = max(len(text), 1)
    punct = sum(1 for c in text if c in "\uff0c\u3002\u3001\uff1b\uff1a\uff01\uff1f,.!?;:")
    commas = sum(1 for c in text if c in "\uff0c,")
    questions = sum(1 for c in text if c in "\uff1f?")
    exclaims = sum(1 for c in text if c in "\uff01!")
    quotes = sum(1 for c in text if c in "\u201c\u201d\u2018\u2019\"'\u300c\u300d\u300e\u300f")
    digits = sum(1 for c in text if c.isdigit())

    return [
        n_char / n_sent,
        float(n_char),
        float(n_sent),
        len(char_set) / n_char,
        len(bigrams) / max(len(chars) - 1, 1),
        len(trigrams) / max(len(chars) - 2, 1),
        long_sents / n_sent,
        short_sents / n_sent,
        punct / text_len,
        commas / text_len,
        questions / text_len,
        exclaims / text_len,
        quotes / text_len,
        digits / text_len,
    ]


def extract_matrix(texts: list[str], language: str) -> np.ndarray:
    if language == "en":
        mat = np.asarray([_en_features(t) for t in texts], dtype=np.float32)
    elif language == "zh":
        mat = np.asarray([_zh_features(t) for t in texts], dtype=np.float32)
    else:
        raise ValueError(f"Unknown language: {language}")
    return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
