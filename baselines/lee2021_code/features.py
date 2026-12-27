from __future__ import annotations

import itertools
import math
import re

import numpy as np

_VOWEL_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_EN_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_COMMA_RE_EN = re.compile(r"[,;:]")
_STOPWORDS_EN = frozenset(
    [
        "a",
        "an",
        "and",
        "the",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "from",
        "by",
        "with",
        "about",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "being",
        "do",
        "does",
        "did",
        "doing",
        "have",
        "has",
        "had",
        "having",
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
        "your",
        "their",
        "this",
        "that",
        "these",
        "those",
        "but",
        "or",
        "if",
        "then",
        "so",
        "than",
        "too",
        "very",
        "just",
        "also",
        "not",
        "no",
    ]
)


_SIMPLE_WORDS_EN = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "all",
        "almost",
        "also",
        "always",
        "am",
        "among",
        "an",
        "and",
        "another",
        "any",
        "apple",
        "are",
        "around",
        "as",
        "ask",
        "at",
        "away",
        "baby",
        "back",
        "bad",
        "ball",
        "be",
        "beautiful",
        "because",
        "bed",
        "been",
        "before",
        "begin",
        "behind",
        "big",
        "black",
        "blue",
        "boat",
        "book",
        "both",
        "box",
        "boy",
        "brother",
        "but",
        "buy",
        "by",
        "call",
        "came",
        "can",
        "car",
        "carry",
        "cat",
        "chair",
        "children",
        "city",
        "clean",
        "close",
        "cold",
        "color",
        "come",
        "could",
        "country",
        "cut",
        "dark",
        "day",
        "did",
        "different",
        "do",
        "does",
        "dog",
        "done",
        "door",
        "down",
        "draw",
        "dress",
        "drink",
        "eat",
        "egg",
        "end",
        "every",
        "eye",
        "face",
        "fall",
        "family",
        "far",
        "fast",
        "father",
        "feel",
        "few",
        "find",
        "fine",
        "first",
        "five",
        "fly",
        "food",
        "for",
        "four",
        "friend",
        "from",
        "fun",
        "garden",
        "get",
        "girl",
        "give",
        "go",
        "god",
        "good",
        "great",
        "green",
        "grow",
        "hand",
        "happy",
        "hard",
        "has",
        "have",
        "he",
        "head",
        "hear",
        "help",
        "her",
        "here",
        "high",
        "him",
        "his",
        "home",
        "hot",
        "house",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "jump",
        "keep",
        "kind",
        "know",
        "land",
        "large",
        "last",
        "laugh",
        "learn",
        "left",
        "less",
        "let",
        "letter",
        "life",
        "light",
        "like",
        "line",
        "little",
        "live",
        "long",
        "look",
        "made",
        "make",
        "man",
        "many",
        "may",
        "me",
        "mean",
        "men",
        "money",
        "morning",
        "mother",
        "move",
        "much",
        "must",
        "my",
        "name",
        "near",
        "need",
        "never",
        "new",
        "next",
        "nice",
        "night",
        "no",
        "not",
        "now",
        "number",
        "of",
        "off",
        "old",
        "on",
        "once",
        "one",
        "only",
        "open",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "paper",
        "part",
        "people",
        "place",
        "play",
        "put",
        "rain",
        "read",
        "red",
        "right",
        "room",
        "run",
        "said",
        "same",
        "saw",
        "say",
        "school",
        "sea",
        "see",
        "seem",
        "seven",
        "she",
        "should",
        "show",
        "sick",
        "side",
        "sing",
        "sit",
        "six",
        "sleep",
        "slow",
        "small",
        "snow",
        "so",
        "some",
        "soon",
        "stand",
        "start",
        "stop",
        "sun",
        "take",
        "tell",
        "ten",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "think",
        "this",
        "three",
        "time",
        "to",
        "today",
        "too",
        "top",
        "tree",
        "turn",
        "two",
        "under",
        "up",
        "us",
        "use",
        "very",
        "walk",
        "want",
        "warm",
        "was",
        "water",
        "way",
        "we",
        "week",
        "well",
        "went",
        "were",
        "what",
        "when",
        "where",
        "which",
        "white",
        "who",
        "why",
        "will",
        "with",
        "woman",
        "word",
        "work",
        "world",
        "would",
        "year",
        "yes",
        "yesterday",
        "yet",
        "you",
        "young",
        "your",
    ]
)


def _count_syllables_word(word: str) -> int:
    word = word.lower()
    if not word:
        return 0
    groups = _VOWEL_RE.findall(word)
    n = len(groups)
    if word.endswith("e") and n > 1:
        n -= 1
    return max(n, 1)


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b else default


def extract_features_en(text: str) -> dict[str, float]:
    text = text.strip()
    sentences = [s for s in _EN_SENT_SPLIT.split(text) if s.strip()]
    if not sentences:
        sentences = [text or ""]
    words = _WORD_RE.findall(text)
    if not words:
        words = [""]

    words_l = [w.lower() for w in words]
    chars_total = sum(len(w) for w in words)
    sylls = [_count_syllables_word(w) for w in words]
    sylls_total = sum(sylls)
    n_words = max(len(words), 1)
    n_sents = max(len(sentences), 1)
    n_chars = max(len(text), 1)

    n_long = sum(1 for s in sylls if s >= 3)
    n_vlong = sum(1 for s in sylls if s >= 4)
    n_short = sum(1 for w in words if len(w) <= 3)
    n_unique = len(set(words_l))

    avg_word_len = chars_total / n_words
    avg_sent_len_w = n_words / n_sents
    avg_sent_len_c = sum(len(s) for s in sentences) / n_sents
    avg_syll_word = sylls_total / n_words
    avg_syll_sent = sylls_total / n_sents
    ttr = n_unique / n_words

    root_ttr = n_unique / math.sqrt(n_words) if n_words > 0 else 0.0
    log_ttr = math.log(n_unique + 1) / math.log(n_words + 1) if n_words > 0 else 0.0
    corrected_ttr = n_unique / math.sqrt(2 * n_words) if n_words > 0 else 0.0

    stop_cnt = sum(1 for w in words_l if w in _STOPWORDS_EN)
    simple_cnt = sum(1 for w in words_l if w in _SIMPLE_WORDS_EN)
    stop_ratio = stop_cnt / n_words
    simple_ratio = simple_cnt / n_words
    hard_ratio = n_long / n_words
    vhard_ratio = n_vlong / n_words
    short_ratio = n_short / n_words

    word_lens = [len(w) for w in words]
    mean_wl = sum(word_lens) / n_words
    var_wl = sum((x - mean_wl) ** 2 for x in word_lens) / n_words
    std_wl = math.sqrt(var_wl)

    sent_lens = [len(_WORD_RE.findall(s)) for s in sentences]
    mean_sl = sum(sent_lens) / max(len(sent_lens), 1)
    var_sl = sum((x - mean_sl) ** 2 for x in sent_lens) / max(len(sent_lens), 1)
    std_sl = math.sqrt(var_sl)
    max_sl = max(sent_lens) if sent_lens else 0
    min_sl = min(sent_lens) if sent_lens else 0

    flesch = 206.835 - 1.015 * avg_sent_len_w - 84.6 * avg_syll_word
    fk_grade = 0.39 * avg_sent_len_w + 11.8 * avg_syll_word - 15.59
    smog = 1.043 * math.sqrt(30 * n_long / n_sents) + 3.1291 if n_sents else 0.0
    ari = 4.71 * avg_word_len + 0.5 * avg_sent_len_w - 21.43
    coleman_liau = 0.0588 * (100 * avg_word_len) - 0.296 * (100 / max(avg_sent_len_w, 1e-6)) - 15.8
    gunning_fog = 0.4 * (avg_sent_len_w + 100 * hard_ratio)
    linsear_write = (n_short + 3 * n_long) / n_sents if n_sents else 0.0
    dale_chall = 0.1579 * (100 * (1.0 - simple_ratio)) + 0.0496 * avg_sent_len_w

    n_commas = len(_COMMA_RE_EN.findall(text))
    n_periods = len(re.findall(r"[.!?]", text))
    commas_per_sent = n_commas / n_sents
    punct_ratio = (n_commas + n_periods) / n_chars

    cap_tokens = sum(1 for w in words if w[:1].isupper())
    cap_ratio = cap_tokens / n_words

    return {
        "n_words": float(n_words),
        "n_sents": float(n_sents),
        "n_chars": float(n_chars),
        "avg_word_len": avg_word_len,
        "avg_sent_len_w": avg_sent_len_w,
        "avg_sent_len_c": avg_sent_len_c,
        "avg_syll_word": avg_syll_word,
        "avg_syll_sent": avg_syll_sent,
        "std_word_len": std_wl,
        "std_sent_len": std_sl,
        "max_sent_len": float(max_sl),
        "min_sent_len": float(min_sl),
        "ttr": ttr,
        "root_ttr": root_ttr,
        "log_ttr": log_ttr,
        "corrected_ttr": corrected_ttr,
        "hard_word_ratio": hard_ratio,
        "vhard_word_ratio": vhard_ratio,
        "short_word_ratio": short_ratio,
        "stopword_ratio": stop_ratio,
        "simple_word_ratio": simple_ratio,
        "commas_per_sent": commas_per_sent,
        "punct_ratio": punct_ratio,
        "cap_ratio": cap_ratio,
        "flesch": flesch,
        "fk_grade": fk_grade,
        "smog": smog,
        "ari": ari,
        "coleman_liau": coleman_liau,
        "gunning_fog": gunning_fog,
        "linsear_write": linsear_write,
        "dale_chall": dale_chall,
    }


_ZH_SENT_SPLIT = re.compile(r"[。！？!?\n]+")
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ZH_PUNCT_RE = re.compile(r"[，、；：,;:。！？!?]")
_ZH_COMMA_RE = re.compile(r"[，,、]")

_ZH_COMMON = frozenset("的一是不了在人有我他这为之大来以个中上们到说国和地也子时道出而要于就下得可")


def extract_features_zh(text: str) -> dict[str, float]:
    text = text.strip()
    sentences = [s.strip() for s in _ZH_SENT_SPLIT.split(text) if s.strip()]
    if not sentences:
        sentences = [text or ""]

    chars = _ZH_CHAR_RE.findall(text)
    n_chars = max(len(chars), 1)
    n_sents = max(len(sentences), 1)
    n_unique_chars = len(set(chars))

    n_punct = len(_ZH_PUNCT_RE.findall(text))
    n_commas = len(_ZH_COMMA_RE.findall(text))
    n_common = sum(1 for c in chars if c in _ZH_COMMON)

    bigrams = [a + b for a, b in itertools.pairwise(chars)]
    n_bigrams = max(len(bigrams), 1)
    n_unique_bigrams = len(set(bigrams))
    trigrams = [a + b + c for a, b, c in zip(chars, chars[1:], chars[2:])]
    n_tri = max(len(trigrams), 1)
    n_unique_tri = len(set(trigrams))

    sent_char_lens = [len(_ZH_CHAR_RE.findall(s)) for s in sentences]
    mean_sl = sum(sent_char_lens) / max(len(sent_char_lens), 1)
    var_sl = sum((x - mean_sl) ** 2 for x in sent_char_lens) / max(len(sent_char_lens), 1)
    std_sl = math.sqrt(var_sl)
    max_sl = max(sent_char_lens) if sent_char_lens else 0
    min_sl = min(sent_char_lens) if sent_char_lens else 0

    return {
        "n_chars": float(n_chars),
        "n_sents": float(n_sents),
        "n_unique_chars": float(n_unique_chars),
        "n_punct": float(n_punct),
        "n_commas": float(n_commas),
        "avg_chars_sent": n_chars / n_sents,
        "std_chars_sent": std_sl,
        "max_chars_sent": float(max_sl),
        "min_chars_sent": float(min_sl),
        "avg_punct_sent": n_punct / n_sents,
        "avg_commas_sent": n_commas / n_sents,
        "char_ttr": n_unique_chars / n_chars,
        "bigram_ttr": n_unique_bigrams / n_bigrams,
        "trigram_ttr": n_unique_tri / n_tri,
        "common_char_ratio": n_common / n_chars,
        "long_sent_ratio": sum(1 for x in sent_char_lens if x >= 30) / n_sents,
        "short_sent_ratio": sum(1 for x in sent_char_lens if x <= 10) / n_sents,
        "comma_ratio_among_punct": _safe_div(n_commas, n_punct),
        "zh_readability_1": 0.3 * (n_chars / n_sents) + 100 * (1.0 - n_common / n_chars),
        "zh_readability_2": 0.5 * std_sl + 10 * (1.0 - n_common / n_chars),
    }


def extract_feature_vector(text: str, language: str) -> np.ndarray:
    feats = extract_features_zh(text) if language == "zh" else extract_features_en(text)
    return np.asarray(list(feats.values()), dtype=np.float32)


def extract_matrix(texts: list[str], language: str) -> np.ndarray:
    if not texts:
        raise ValueError("Feature extraction requires at least one passage.")
    return np.stack([extract_feature_vector(t, language) for t in texts], axis=0)
