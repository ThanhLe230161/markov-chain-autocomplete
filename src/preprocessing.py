"""Text cleaning, sentence segmentation and tokenization for WikiText-2 (Phase 2).

Pure, stateless functions applied to one raw row at a time:

1. Skip empty rows and section headings (``= Title =``, ``= = Section = =``, ...).
2. Normalize the row: Unicode NFC, typographic characters to ASCII
   equivalents, WikiText ``@-@`` / ``@,@`` / ``@.@`` markers, and
   detokenization of WikiText's space-separated punctuation and contractions.
3. Split the row into sentences with NLTK Punkt (English).
4. Lowercase each sentence and split it into word tokens.

No printing and no file I/O, except that :func:`ensure_punkt` may download the
Punkt model once and :func:`load_sentence_splitter` reads it from disk.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import nltk

PREPROCESSING_VERSION = "1.0.0"
UNICODE_FORM = "NFC"
PUNKT_LANGUAGE = "english"
EXTRA_ABBREVIATIONS = frozenset({"no", "nos", "vs", "op", "vol", "pp"})

TYPOGRAPHIC_MAP = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "´": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-",
    "−": "-",
}
TYPOGRAPHIC_TABLE = str.maketrans(TYPOGRAPHIC_MAP)
MARKER_SYMBOLS = ("-", ",", ".")
CONTRACTION_SUFFIXES = "s|t|re|ve|ll|d|m"

HEADING_RE = re.compile(r"^ *((?:= )+)(?!=)\S.*?((?: =)+) *$")
MARKER_RE = re.compile(r" ?@([-,.])@ ?")
SPACE_BEFORE_CLOSING_RE = re.compile(r" +(?=[.,;:!?%)\]}])")
SPACE_AFTER_OPENING_RE = re.compile(r"(?<=[(\[{$£€¥]) +")
CONTRACTION_RE = re.compile(r"(?<=\w) '(?=\w)")
SPACED_APOSTROPHE_RE = re.compile(rf"(?<=\w) ' (?=(?:{CONTRACTION_SUFFIXES})\b)")
QUOTED_SPAN_RE = re.compile(r'" (.*?) "')
WHITESPACE_RE = re.compile(r"\s+")

TOKEN_PATTERN = r"\d+(?:[.,]\d+)+|[^\W_]+(?:'[^\W_]+)*"
TOKEN_RE = re.compile(TOKEN_PATTERN)

SentenceSplitter = Callable[[str], list[str]]


class PunktUnavailableError(RuntimeError):
    """Raised when the NLTK Punkt model is missing and cannot be downloaded."""


@dataclass(frozen=True)
class Sentence:
    """One processed sentence: lowercase text and its word tokens."""

    text: str
    tokens: list[str]


@dataclass(frozen=True)
class RowResult:
    """The outcome of processing one raw row.

    Attributes:
        kind: ``"empty"``, ``"heading"`` or ``"content"``.
        sentences: Kept sentences, in order (content rows only).
        generated: Sentences produced by Punkt before discarding.
        transformations: How often each normalization rule fired.
    """

    kind: str
    sentences: list[Sentence] = field(default_factory=list)
    generated: int = 0
    transformations: Counter[str] = field(default_factory=Counter)


def ensure_punkt(download_dir: Path | None = None) -> str:
    """Make sure the Punkt model is installed, downloading it only if missing.

    Uses ``punkt_tab`` (NLTK >= 3.8.2) or ``punkt`` on older NLTK versions.

    Args:
        download_dir: Where to download to; ``None`` uses NLTK's default.

    Returns:
        The name of the Punkt resource in use.

    Raises:
        PunktUnavailableError: If the model is missing and the download fails.
    """
    modern = hasattr(nltk.tokenize, "PunktTokenizer")
    resource = "punkt_tab" if modern else "punkt"
    path = f"tokenizers/punkt_tab/{PUNKT_LANGUAGE}/" if modern else f"tokenizers/punkt/{PUNKT_LANGUAGE}.pickle"
    try:
        nltk.data.find(path)
        return resource
    except LookupError:
        pass
    try:
        nltk.download(resource, download_dir=str(download_dir) if download_dir else None,
                      quiet=True, raise_on_error=True)
        nltk.data.find(path)
    except (LookupError, ValueError, OSError) as error:
        raise PunktUnavailableError(
            f"NLTK resource '{resource}' is missing and could not be downloaded ({error}). "
            f"Fix: run  python -c \"import nltk; nltk.download('{resource}')\"  with network access."
        ) from error
    return resource


def load_sentence_splitter() -> SentenceSplitter:
    """Load the English Punkt model once and return its sentence-splitting function.

    ``EXTRA_ABBREVIATIONS`` are added to the model's abbreviation list: in
    WikiText ``No. 5``, ``Op. 27``, ``Vol. 2`` and ``pp. 10`` were otherwise
    split into two sentences after the period. NLTK has no public API for
    this, so the loaded model's ``_params.abbrev_types`` set is extended.
    """
    ensure_punkt()
    if hasattr(nltk.tokenize, "PunktTokenizer"):
        tokenizer = nltk.tokenize.PunktTokenizer(PUNKT_LANGUAGE)
    else:
        tokenizer = nltk.data.load(f"tokenizers/punkt/{PUNKT_LANGUAGE}.pickle")
    tokenizer._params.abbrev_types.update(EXTRA_ABBREVIATIONS)
    return tokenizer.tokenize


def is_empty_row(row: str) -> bool:
    """Return True if the row has no visible characters."""
    return not row.strip()


def is_heading(row: str) -> bool:
    """Return True for WikiText headings such as ``' = = Plot = = \\n'``.

    A heading opens and closes with the same number of space-separated ``=``
    and has a title in between. Rows that merely contain or start with ``=``
    are not headings.
    """
    match = HEADING_RE.match(row.rstrip("\n"))
    return bool(match) and match.group(1).count("=") == match.group(2).count("=")


def normalize_row(row: str) -> tuple[str, Counter[str]]:
    """Normalize one content row and count which rules changed it.

    Steps, in order: Unicode NFC; typographic quotes, apostrophes and dashes to
    ``'``, ``"`` and ``-``; WikiText markers (``1 @,@ 000`` -> ``1,000``,
    ``well @-@ known`` -> ``well-known``); detokenization (rejoin contractions,
    remove spaces before closing and after opening punctuation, tighten
    quotes when they pair up within the row); whitespace collapsing.

    Returns:
        The normalized text and a counter of applied transformations.
    """
    counts: Counter[str] = Counter()
    text = unicodedata.normalize(UNICODE_FORM, row)
    counts["unicode_nfc_changed"] += text != row
    counts["typographic_characters_mapped"] += sum(text.count(char) for char in TYPOGRAPHIC_MAP)
    text = text.translate(TYPOGRAPHIC_TABLE)
    for marker in MARKER_SYMBOLS:
        counts[f"marker_@{marker}@_replaced"] += text.count(f"@{marker}@")
    text = MARKER_RE.sub(r"\1", text)
    text, counts["spaced_apostrophes_rejoined"] = SPACED_APOSTROPHE_RE.subn("'", text)
    text, counts["contractions_rejoined"] = CONTRACTION_RE.subn("'", text)
    text, counts["spaces_before_closing_punctuation_removed"] = SPACE_BEFORE_CLOSING_RE.subn("", text)
    text, counts["spaces_after_opening_symbol_removed"] = SPACE_AFTER_OPENING_RE.subn("", text)
    if text.count('"') % 2 == 0:
        text, counts["quote_pairs_tightened"] = QUOTED_SPAN_RE.subn(r'"\1"', text)
    return WHITESPACE_RE.sub(" ", text).strip(), counts


def tokenize(sentence: str) -> list[str]:
    """Lowercase a sentence and return its word tokens.

    Tokens are runs of Unicode letters and digits, optionally joined by
    internal apostrophes (``don't``) or, for numbers, by internal ``.`` or
    ``,`` (``1,000``, ``3.5``). Punctuation never forms a token, and hyphens
    split words (``well-known`` -> ``well``, ``known``).
    """
    return TOKEN_RE.findall(finalize_sentence(sentence))


def finalize_sentence(sentence: str) -> str:
    """Return the sentence lowercased, NFC-normalized and stripped."""
    return unicodedata.normalize(UNICODE_FORM, sentence.lower()).strip()


def process_row(row: str, split_sentences: SentenceSplitter) -> RowResult:
    """Classify, normalize, segment and tokenize one raw row.

    Args:
        row: One raw WikiText row, unmodified.
        split_sentences: A Punkt sentence splitter from :func:`load_sentence_splitter`.

    Returns:
        The row's kind and, for content rows, its kept sentences, the number
        Punkt generated, and the transformation counts. Sentences that are
        empty or yield no tokens are dropped (``generated - len(sentences)``).
    """
    if is_empty_row(row):
        return RowResult("empty")
    if is_heading(row):
        return RowResult("heading")
    text, counts = normalize_row(row)
    raw_sentences = split_sentences(text)
    kept = []
    for raw_sentence in raw_sentences:
        final = finalize_sentence(raw_sentence)
        tokens = TOKEN_RE.findall(final)
        if tokens:
            kept.append(Sentence(final, tokens))
    return RowResult("content", kept, len(raw_sentences), counts)
