"""Display helpers for the preprocessing notebook (read-only).

These functions only select and print data for inspection. They never change
the raw or processed datasets.
"""

from __future__ import annotations

import random
import re
from typing import Any

from datasets import Dataset

from src import preprocessing as pp

DISPLAY_WIDTH = 110

PROBES = {
    **{f"marker @{m}@": re.compile(re.escape(f"@{m}@")) for m in pp.MARKER_SYMBOLS},
    "detached ' .'": re.compile(r" \.(?=\s|$)"),
    "detached ' ,'": re.compile(r" ,"),
    "detached contraction (' 's', ' 't', ...)": re.compile(rf"\w '(?:{pp.CONTRACTION_SUFFIXES})\b"),
    "spaced curly apostrophe (' ’ ')": re.compile(r"\w ’ \w"),
    "bracket with inner spaces ('( ' / ' )')": re.compile(r"\( | \)"),
    "typographic character": re.compile("[" + "".join(pp.TYPOGRAPHIC_MAP) + "]"),
}

PUNCTUATION_RE = re.compile(r"[;:\"()]")
INNER_APOSTROPHE_RE = re.compile(r"\w'\w")
DIGIT_RE = re.compile(r"\d")
ABBREVIATION_RE = re.compile(r"\b(?:[a-z]\.){2,}|\b(?:dr|mr|mrs|st|no|jr|vs|lt|gen|col)\.")

REVIEW_CATEGORIES = {
    "punctuation": lambda text, raw: bool(PUNCTUATION_RE.search(text)),
    "contraction": lambda text, raw: bool(INNER_APOSTROPHE_RE.search(text)),
    "number": lambda text, raw: bool(DIGIT_RE.search(text)),
    "abbreviation": lambda text, raw: bool(ABBREVIATION_RE.search(text)),
    "former marker": lambda text, raw: "@" in raw,
}


def clip(text: str, width: int = DISPLAY_WIDTH) -> str:
    """Shorten text for display only."""
    return text if len(text) <= width else text[: width - 3] + "..."


def probe_corpus(rows: list[str]) -> dict[str, int]:
    """Count rows by kind and occurrences of each discovery pattern."""
    counts = {
        "rows": len(rows),
        "empty rows": sum(pp.is_empty_row(r) for r in rows),
        "heading rows": sum(pp.is_heading(r) for r in rows),
        "rows starting with '=' that are not headings":
            sum(r.strip().startswith("=") and not pp.is_heading(r) for r in rows),
        "content rows containing '='": sum("=" in r and not pp.is_heading(r) for r in rows),
    }
    text = "".join(rows)
    counts.update({label: len(pattern.findall(text)) for label, pattern in PROBES.items()})
    return counts


def show_counts(counts: dict[str, Any]) -> None:
    """Print a label -> value mapping as an aligned list."""
    width = max(map(len, counts))
    for label, value in counts.items():
        print(f"  {label:<{width}}  {value:>10}")


def show_normalization(rows: list[str], row_ids: list[int]) -> None:
    """Print selected raw rows before and after :func:`preprocessing.normalize_row`."""
    for row_id in row_ids:
        print(f"[row {row_id}]\n  raw:        {clip(repr(rows[row_id]))}\n  normalized: {clip(pp.normalize_row(rows[row_id])[0])}")


def show_pipeline(rows: list[str], row_ids: list[int], split_sentences: pp.SentenceSplitter) -> None:
    """Print selected rows with their kind, sentences and tokens."""
    for row_id in row_ids:
        result = pp.process_row(rows[row_id], split_sentences)
        print(f"[row {row_id}] {result.kind}: {clip(repr(rows[row_id]), 80)}")
        for index, sentence in enumerate(result.sentences):
            print(f"  sentence {index}: {clip(sentence.text, 90)}\n  tokens:     {clip(str(sentence.tokens), 90)}")


def find_rows(rows: list[str], pattern: str, limit: int = 3) -> list[int]:
    """Return the ids of the first ``limit`` rows matching a regex (for examples)."""
    compiled = re.compile(pattern)
    return [i for i, row in enumerate(rows) if compiled.search(row)][:limit]


def review_sample(split: Dataset, raw_rows: list[str], seed: int, per_category: int = 4) -> list[dict[str, Any]]:
    """Pick a seeded sample of processed sentences for manual review.

    Draws ``per_category`` sentences for each of ``REVIEW_CATEGORIES`` plus the
    same number at random, without repeats.

    Returns:
        Records with their category, sentence id, raw row, text and tokens.
    """
    rng = random.Random(seed)
    order = list(range(split.num_rows))
    rng.shuffle(order)
    picked: list[dict[str, Any]] = []
    used: set[int] = set()
    for category, test in [*REVIEW_CATEGORIES.items(), ("random", lambda text, raw: True)]:
        matches = 0
        for i in order:
            record = split[i]
            raw = raw_rows[record["source_row_id"]]
            if i in used or not test(record["sentence_text"], raw):
                continue
            used.add(i)
            picked.append({"category": category, **record, "raw_row": raw})
            matches += 1
            if matches == per_category:
                break
    return picked


def show_review(records: list[dict[str, Any]]) -> None:
    """Print review records compactly: category, id, text and tokens."""
    for r in records:
        print(f"{r['category']:<13} {r['sentence_id']}\n  text:   {clip(r['sentence_text'])}\n  tokens: {clip(str(r['tokens']))}")


def show_stats(stats: dict[str, dict[str, Any]]) -> None:
    """Print per-split statistics transposed: one metric per line, one column per split."""
    names = list(stats)
    metrics = list(next(iter(stats.values())))
    width = max(map(len, metrics))
    print(f"{'metric':<{width}}  " + "  ".join(f"{n:>12}" for n in names))
    for metric in metrics:
        print(f"{metric:<{width}}  " + "  ".join(f"{stats[n][metric]:>12}" for n in names))
