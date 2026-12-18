"""Phase 2 orchestration: raw WikiText-2 splits to tokenized sentence datasets.

Loads the Phase 1 raw copy, runs :mod:`src.preprocessing` on every row of each
split independently, and produces one record per sentence. Saves the result to
``data/processed/wikitext-2-processed-v1/``, verifies the reloaded copy, and
writes a metadata record to ``data/metadata/``.

Run from the project root with ``python -m src.pipeline``.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets
import nltk
from datasets import DatasetDict, Features, Sequence, Value, load_from_disk

from src import preprocessing as pp
from src.data_loader import (
    CONFIG_NAME, METADATA_PATH, PROJECT_ROOT, RAW_DIR, REPO_ID, DatasetVerificationError, IfExists,
    check_fingerprints, fingerprint, format_stats, load_raw_splits, save_dataset, text_column,
)

PROCESSED_NAME = "wikitext-2-processed-v1"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / PROCESSED_NAME
PROCESSED_METADATA_PATH = METADATA_PATH.parent / f"{PROCESSED_NAME}_metadata.json"
SENTENCE_ID_FORMAT = "{split}_{source_row_id:06d}_{sentence_index:03d}"

FEATURES = Features({
    "sentence_id": Value("string"),
    "source_row_id": Value("int64"),
    "sentence_index": Value("int64"),
    "sentence_text": Value("string"),
    "tokens": Sequence(Value("string")),
    "token_count": Value("int64"),
})

DECISIONS = [
    "Empty and whitespace-only rows are skipped and counted.",
    "Headings (same number of space-separated '=' on both sides, depth 1-5 observed) are skipped and counted; "
    "rows that only contain or start with '=' are kept.",
    "Typographic quotes, apostrophes and dashes are mapped to ASCII; accented and other Unicode letters are kept.",
    "WikiText markers are rejoined without spaces: '@-@' -> '-', '@,@' -> ',', '@.@' -> '.'.",
    "WikiText's space-separated punctuation and contractions are rejoined before segmentation, because Punkt "
    "split inside markers on the raw spacing.",
    "Sentences are segmented before lowercasing: lowercasing first merged real sentence boundaries.",
    "Tokens are lowercase letter/digit runs with internal apostrophes, or numbers with internal '.' or ','; "
    "punctuation never forms a token and hyphenated words are split.",
    "Each raw row is processed independently; no sentence-boundary tokens are added.",
]


def make_sentence_id(split: str, source_row_id: int, sentence_index: int) -> str:
    """Return the record id, e.g. ``train_000003_001``."""
    return SENTENCE_ID_FORMAT.format(split=split, source_row_id=source_row_id, sentence_index=sentence_index)


def process_split(
    name: str, rows: list[str], split_sentences: pp.SentenceSplitter
) -> tuple[dict[str, list[Any]], dict[str, int], Counter[str]]:
    """Process every row of one split independently.

    Returns:
        Column-oriented records matching ``FEATURES``, the row and sentence
        accounting, and the summed transformation counts.

    Raises:
        DatasetVerificationError: If an accounting invariant does not hold.
    """
    records: dict[str, list[Any]] = {column: [] for column in FEATURES}
    kinds: Counter[str] = Counter()
    transformations: Counter[str] = Counter()
    generated = 0
    for row_id, row in enumerate(rows):
        result = pp.process_row(row, split_sentences)
        kinds[result.kind] += 1
        generated += result.generated
        transformations.update(result.transformations)
        for index, sentence in enumerate(result.sentences):
            records["sentence_id"].append(make_sentence_id(name, row_id, index))
            records["source_row_id"].append(row_id)
            records["sentence_index"].append(index)
            records["sentence_text"].append(sentence.text)
            records["tokens"].append(sentence.tokens)
            records["token_count"].append(len(sentence.tokens))
    accounting = {
        "original_rows": len(rows), "empty_rows": kinds["empty"], "heading_rows": kinds["heading"],
        "content_rows": kinds["content"], "sentences_generated": generated,
        "sentences_discarded": generated - len(records["sentence_id"]),
        "sentences_kept": len(records["sentence_id"]),
    }
    check_accounting(name, accounting)
    return records, accounting, transformations


def check_accounting(name: str, accounting: dict[str, int]) -> None:
    """Assert both accounting invariants for one split.

    Raises:
        DatasetVerificationError: If ``original = empty + heading + content`` or
            ``kept = generated - discarded`` fails.
    """
    a = accounting
    if a["original_rows"] != a["empty_rows"] + a["heading_rows"] + a["content_rows"]:
        raise DatasetVerificationError(f"{name}: row accounting does not add up: {a}")
    if a["sentences_kept"] != a["sentences_generated"] - a["sentences_discarded"]:
        raise DatasetVerificationError(f"{name}: sentence accounting does not add up: {a}")


def build_processed(
    raw: DatasetDict, split_sentences: pp.SentenceSplitter
) -> tuple[DatasetDict, dict[str, dict[str, int]], dict[str, Counter[str]]]:
    """Build the processed DatasetDict, keeping the raw splits separate.

    Returns:
        The processed dataset, accounting per split, and transformations per split.
    """
    processed, accounting, transformations = {}, {}, {}
    for name, split in raw.items():
        records, accounting[name], transformations[name] = process_split(name, text_column(split), split_sentences)
        processed[name] = datasets.Dataset.from_dict(records, features=FEATURES)
    return DatasetDict(processed), accounting, transformations


def split_statistics(dataset: DatasetDict, accounting: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
    """Add token statistics to the accounting of each split.

    ``train_vocabulary_coverage`` is the share of a split's tokens whose type
    also occurs in the train split (1.0 for train itself).
    """
    train_vocabulary = {token for tokens in dataset["train"]["tokens"] for token in tokens}
    stats = {}
    for name, split in dataset.items():
        counts = list(split["token_count"])
        tokens = [token for row in split["tokens"] for token in row]
        stats[name] = {
            **accounting[name],
            "total_tokens": len(tokens),
            "vocabulary_size": len(set(tokens)),
            "mean_tokens_per_sentence": round(statistics.fmean(counts), 2),
            "median_tokens_per_sentence": float(statistics.median(counts)),
            "min_tokens_per_sentence": min(counts),
            "max_tokens_per_sentence": max(counts),
            "train_vocabulary_coverage": round(sum(t in train_vocabulary for t in tokens) / len(tokens), 4),
        }
    return stats


def check_split_records(name: str, records: dict[str, list[Any]], raw_rows: list[str]) -> None:
    """Check ids, ordering and token invariants of one split's records.

    Raises:
        DatasetVerificationError: On the first violated invariant.
    """
    id_pattern = re.compile(rf"{re.escape(name)}_\d{{6}}_\d{{3}}")
    ids = records["sentence_id"]
    if len(set(ids)) != len(ids) or not all(id_pattern.fullmatch(i) for i in ids):
        raise DatasetVerificationError(f"{name}: sentence_id values are not unique or lack the '{name}_' prefix.")
    positions = list(zip(records["source_row_id"], records["sentence_index"]))
    if any(a >= b for a, b in zip(positions, positions[1:])):
        raise DatasetVerificationError(f"{name}: (source_row_id, sentence_index) is not strictly increasing.")
    for sid, (row, index), text, tokens, count in zip(
        ids, positions, records["sentence_text"], records["tokens"], records["token_count"]
    ):
        problems = [
            sid != make_sentence_id(name, row, index) and "id does not match its row/index",
            not (count == len(tokens) >= 1) and "token_count mismatch or no tokens",
            any(t == "" or t != t.lower() for t in tokens) and "empty or non-lowercase token",
            not text and "empty sentence_text",
            (pp.is_empty_row(raw_rows[row]) or pp.is_heading(raw_rows[row])) and "source row is empty or a heading",
        ]
        if any(problems):
            raise DatasetVerificationError(f"{name} {sid}: {[p for p in problems if p]}")


def verify_processed(expected: DatasetDict, raw: DatasetDict, path: Path = PROCESSED_DIR) -> dict[str, bool]:
    """Reload the saved dataset and check it against the in-memory output.

    Raises:
        DatasetVerificationError: On the first failed check.
    """
    reloaded = load_from_disk(str(path))
    if list(reloaded) != list(expected):
        raise DatasetVerificationError(f"Splits differ: expected {list(expected)}, got {list(reloaded)}.")
    for name, split in reloaded.items():
        if split.features != FEATURES:
            raise DatasetVerificationError(f"{name}: features {split.features} differ from {FEATURES}.")
        records = split.to_dict()
        if records != expected[name].to_dict():
            raise DatasetVerificationError(f"{name}: reloaded records differ from the pipeline output.")
        check_split_records(name, records, text_column(raw[name]))
    return {"splits_match": True, "features_match": True, "records_equal_pipeline_output": True,
            "ids_unique_and_prefixed": True, "order_strictly_increasing": True,
            "token_invariants_hold": True, "source_rows_are_content_rows": True}


def build_processed_metadata(
    stats: dict[str, dict[str, Any]], transformations: dict[str, Counter[str]],
    raw_fingerprints: dict[str, str], punkt_resource: str,
) -> dict[str, Any]:
    """Assemble the Phase 2 metadata record from computed values."""
    phase1 = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.is_file() else {}
    return {
        "repository": REPO_ID,
        "configuration": CONFIG_NAME,
        "input_path": RAW_DIR.relative_to(PROJECT_ROOT).as_posix(),
        "output_path": PROCESSED_DIR.relative_to(PROJECT_ROOT).as_posix(),
        "acquisition_date_utc": phase1.get("acquisition_date_utc"),
        "acquisition_date_note": None if phase1 else f"{METADATA_PATH.name} not found",
        "processing_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "nltk_version": nltk.__version__,
        "datasets_library_version": datasets.__version__,
        "preprocessing_version": pp.PREPROCESSING_VERSION,
        "sentence_tokenizer": f"NLTK Punkt ({pp.PUNKT_LANGUAGE}), resource '{punkt_resource}'",
        "tokenization_regex": pp.TOKEN_PATTERN,
        "unicode_normalization": pp.UNICODE_FORM,
        "lowercase_policy": "sentence_text and tokens lowercased after sentence segmentation",
        "punctuation_policy": "kept in sentence_text; never a standalone token; apostrophes inside words kept",
        "typographic_map": pp.TYPOGRAPHIC_MAP,
        "transformations_applied": {name: dict(sorted(counts.items())) for name, counts in transformations.items()},
        "sentence_id_format": SENTENCE_ID_FORMAT,
        "raw_text_sha256": raw_fingerprints,
        "decisions": DECISIONS,
        "splits": stats,
    }


def raw_fingerprints(raw: DatasetDict) -> dict[str, str]:
    """Return the SHA-256 fingerprint of each raw split's text (Phase 1 method)."""
    return {name: fingerprint(text_column(split)) for name, split in raw.items()}


def write_processed_metadata(
    stats: dict[str, dict[str, Any]], transformations: dict[str, Counter[str]],
    raw_text_sha256: dict[str, str], path: Path = PROCESSED_METADATA_PATH, if_exists: IfExists = "error",
) -> dict[str, Any]:
    """Write the Phase 2 metadata JSON, or check and reuse an existing file.

    Args:
        stats: Output of :func:`split_statistics`.
        transformations: Transformation counts per split.
        raw_text_sha256: Output of :func:`raw_fingerprints`.
        path: Target JSON file.
        if_exists: ``"error"`` refuses an existing file; ``"reuse"`` keeps it
            if its statistics and raw fingerprints equal the given ones;
            ``"overwrite"`` replaces it.

    Returns:
        The metadata now on disk.

    Raises:
        FileExistsError: If ``path`` exists and ``if_exists`` is ``"error"``.
        DatasetVerificationError: If a reused file does not match.
    """
    if path.exists() and if_exists != "overwrite":
        if if_exists == "error":
            raise FileExistsError(f"{path} already exists. Use if_exists='reuse' or 'overwrite'.")
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing["splits"] != stats or existing["raw_text_sha256"] != raw_text_sha256:
            raise DatasetVerificationError(f"{path} does not match the current output; regenerate it.")
        return existing
    metadata = build_processed_metadata(stats, transformations, raw_text_sha256, pp.ensure_punkt())
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def run_phase2(overwrite: bool = False) -> dict[str, Any]:
    """Run Phase 2 end to end and return a summary.

    Processes the raw splits twice to prove determinism, saves and verifies
    the result, checks that the raw data is unchanged, and writes metadata.

    Raises:
        FileExistsError: If an output exists and ``overwrite`` is False.
        DatasetVerificationError: If any check fails.
    """
    for output in (PROCESSED_DIR, PROCESSED_METADATA_PATH):
        if output.exists() and not overwrite:
            raise FileExistsError(f"{output} already exists. Re-run with overwrite=True (--overwrite) to replace it.")
    policy: IfExists = "overwrite" if overwrite else "error"
    raw = load_raw_splits()
    raw_before = raw_fingerprints(raw)
    if METADATA_PATH.is_file():
        check_fingerprints(raw, json.loads(METADATA_PATH.read_text(encoding="utf-8")))
    split_sentences = pp.load_sentence_splitter()
    processed, accounting, transformations = build_processed(raw, split_sentences)
    second_run = build_processed(raw, split_sentences)[0]
    if any(processed[name].to_dict() != second_run[name].to_dict() for name in processed):
        raise DatasetVerificationError("Two preprocessing runs produced different output.")
    save_dataset(processed, PROCESSED_DIR, if_exists=policy)
    checks = verify_processed(processed, raw)
    raw_after = raw_fingerprints(load_raw_splits())
    if raw_after != raw_before:
        raise DatasetVerificationError(f"Raw data changed: before {raw_before}, after {raw_after}.")
    stats = split_statistics(processed, accounting)
    metadata = write_processed_metadata(stats, transformations, raw_before, if_exists=policy)
    return {"stats": stats, "checks": {**checks, "two_runs_identical": True, "raw_unchanged": True},
            "output_path": metadata["output_path"],
            "metadata_path": PROCESSED_METADATA_PATH.relative_to(PROJECT_ROOT).as_posix()}


def main() -> None:
    """Command-line entry point: run Phase 2 and print the statistics and checks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true", help="replace existing processed outputs")
    summary = run_phase2(overwrite=parser.parse_args().overwrite)
    print(format_stats(summary.pop("stats")))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
