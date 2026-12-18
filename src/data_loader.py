"""Acquire, inspect, store and verify the WikiText-2 Raw dataset (Phase 1).

Downloads ``Salesforce/wikitext`` (configuration ``wikitext-2-raw-v1``) from
Hugging Face, prints a description of its splits, saves an unmodified copy to
``data/raw/wikitext-2-raw-v1/``, verifies that the local copy reloads exactly,
and writes a provenance record to ``data/metadata/``.

The text is never modified: no cleaning, tokenization, filtering or merging of
splits happens here. Only descriptive statistics are computed.

Run from the project root with ``python -m src.data_loader``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, get_args

import datasets
import huggingface_hub
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPO_ID = "Salesforce/wikitext"
CONFIG_NAME = "wikitext-2-raw-v1"
SOURCE_URL = f"https://huggingface.co/datasets/{REPO_ID}"
TEXT_FEATURE = "text"
EXPECTED_ROWS = {"train": 36718, "validation": 3760, "test": 4358}

CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "huggingface"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / CONFIG_NAME
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / f"{CONFIG_NAME}_metadata.json"

SAMPLE_REPR_WIDTH = 100

IfExists = Literal["error", "reuse", "overwrite"]


class DatasetVerificationError(ValueError):
    """Raised when the dataset or its local copy fails an integrity check."""


def text_column(split: Dataset) -> list[str]:
    """Return the ``text`` column of one split as a list, in original row order."""
    return split.data.column(TEXT_FEATURE).to_pylist()


def fingerprint(texts: list[str]) -> str:
    """Return a SHA-256 fingerprint of a split's rows.

    Each row is hashed as its UTF-8 byte length (8 bytes, big-endian) followed
    by its bytes, so row boundaries, order and empty rows all affect the hash.

    Args:
        texts: The rows of one split, in order.

    Returns:
        The hex digest.
    """
    digest = hashlib.sha256()
    for row in texts:
        encoded = row.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def check_row_counts(dataset: DatasetDict) -> None:
    """Check that the splits and their sizes match ``EXPECTED_ROWS`` exactly.

    Raises:
        DatasetVerificationError: If a split is missing, extra, or has the wrong size.
    """
    actual = {name: split.num_rows for name, split in dataset.items()}
    if actual != EXPECTED_ROWS:
        raise DatasetVerificationError(
            f"Split row counts do not match. Expected {EXPECTED_ROWS}, got {actual}."
        )


def download_wikitext(cache_dir: Path = CACHE_DIR) -> DatasetDict:
    """Download (or load from cache) WikiText-2 Raw and check its row counts.

    Args:
        cache_dir: Hugging Face cache directory. A cached copy is reused.

    Returns:
        The dataset with its original ``train``, ``validation`` and ``test`` splits.
    """
    dataset = load_dataset(REPO_ID, CONFIG_NAME, cache_dir=str(cache_dir))
    check_row_counts(dataset)
    return dataset


def load_raw_splits(path: Path = RAW_DIR) -> DatasetDict:
    """Load the Phase 1 local copy of WikiText-2 Raw, offline, and check its shape.

    Args:
        path: Directory written by :func:`save_dataset`.

    Returns:
        The raw ``train``, ``validation`` and ``test`` splits.

    Raises:
        FileNotFoundError: If the local copy does not exist (run Phase 1 first).
        DatasetVerificationError: If splits, row counts or the ``text`` feature differ.
    """
    if not (path / "dataset_dict.json").is_file():
        raise FileNotFoundError(f"No raw dataset at {path}. Run Phase 1: python -m src.data_loader")
    dataset = load_from_disk(str(path))
    check_row_counts(dataset)
    for name, split in dataset.items():
        feature = split.features.get(TEXT_FEATURE)
        if feature is None or getattr(feature, "dtype", None) != "string":
            raise DatasetVerificationError(f"{name}: expected a string '{TEXT_FEATURE}' column, got {split.features}.")
    return dataset


def compute_stats(dataset: DatasetDict) -> dict[str, dict[str, Any]]:
    """Compute descriptive statistics per split.

    Definitions: a row is *empty* if it is the zero-length string ``""``;
    ``total_characters`` is the sum of ``len(row)`` (Unicode code points) over
    all rows; ``mean_chars_per_non_empty_row`` is ``total_characters`` divided
    by the number of non-empty rows; ``max_row_length`` is the longest ``len(row)``.

    Returns:
        Statistics keyed by split name.
    """
    stats = {}
    for name, split in dataset.items():
        lengths = [len(row) for row in text_column(split)]
        non_empty = sum(1 for length in lengths if length > 0)
        total = sum(lengths)
        stats[name] = {
            "rows": len(lengths),
            "empty_rows": len(lengths) - non_empty,
            "non_empty_rows": non_empty,
            "total_characters": total,
            "mean_chars_per_non_empty_row": round(total / non_empty, 2),
            "max_row_length": max(lengths),
        }
    return stats


def describe_splits(dataset: DatasetDict) -> None:
    """Print the configuration, split names, row counts, columns and dtypes."""
    print(f"Repository: {REPO_ID}  |  configuration: {CONFIG_NAME}")
    for name, split in dataset.items():
        dtypes = {column: feature.dtype for column, feature in split.features.items()}
        print(f"  {name:<10} rows={split.num_rows:>6}  columns={split.column_names}  dtypes={dtypes}")


def show_samples(dataset: DatasetDict, n_samples: int = 5) -> None:
    """Print the first ``n_samples`` rows of each split with ``repr()``.

    Long rows are cut to ``SAMPLE_REPR_WIDTH`` characters for display only.
    """
    for name, split in dataset.items():
        print(f"--- {name}: first {n_samples} rows ---")
        for index, row in enumerate(split.select(range(n_samples))[TEXT_FEATURE]):
            shown = repr(row)
            if len(shown) > SAMPLE_REPR_WIDTH:
                shown = shown[:SAMPLE_REPR_WIDTH] + f"... ({len(row)} chars)"
            print(f"  [{index}] {shown}")


def format_stats(stats: dict[str, dict[str, Any]]) -> str:
    """Format per-split statistics as a plain-text table, one row per split."""
    columns = list(next(iter(stats.values())))
    widths = [max(len(column), *(len(str(values[column])) for values in stats.values())) for column in columns]
    header = f"{'split':<12}" + "  ".join(f"{c:>{w}}" for c, w in zip(columns, widths))
    rows = [f"{name:<12}" + "  ".join(f"{values[c]:>{w}}" for c, w in zip(columns, widths))
            for name, values in stats.items()]
    return "\n".join([header, *rows])


def inspect_dataset(dataset: DatasetDict, n_samples: int = 5) -> dict[str, dict[str, Any]]:
    """Print a description, samples and statistics of every split.

    Args:
        dataset: The dataset to inspect.
        n_samples: Rows to show per split.

    Returns:
        The per-split statistics from :func:`compute_stats`.
    """
    describe_splits(dataset)
    show_samples(dataset, n_samples)
    stats = compute_stats(dataset)
    print(format_stats(stats))
    return stats


def save_dataset(
    dataset: DatasetDict, path: Path = RAW_DIR, if_exists: IfExists = "error"
) -> Path:
    """Save the dataset unmodified with ``save_to_disk``.

    Args:
        dataset: The dataset to save.
        path: Target directory.
        if_exists: What to do if ``path`` already exists: ``"error"`` refuses,
            ``"reuse"`` keeps the existing copy (to be checked by
            :func:`verify_dataset`), ``"overwrite"`` deletes and rewrites it.

    Returns:
        The directory holding the saved dataset.

    Raises:
        FileExistsError: If ``path`` exists and ``if_exists`` is ``"error"``.
    """
    if path.exists():
        if if_exists == "reuse":
            return path
        if if_exists == "error":
            raise FileExistsError(
                f"{path} already exists. Use if_exists='reuse' to verify and keep it, "
                "or if_exists='overwrite' to replace it."
            )
        shutil.rmtree(path)
    dataset.save_to_disk(str(path))
    return path


def verify_dataset(original: DatasetDict, path: Path = RAW_DIR) -> dict[str, bool]:
    """Reload the local copy from ``path`` and check it against the original.

    Checks: all splits present with the expected row counts; ``text`` is still
    a ``string`` feature; every split's ``text`` column equals the original
    exactly (order, empty rows and whitespace included); and every reloaded
    split is backed only by files under ``path``, so it needs neither the
    network nor the Hugging Face cache.

    Returns:
        Each check's name mapped to ``True``.

    Raises:
        DatasetVerificationError: On the first failed check.
    """
    reloaded = load_from_disk(str(path))
    check_row_counts(reloaded)
    for name, split in reloaded.items():
        if split.features[TEXT_FEATURE].dtype != "string":
            raise DatasetVerificationError(
                f"{name}: '{TEXT_FEATURE}' has dtype {split.features[TEXT_FEATURE].dtype}, expected string."
            )
        if text_column(split) != text_column(original[name]):
            raise DatasetVerificationError(f"{name}: reloaded text differs from the original.")
        files = [Path(entry["filename"]).resolve() for entry in split.cache_files]
        if not files or not all(file.is_relative_to(path.resolve()) for file in files):
            raise DatasetVerificationError(f"{name}: reloaded split is not backed by files under {path}.")
    return {
        "splits_present": True,
        "row_counts_match": True,
        "text_feature_is_string": True,
        "text_equal_to_original": True,
        "backed_by_local_files_only": True,
    }


def fetch_card_info(repo_id: str = REPO_ID) -> dict[str, Any]:
    """Read the license, language and current revision from the live dataset card.

    Returns:
        ``license``, ``language`` and ``revision`` (``None`` when unavailable)
        and a ``note`` saying where they came from or why they are missing.
    """
    try:
        info = huggingface_hub.HfApi().dataset_info(repo_id)
    except Exception as error:  # Any network, HTTP or parsing failure means "unavailable".
        return {"license": None, "language": None, "revision": None,
                "note": f"Dataset card could not be read: {type(error).__name__}: {error}"}
    card = info.card_data
    return {
        "license": card.license if card else None,
        "language": card.language if card else None,
        "revision": info.sha,
        "note": f"Read with huggingface_hub.HfApi().dataset_info('{repo_id}') "
                f"(card metadata of {SOURCE_URL}); revision is the repository commit at acquisition time.",
    }


def build_metadata(dataset: DatasetDict, stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build the provenance record from observed values and the live dataset card."""
    card = fetch_card_info()
    return {
        "dataset_name": "WikiText-2 (raw)",
        "repository": REPO_ID,
        "configuration": CONFIG_NAME,
        "revision": card["revision"],
        "source_url": SOURCE_URL,
        "language": card["language"],
        "main_feature": TEXT_FEATURE,
        "feature_type": next(iter(dataset.values())).features[TEXT_FEATURE].dtype,
        "acquisition_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "datasets_library_version": datasets.__version__,
        "huggingface_hub_version": huggingface_hub.__version__,
        "storage_path": RAW_DIR.relative_to(PROJECT_ROOT).as_posix(),
        "license_information": card["license"],
        "license_note": card["note"],
        "fingerprint_method": "SHA-256 over each row as 8-byte big-endian UTF-8 length + UTF-8 bytes",
        "splits": {
            name: {
                "expected_rows": EXPECTED_ROWS[name],
                "actual_rows": values["rows"],
                "empty_rows": values["empty_rows"],
                "non_empty_rows": values["non_empty_rows"],
                "total_characters": values["total_characters"],
                "sha256": fingerprint(text_column(dataset[name])),
            }
            for name, values in stats.items()
        },
    }


def check_fingerprints(dataset: DatasetDict, metadata: dict[str, Any]) -> dict[str, str]:
    """Check that every split's fingerprint equals the one recorded in ``metadata``.

    Returns:
        The verified fingerprint of each split.

    Raises:
        DatasetVerificationError: If any fingerprint differs.
    """
    observed = {name: fingerprint(text_column(split)) for name, split in dataset.items()}
    recorded = {name: values["sha256"] for name, values in metadata["splits"].items()}
    if observed != recorded:
        raise DatasetVerificationError(f"Fingerprints differ. Recorded {recorded}, observed {observed}.")
    return observed


def verify_against_metadata(path: Path = RAW_DIR, metadata_path: Path = METADATA_PATH) -> dict[str, str]:
    """Check the local copy against the recorded metadata, fully offline.

    Reloads ``path`` and compares row counts and SHA-256 fingerprints with
    ``metadata_path``. Needs neither the network nor an in-memory original.

    Returns:
        The verified fingerprint of each split.

    Raises:
        DatasetVerificationError: If a count or fingerprint differs.
    """
    reloaded = load_from_disk(str(path))
    check_row_counts(reloaded)
    return check_fingerprints(reloaded, json.loads(metadata_path.read_text(encoding="utf-8")))


def generate_metadata(
    dataset: DatasetDict,
    stats: dict[str, dict[str, Any]],
    path: Path = METADATA_PATH,
    if_exists: IfExists = "error",
) -> dict[str, Any]:
    """Write the provenance record as JSON, or check and reuse an existing one.

    Args:
        dataset: The downloaded dataset.
        stats: Its statistics from :func:`compute_stats`.
        path: Target JSON file.
        if_exists: ``"error"`` refuses an existing file, ``"reuse"`` keeps it
            after checking that its fingerprints match ``dataset``,
            ``"overwrite"`` replaces it.

    Returns:
        The metadata that is now on disk.

    Raises:
        FileExistsError: If ``path`` exists and ``if_exists`` is ``"error"``.
        DatasetVerificationError: If a reused file does not match ``dataset``.
    """
    if path.exists() and if_exists != "overwrite":
        if if_exists == "error":
            raise FileExistsError(f"{path} already exists. Use if_exists='reuse' or 'overwrite'.")
        existing = json.loads(path.read_text(encoding="utf-8"))
        check_fingerprints(dataset, existing)
        return existing
    metadata = build_metadata(dataset, stats)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def run_phase1(if_exists: IfExists = "error") -> dict[str, Any]:
    """Run Phase 1: download, inspect, save, verify and record provenance.

    Args:
        if_exists: Policy for an existing local copy and metadata file; see
            :func:`save_dataset`.

    Returns:
        A summary with the statistics, verification checks and metadata path.
    """
    dataset = download_wikitext()
    stats = inspect_dataset(dataset)
    saved_path = save_dataset(dataset, if_exists=if_exists)
    checks = verify_dataset(dataset, saved_path)
    metadata = generate_metadata(dataset, stats, if_exists=if_exists)
    return {
        "stats": stats,
        "checks": checks,
        "storage_path": metadata["storage_path"],
        "metadata_path": METADATA_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "license_information": metadata["license_information"],
        "revision": metadata["revision"],
    }


def main() -> None:
    """Command-line entry point: run Phase 1, or only the offline check."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--if-exists", choices=get_args(IfExists), default="error",
                        help="policy when the local copy or metadata already exists")
    parser.add_argument("--verify-offline", action="store_true",
                        help="only check the local copy against the metadata; no download")
    args = parser.parse_args()
    if args.verify_offline:
        result: dict[str, Any] = {"offline_fingerprints_match": verify_against_metadata()}
    else:
        result = run_phase1(if_exists=args.if_exists)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
