"""Train, independently audit, and publish the Phase 3 artifacts."""

from collections import Counter
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from datasets import Dataset, DatasetDict, load_from_disk

from src import markov as m
from src.data_loader import METADATA_PATH, PROJECT_ROOT, RAW_DIR, fingerprint, text_column
from src.pipeline import FEATURES, PROCESSED_DIR, PROCESSED_METADATA_PATH

FORMAT_VERSION = 1
MODEL_PATH = Path("models/wikitext-2-markov-v1")
STATS_PATH = Path("results/metrics/markov_training_statistics.json")
FINGERPRINT_DEFINITION = ("SHA-256 over [sentence_id,tokens] in dataset order, each encoded "
                          "as UTF-8 JSON with ensure_ascii=False, separators=(',',':'), then LF.")
SEED = 310
TOY = (("i", "like", "machine", "learning"), ("i", "like", "natural", "language"),
       ("i", "like", "machine", "translation"), ("you", "like", "natural", "language"))


def require_equal(label: str, expected: object, actual: object) -> None:
    """Stop the run on a failed integrity comparison."""
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


@contextmanager
def timed(durations: dict, name: str) -> Generator[None, None, None]:
    """Measure elapsed seconds for one run stage."""
    start = perf_counter()
    yield
    durations[name] = perf_counter() - start
    if durations[name] > 600:
        raise TimeoutError(f"{name} exceeded ten minutes")


def batches(train: Dataset, columns: list[str]) -> Iterator[dict]:
    """Stream selected train columns without materializing the full dataset."""
    return train.select_columns(columns).iter(batch_size=1024)


def sentences(train: Dataset) -> Iterator[list[str]]:
    """Yield independent training sentences in dataset order."""
    for batch in batches(train, ["tokens"]):
        yield from batch["tokens"]


def audit_train(data: DatasetDict, phase2: dict, limit: int | None) -> tuple:
    """Verify every train record and the Phase 2 totals before selecting a prefix."""
    require_equal("splits", {"train", "test", "validation"}, set(data))
    for name, split in data.items():
        require_equal(f"{name} schema", FEATURES, split.features)
        require_equal(f"{name} sentences", phase2["splits"][name]["sentences_kept"], split.num_rows)
    train = data["train"]
    if limit is not None and not 1 <= limit <= train.num_rows:
        raise ValueError("Training limit must be within the train split")
    full = Counter()
    digest = hashlib.sha256()
    n = 0
    columns = ["sentence_id", "tokens", "token_count"]
    for batch in batches(train, columns):
        for sid, words, length in zip(*(batch[c] for c in columns), strict=True):
            if not isinstance(words, list) or not words or not all(isinstance(w, str) and w for w in words):
                raise ValueError(f"Invalid train tokens at {sid}")
            require_equal(f"{sid} token count", length, len(words))
            full.update(words)
            if limit is None or n < limit:
                digest.update(m.canonical_line([sid, words]))
            n += 1
    stats = phase2["splits"]["train"]
    for key, actual in zip(("sentences_kept", "total_tokens", "vocabulary_size"), (n, full.total(), len(full))):
        require_equal(f"train {key}", stats[key], actual)
    if limit is not None:
        train = train.select(range(limit))
        full = m.build_vocabulary(sentences(train))
    return train, full, digest.hexdigest()


def vocabulary_statistics(vocab: Counter) -> dict:
    """Describe vocabulary types and token mass below each frequency threshold."""
    total = vocab.total()
    stats = dict(total_tokens=total, unique_words=len(vocab),
                 top_words=[list(pair) for pair in m.ordered_counts(vocab)[:20]])
    for name, threshold in (("hapax", 2), ("below_five", 5)):
        rare = [n for n in vocab.values() if n < threshold]
        stats[name] = dict(words=len(rare), token_share=sum(rare)/total)
    return stats


def write_json(path: Path, value: dict) -> None:
    """Atomically write a UTF-8 JSON artifact."""
    with m.atomic_file(path) as out:
        out.write(m.canonical_line(value))


def check_reload(model: m.MarkovModel, path: Path) -> int:
    """Compare complete counts and all low-order or sampled higher-order MLEs."""
    restored = m.load_model(path)
    if model != restored:
        raise ValueError(f"Reloaded counts differ in {path}")
    contexts = list(model)
    if model.order > 1:
        contexts = random.Random(SEED).sample(contexts, min(1000, len(contexts)))
    for context in contexts:
        require_equal("Reload probability", m.get_transition_probabilities(model, context),
                      m.get_transition_probabilities(restored, context))
    return len(contexts)


def fresh_probability(folder: Path, orders: int, word: str) -> float:
    """Load each artifact in a fresh interpreter and query the unigram model."""
    code = """from pathlib import Path
import sys
from src.markov import load_model, get_transition_probabilities
for k in range(int(sys.argv[2])):
    model = load_model(Path(sys.argv[1]) / f'order_{k}.jsonl.gz')
    if k == 0:
        print(get_transition_probabilities(model, ())[sys.argv[3]])
    del model
"""
    result = subprocess.run([sys.executable, "-c", code, str(folder), str(orders), word],
                            cwd=PROJECT_ROOT, capture_output=True, text=True, check=True, timeout=600)
    return float(result.stdout)


def train_and_check(train: Dataset, vocab: Counter, folder: Path, max_order: int,
                    timings: dict, reference: Path | None = None) -> tuple:
    """Train one independent replicate and verify its persisted representation."""
    with timed(timings, "training"):
        models = m.train_markov_models(sentences(train), max_order)
    lengths = itertools.chain.from_iterable(b["token_count"] for b in batches(train, ["token_count"]))
    expected = m.expected_transition_counts(lengths, max_order)
    stats, files, checked = {}, {}, {}
    with timed(timings, "validation"):
        for model, target in zip(models, expected, strict=True):
            observed = m.validate_model(model, vocab, target)
            entry = m.calculate_model_statistics(model)
            entry["integrity"] = dict(expected=target, observed=observed)
            stats[str(model.order)] = entry
    with timed(timings, "serialization"):
        for model in models:
            k = str(model.order)
            files[k] = m.save_model(model, folder / f"order_{k}.jsonl.gz")
            stats[k]["serialized_bytes"] = {key: files[k][key] for key in ("compressed", "uncompressed")}
    with timed(timings, "reload"):
        for model in models:
            path = folder / files[str(model.order)]["path"]
            checked[str(model.order)] = check_reload(model, path)
            if reference and model != m.load_model(reference / path.name):
                raise ValueError(f"Replicate counts differ for order {model.order}")
    word = min(vocab)
    probability = m.get_transition_probabilities(models[0], ())[word]
    return (dict(sentences=train.num_rows, vocabulary=vocabulary_statistics(vocab), orders=stats),
            files, dict(probability_contexts=checked, word=word, probability=probability))


def resolve_path(path: Path) -> Path:
    """Resolve project-relative paths independently of the caller's directory."""
    return (PROJECT_ROOT / path).resolve()


def reuse_run(root: Path, digest: str, max_order: int) -> dict:
    """Check identity and persisted outputs before taking the idempotent path."""
    dest = root / MODEL_PATH
    meta = json.loads((dest / "metadata.json").read_text())
    require_equal("training_fingerprint", digest, meta["training_fingerprint"])
    require_equal("format_version", FORMAT_VERSION, meta["format_version"])
    require_equal("orders_trained", list(range(max_order + 1)), meta["orders_trained"])
    for file in meta["model_files"].values():
        with (dest / file["path"]).open("rb") as stream:
            require_equal(file["path"], file["gzip_sha256"],
                          hashlib.file_digest(stream, "sha256").hexdigest())
    with (dest / "vocabulary.json").open("rb") as stream:
        require_equal("vocabulary.json", meta["vocabulary_sha256"],
                      hashlib.file_digest(stream, "sha256").hexdigest())
    report = json.loads((root / STATS_PATH).read_text())
    require_equal("statistics run", meta["run"], report["run"])
    require_equal("statistics orders", meta["per_order"], report["deterministic"]["orders"])
    print("already up to date")
    return meta


def verify_replicate(train: Dataset, stage: Path, max_order: int, stats: dict,
                     files: dict, checks: dict, durations: dict) -> dict:
    """Independently rebuild the vocabulary and models, then check portability."""
    rerun = {}
    with timed(rerun, "vocabulary"):
        vocab = m.build_vocabulary(sentences(train))
    repeat, second_files, _ = train_and_check(
        train, vocab, stage / "repeat", max_order, rerun, stage)
    require_equal("replicate statistics", stats, repeat)
    require_equal("replicate sizes and checksums", files, second_files)
    with timed(durations, "fresh_reload"):
        checks["fresh_probability"] = fresh_probability(stage, max_order + 1, checks["word"])
    require_equal("fresh probability", checks["probability"], checks["fresh_probability"])
    return dict(utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                platform=platform.platform(), seconds=durations, replicate_seconds=rerun,
                peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                peak_rss_unit="bytes" if sys.platform == "darwin" else "KiB")


def publish_run(root: Path, stage: Path, vocab: Counter, stats: dict, meta: dict) -> None:
    """Publish complete files with the verified metadata as the final write."""
    dest = root / MODEL_PATH
    write_json(stage / "vocabulary.json", dict(
        vocabulary_size=len(vocab), total_tokens=vocab.total(),
        ordering="count desc, word asc", words=m.ordered_counts(vocab)))
    with (stage / "vocabulary.json").open("rb") as stream:
        meta["vocabulary_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(stage / "metadata.json", meta)
    dest.mkdir(exist_ok=True)
    for file in meta["model_files"].values():
        os.replace(stage / file["path"], dest / file["path"])
    os.replace(stage / "vocabulary.json", dest / "vocabulary.json")
    write_json(root / STATS_PATH, dict(deterministic=stats, run=meta["run"]))
    os.replace(stage / "metadata.json", dest / "metadata.json")


def run_phase3(overwrite: bool = False, output_dir: Path | None = None,
               input_dir: Path = PROCESSED_DIR, metadata_path: Path = PROCESSED_METADATA_PATH,
               max_order: int = m.DEFAULT_ORDER, training_limit: int | None = None) -> dict:
    """Verify input, run two independent fits, then publish verified artifacts.

    Args:
        overwrite: Explicitly replace an existing Phase 3 run.
        output_dir: Root for models/ and results/, defaulting to PROJECT_ROOT.
        input_dir: Processed DatasetDict directory.
        metadata_path: Corresponding Phase 2 metadata.
        max_order: Largest context length.
        training_limit: Optional prefix length after full train validation.
    """
    root, source = resolve_path(output_dir or PROJECT_ROOT), resolve_path(input_dir)
    dest = root / MODEL_PATH
    phase2 = json.loads(resolve_path(metadata_path).read_text())
    durations = {}
    with timed(durations, "vocabulary_and_input_audit"):
        train, vocab, digest = audit_train(load_from_disk(str(source)), phase2, training_limit)
    if dest.exists() and not overwrite:
        return reuse_run(root, digest, max_order)
    raw_status = "unverified"
    if source == PROCESSED_DIR:
        raw_hash = fingerprint(text_column(load_from_disk(str(RAW_DIR / "train"))))
        require_equal("raw train SHA-256", phase2["raw_text_sha256"]["train"], raw_hash)
        phase1 = json.loads(METADATA_PATH.read_text())
        require_equal("Phase 1 raw train SHA-256", phase1["splits"]["train"]["sha256"], raw_hash)
        raw_status = raw_hash
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        stats, files, checks = train_and_check(train, vocab, stage, max_order, durations)
        run = verify_replicate(train, stage, max_order, stats, files, checks, durations)
        meta = create_metadata(source, phase2, digest, stats, files, run, checks, raw_status)
        publish_run(root, stage, vocab, stats, meta)
    print(f"Verified {max_order + 1} models in {dest}")
    return meta


def create_metadata(source: Path, phase2: dict, digest: str, stats: dict, files: dict,
                    run: dict, checks: dict, raw_status: str) -> dict:
    """Describe input provenance, methodology and measured verification evidence."""
    return dict(model_family="Markov language model", format_version=FORMAT_VERSION,
                repository=phase2["repository"], configuration=phase2["configuration"],
                processed_path=os.path.relpath(source, PROJECT_ROOT),
                preprocessing_version=phase2["preprocessing_version"], split="train",
                training_sentences=stats["sentences"], training_tokens=stats["vocabulary"]["total_tokens"],
                vocabulary_size=stats["vocabulary"]["unique_words"], orders_trained=list(map(int, files)),
                training_fingerprint=digest, fingerprint_definition=FINGERPRINT_DEFINITION,
                methodology=dict(max_order=len(files)-1, estimation="MLE", smoothing="none",
                                 backoff="none", vocabulary_source="train only", sentence_boundaries_preserved=True,
                                 bos_eos=False, unknown_word_policy="none", validation_test_used=False),
                run=run, model_files=files, per_order=stats["orders"], verification=checks,
                independent_runs_equal=True, raw_train_sha256=raw_status,
                processed_content_against_phase2="unverified: no processed content checksum in Phase 2",
                held_out_content="unverified: split isolation")


def read_artifacts(root: Path = PROJECT_ROOT) -> tuple:
    """Read the vocabulary, statistics and models for notebook displays."""
    folder = resolve_path(root) / MODEL_PATH
    stats = json.loads((resolve_path(root)/STATS_PATH).read_text())
    words = json.loads((folder/"vocabulary.json").read_text())["words"]
    models = [m.load_model(folder/f"order_{k}.jsonl.gz") for k in stats["deterministic"]["orders"]]
    return Counter(dict(words)), stats, models


def notebook_table(orders: dict, integrity: bool = False) -> str:
    """Format a compact Markdown table from the audited per-order measurements."""
    columns = ("expected", "observed") if integrity else (
        "contexts", "unique_transitions", "total_transitions", "mean_successors_per_context",
        "max_successors_per_context", "contexts_with_single_successor", "contexts_observed_once")
    rows = [["Order", *(key.replace("_", " ") for key in columns)], ["---"]*(len(columns)+1)]
    for k, stats in orders.items():
        data = stats["integrity"] if integrity else stats
        rows.append([k, *(format(data[key], ",.2f" if isinstance(data[key], float) else ",d")
                           for key in columns)])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)
