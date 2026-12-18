"""Sparse, sentence-local Markov counts, MLE queries and canonical storage."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from typing import BinaryIO

DEFAULT_ORDER = 3
TOLERANCE = 1e-9
Context = tuple[str, ...]


@dataclass(frozen=True)
class MarkovModel(Mapping[Context, Counter[str]]):
    """An order and its observed counts, including orders with zero contexts."""

    order: int
    transitions: dict[Context, Counter[str]]

    def __getitem__(self, key: Context) -> Counter[str]:
        return self.transitions[key]

    def __len__(self) -> int:
        return len(self.transitions)

    def __iter__(self) -> Iterator[Context]:
        return iter(self.transitions)


def build_vocabulary(sentences: Iterable[Sequence[str]]) -> Counter[str]:
    """Count every token occurrence across the supplied sentences."""
    return Counter(word for tokens in sentences for word in tokens)


def extract_transitions(tokens: Sequence[str], order: int) -> Iterator[tuple[Context, str]]:
    """Yield observed within-sentence context and successor pairs."""
    if order < 0:
        raise ValueError("Order must be nonnegative")
    for i in range(order, len(tokens)):
        yield tuple(tokens[i-order:i]), tokens[i]


def train_markov_models(sentences: Iterable[Sequence[str]],
                        max_order: int = DEFAULT_ORDER) -> list[MarkovModel]:
    """Count all supported orders in a single pass through sentences."""
    if max_order < 0:
        raise ValueError("Maximum order must be nonnegative")
    tables = [defaultdict(Counter) for _ in range(max_order + 1)]
    for sentence in sentences:
        tokens = tuple(map(sys.intern, sentence))
        for i, word in enumerate(tokens):
            for k in range(min(max_order, i) + 1):
                tables[k][tokens[i-k:i]][word] += 1
    return [MarkovModel(k, dict(table)) for k, table in enumerate(tables)]


def next_state(context: Context, word: str) -> Context:
    """Shift a tuple state one word forward."""
    return context[1:] + (word,) if context else ()


def get_transition_counts(model: MarkovModel, context: Sequence[str]) -> dict[str, int]:
    """Return detached counts for a well-formed context."""
    if not isinstance(context, (list, tuple)):
        raise TypeError("Context must be a list or tuple of words")
    if len(context) != model.order:
        raise ValueError(f"Expected {model.order} context words, got {len(context)}")
    if any(not isinstance(w, str) or not w for w in context):
        raise TypeError("Context words must be nonempty strings")
    return dict(model.transitions.get(tuple(context), {}))


def get_transition_probabilities(model: MarkovModel, context: Sequence[str]) -> dict[str, float]:
    """Compute the unsmoothed MLE over the entire observed successor set."""
    counts = get_transition_counts(model, context)
    total = math.fsum(counts.values())
    return {word: count / total for word, count in counts.items()}


def expected_transition_counts(lengths: Iterable[int], max_order: int = DEFAULT_ORDER) -> list[int]:
    """Sum max(length - order, 0) independently of the trainer."""
    histogram = Counter(lengths)
    return [sum(n * max(length - k, 0) for length, n in histogram.items())
            for k in range(max_order + 1)]


def validate_model(model: MarkovModel, vocabulary: Counter[str], expected: int) -> int:
    """Check support, normalization, unigram identity and expected event count."""
    observed = 0
    for context, counts in model.transitions.items():
        if len(context) != model.order or not counts:
            raise ValueError(f"Invalid context or empty counts at {context!r}")
        if any(type(n) is not int or n <= 0 or w not in vocabulary for w, n in counts.items()):
            raise ValueError(f"Invalid count or successor at {context!r}")
        probs = get_transition_probabilities(model, context).values()
        if not all(0 < p <= 1 for p in probs) or abs(math.fsum(probs) - 1) > TOLERANCE:
            raise ValueError(f"Invalid MLE distribution at {context!r}")
        observed += counts.total()
    if expected != observed:
        raise ValueError(f"Order {model.order}: expected {expected}, observed {observed}")
    if model.order == 0 and model.transitions.get((), Counter()) != vocabulary:
        raise ValueError("Order-0 counts differ from the training vocabulary")
    return observed


def calculate_model_statistics(model: MarkovModel) -> dict:
    """Summarize distinct contexts, successor types and event multiplicities."""
    unique = total = maximum = single = once = 0
    for counts in model.transitions.values():
        degree, events = len(counts), counts.total()
        unique += degree
        total += events
        maximum = max(maximum, degree)
        single += degree == 1
        once += events == 1
    top = heapq.nsmallest(20, model.transitions.items(), key=lambda item: (-item[1].total(), item[0]))
    return dict(contexts=len(model), unique_transitions=unique, total_transitions=total,
                mean_successors_per_context=unique/len(model) if model else 0,
                max_successors_per_context=maximum, contexts_with_single_successor=single,
                contexts_observed_once=once, top_contexts=[[list(c), v.total()] for c, v in top])


def ordered_counts(counts: Mapping[str, int]) -> list[tuple[str, int]]:
    """Sort observed words by descending count and ascending word."""
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def canonical_line(value: object) -> bytes:
    """Encode one compact UTF-8 JSON record with a trailing LF."""
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@contextmanager
def atomic_file(path: Path) -> Generator[BinaryIO, None, None]:
    """Publish a complete file by replacement in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            yield tmp
            tmp.close()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def save_model(model: MarkovModel, path: Path) -> dict:
    """Write canonical gzip JSONL and return both sizes and SHA-256 digests."""
    digest = hashlib.sha256()
    size = 0
    with atomic_file(path) as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as out:
            for context in sorted(model):
                line = canonical_line(dict(context=context, successors=dict(ordered_counts(model[context]))))
                digest.update(line)
                size += len(line)
                out.write(line)
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=path.name, content_sha256=digest.hexdigest(), gzip_sha256=checksum,
                compressed=path.stat().st_size, uncompressed=size)


def load_model(path: Path, order: int | None = None) -> MarkovModel:
    """Restore observed tuple contexts and integer Counters from canonical JSONL."""
    if order is None:
        order = int(path.name.split(".")[0].removeprefix("order_"))
    table = {}
    with gzip.open(path, "rb") as stream:
        for line in stream:
            row = json.loads(line)
            context = tuple(map(sys.intern, row["context"]))
            if context in table or len(context) != order:
                raise ValueError(f"Duplicate or invalid context in {path}: {context}")
            table[context] = Counter({sys.intern(w): n for w, n in row["successors"].items()})
    return MarkovModel(order, table)


def main() -> None:
    """Run verified training from the command line."""
    from src.markov_pipeline import run_phase3
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-dir", type=Path, help="Output root containing models/ and results/")
    args = parser.parse_args()
    run_phase3(overwrite=args.overwrite, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
