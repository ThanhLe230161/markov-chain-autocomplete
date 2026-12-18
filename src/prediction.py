"""Read-only next-word prediction and word completion over the Phase 3 Markov models (Phase 4).

The engine answers two explicit questions:

- ``predict_next(text)``: which words most likely follow the current sentence?
- ``complete_word(context_text, prefix)``: which words starting with ``prefix``
  most likely follow the context?

Input text goes through the Phase 2 rules (``normalize_row``, NLTK Punkt,
``tokenize``); only the final sentence supplies the context. Suggestions come
from exactly one context, the one selected by the strategy:

- ``strict`` queries the requested order only.
- ``backoff`` tries the requested order, then each lower order down to the
  unigram model, and stops at the first context that is observed (and, when
  completing a word, has at least one successor matching the prefix).

For a context ``s`` with full successor total ``C(s)``, the probability of a
word ``w`` is the unsmoothed estimate ``P(w|s) = C(s, w) / C(s)``. Top-k and
prefix filtering never renormalize. Ranking is count descending, then word
ascending by code point. The loaded models are never copied or mutated.

Run ``python -m src.prediction`` for the terminal prototype (``src.prediction_cli``).
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import gzip
import hashlib
import heapq
from itertools import islice, takewhile
import json
from types import MappingProxyType
from pathlib import Path
import warnings

from src import markov as m
from src.data_loader import PROJECT_ROOT
from src.markov_pipeline import MODEL_PATH
from src.preprocessing import (TYPOGRAPHIC_TABLE, finalize_sentence, load_sentence_splitter,
                               normalize_row, tokenize)

DEFAULT_MODEL_DIR = PROJECT_ROOT / MODEL_PATH
DEFAULT_ORDER = m.DEFAULT_ORDER
DEFAULT_TOP_K = 5
DEFAULT_STRATEGY = "backoff"
STRATEGIES = ("strict", "backoff")
NEXT_WORD, WORD_COMPLETION = "next_word", "word_completion"
SENTINEL = "Xx"
"""Appended after the input so Punkt can tell whether the input ends a sentence."""
SELECTED = "selected"
HASH_CHUNK = 1 << 20

Counts = Mapping[str, int]
Models = Mapping[int, Mapping[m.Context, Counts]]


class ModelIntegrityError(ValueError):
    """Raised when model artifacts are missing, inconsistent or fail checksum verification."""


@dataclass(frozen=True)
class Suggestion:
    """One ranked candidate word with its count and unsmoothed probability."""

    rank: int
    word: str
    count: int
    probability: float


@dataclass(frozen=True)
class Attempt:
    """One order tried while answering a query (``context`` is None when infeasible)."""

    order: int
    context: tuple[str, ...] | None
    status: str


@dataclass(frozen=True)
class PredictionResult:
    """The structured, immutable answer to one prediction or completion query.

    ``context_reset`` (additive field) is True when the input contains words but
    ends at a sentence boundary, so the current sentence is empty.
    """

    input_text: str
    normalized_tokens: tuple[str, ...]
    mode: str
    strategy: str
    requested_order: int
    used_order: int | None
    context_used: tuple[str, ...] | None
    context_count: int | None
    status: str
    suggestions: tuple[Suggestion, ...]
    attempts: tuple[Attempt, ...]
    context_reset: bool
    prefix: str | None = None
    normalized_prefix: str | None = None

    @property
    def backoff_applied(self) -> bool:
        """True when the suggestions come from an order other than the requested one."""
        return self.used_order is not None and self.used_order != self.requested_order

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict with the locked field names (lists, not tuples)."""
        data = dict(
            input_text=self.input_text, normalized_tokens=list(self.normalized_tokens),
            mode=self.mode, strategy=self.strategy, requested_order=self.requested_order,
            used_order=self.used_order, context_used=_as_list(self.context_used),
            backoff_applied=self.backoff_applied, context_count=self.context_count,
            status=self.status, suggestions=[vars(s).copy() for s in self.suggestions],
            backoff_trace={"attempts": [dict(order=a.order, context=_as_list(a.context), status=a.status)
                                        for a in self.attempts]},
            context_reset=self.context_reset)
        if self.mode == WORD_COMPLETION:
            data.update(prefix=self.prefix, normalized_prefix=self.normalized_prefix)
        return data


def _as_list(context: tuple[str, ...] | None) -> list[str] | None:
    return None if context is None else list(context)


def rank_key(item: tuple[str, int]) -> tuple[int, str]:
    """Sort key for (word, count): count descending, then word ascending by code point."""
    return -item[1], item[0]


def file_sha256(path: Path, *, decompress: bool = False) -> str:
    """Stream a file's SHA-256; with ``decompress`` hash its gzip content instead."""
    digest = hashlib.sha256()
    with (gzip.open(path, "rb") if decompress else path.open("rb")) as stream:
        while chunk := stream.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_files(folder: Path, metadata: Mapping, orders: Iterable[int]) -> dict[int, dict]:
    """Check each order's artifact against the Phase 3 metadata checksums.

    A content (uncompressed) mismatch raises; a compressed-bytes mismatch with
    matching content only warns, because the counts are still identical.

    Returns:
        Per order: the verified content SHA-256 and whether the gzip bytes matched.

    Raises:
        ModelIntegrityError: If an artifact is not described or its content differs.
    """
    report = {}
    for order in orders:
        entry = metadata["model_files"].get(str(order))
        if entry is None:
            raise ModelIntegrityError(f"metadata.json has no entry for order {order} in {folder}")
        path = folder / entry["path"]
        content = file_sha256(path, decompress=True)
        if content != entry["content_sha256"]:
            raise ModelIntegrityError(f"Content checksum mismatch for {path.name}: expected "
                                      f"{entry['content_sha256']}, got {content}. Re-run Phase 3.")
        gzip_match = file_sha256(path) == entry["gzip_sha256"]
        if not gzip_match:
            warnings.warn(f"{path.name}: compressed bytes differ from metadata but content matches",
                          stacklevel=2)
        report[order] = dict(content_sha256=content, gzip_sha256_match=gzip_match)
    return report


def model_fingerprint(models: Models) -> dict[int, tuple[int, int, int]]:
    """Cheap in-memory fingerprint per order: (contexts, successor types, total count).

    Any inserted context, added successor or edited count changes it.
    """
    return {order: (len(model), sum(len(c) for c in model.values()),
                    sum(sum(c.values()) for c in model.values()))
            for order, model in sorted(models.items())}


def _check_tokens(tokens: object) -> list[str]:
    """Return ``tokens`` as a list after checking it is a sequence of non-empty str."""
    if isinstance(tokens, str) or not isinstance(tokens, (list, tuple)):
        raise TypeError(f"tokens must be a list or tuple of str, got {type(tokens).__name__}")
    if not all(isinstance(t, str) and t for t in tokens):
        raise TypeError("tokens must be non-empty strings")
    return list(tokens)


def check_int(name: str, value: object, low: int, high: int | None = None) -> int:
    """Return ``value`` if it is an int (not bool) in ``low..high``; otherwise raise TypeError/ValueError."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < low or (high is not None and value > high):
        valid = f"between {low} and {high}" if high is not None else f">= {low}"
        raise ValueError(f"{name} must be {valid}, got {value}")
    return value


class MarkovPredictor:
    """Next-word prediction and word completion over loaded Markov models.

    The models are held by reference and only read with ``.get``; returned
    results never alias model internals.
    """

    def __init__(self, models: Models, *, splitter: Callable[[str], list[str]] | None = None,
                 checksums: Mapping[int, dict] | None = None) -> None:
        """Wrap already loaded models.

        Args:
            models: ``{order: {context tuple: {word: count}}}`` with orders ``0..K``.
            splitter: A Punkt sentence splitter; loaded once if omitted.
            checksums: Verified artifact checksums, when loaded from disk.

        Raises:
            ModelIntegrityError: If the orders are not contiguous from 0 or a
                context length differs from its order (spot check).
        """
        orders = sorted(models)
        if not orders or orders != list(range(len(orders))):
            raise ModelIntegrityError(f"Orders must be contiguous from 0, got {orders}")
        for order in orders:
            first = next(iter(models[order]), None)
            if first is not None and len(first) != order:
                raise ModelIntegrityError(f"Order {order} has a context of length {len(first)}")
        unigram = models[0].get(())
        if not unigram:
            raise ModelIntegrityError("The unigram model has no counts for the empty context")
        self._models = models
        self._split = splitter or load_sentence_splitter()
        self._vocabulary = tuple(sorted(unigram))
        self._unigram_ranked = tuple(sorted(unigram.items(), key=rank_key))
        self._unigram_total = sum(unigram.values())
        self.max_order = orders[-1]
        self.checksums = dict(checksums or {})

    @classmethod
    def from_directory(cls, path: Path = DEFAULT_MODEL_DIR, *, verify: bool = True,
                       max_order: int | None = None) -> MarkovPredictor:
        """Load the Phase 3 models once, verifying their checksums against metadata.json.

        Args:
            path: Folder with ``metadata.json`` and ``order_<k>.jsonl.gz`` files.
            verify: Recompute and compare artifact checksums before loading.
            max_order: Load only orders ``0..max_order`` (default: all trained orders).

        Raises:
            ModelIntegrityError: If the folder, metadata or an artifact is missing or invalid.
        """
        path = Path(path)
        meta_path = path / "metadata.json"
        if not meta_path.is_file():
            raise ModelIntegrityError(f"No metadata.json in {path}; run Phase 3 first")
        metadata = json.loads(meta_path.read_text())
        trained = sorted(map(int, metadata["orders_trained"]))
        top = trained[-1] if max_order is None else check_int("max_order", max_order, 0, trained[-1])
        orders = range(top + 1)
        checksums = verify_model_files(path, metadata, orders) if verify else {}
        models = {}
        for order in orders:
            file = path / metadata["model_files"][str(order)]["path"]
            if not file.is_file():
                raise ModelIntegrityError(f"Missing model artifact {file}")
            models[order] = m.load_model(file, order)
        return cls(models, checksums=checksums)

    @property
    def models(self) -> Mapping[int, Mapping[m.Context, Counts]]:
        """Read-only view of the held models (by reference; callers must not mutate them)."""
        return MappingProxyType(self._models)

    def fingerprint(self) -> dict[int, tuple[int, int, int]]:
        """The in-memory fingerprint of the held models (see :func:`model_fingerprint`)."""
        return model_fingerprint(self._models)

    def sentence_tokens(self, text: str) -> list[list[str]]:
        """Tokens of every sentence in ``text`` (Phase 2 normalization, Punkt, tokenizer)."""
        normalized, _ = normalize_row(text)
        return [tokenize(sentence) for sentence in self._split(normalized)]

    def current_sentence(self, text: str) -> tuple[list[str], bool]:
        """Tokens of the final (current) sentence, and whether a sentence boundary reset them.

        A sentinel word is appended after normalization; if Punkt starts a new
        sentence at the sentinel, the input ended at a boundary and the current
        sentence is empty.

        Raises:
            TypeError: If ``text`` is not a str.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        normalized, _ = normalize_row(text)
        segments = self._split(f"{normalized} {SENTINEL}".lstrip())
        tokens = tokenize(segments[-1])[:-1]
        return tokens, not tokens and bool(tokenize(normalized))

    def predict_next(self, text: str, order: int = DEFAULT_ORDER, top_k: int = DEFAULT_TOP_K,
                     strategy: str = DEFAULT_STRATEGY) -> PredictionResult:
        """Suggest the most likely next words after the current sentence of ``text``.

        Raises:
            TypeError: For a non-str text or a non-int order/top_k.
            ValueError: For an order outside ``0..max_order``, top_k < 1 or an unknown strategy.
        """
        self.validate(order, top_k, strategy)
        tokens, reset = self.current_sentence(text)
        return self.predict_tokens(tokens, order, top_k, strategy, input_text=text, context_reset=reset)

    def complete_word(self, context_text: str, prefix: str, order: int = DEFAULT_ORDER,
                      top_k: int = DEFAULT_TOP_K, strategy: str = DEFAULT_STRATEGY) -> PredictionResult:
        """Suggest words starting with ``prefix`` that most likely follow ``context_text``.

        The prefix is never part of the context. Probabilities are the original
        ``C(s, w) / C(s)`` over all successors, not renormalized over the matches.

        Raises:
            TypeError: For non-str text or prefix, or a non-int order/top_k.
            ValueError: For an empty or whitespace-containing prefix, or invalid order/top_k/strategy.
        """
        self.validate(order, top_k, strategy)
        tokens, reset = self.current_sentence(context_text)
        return self.complete_tokens(tokens, prefix, order, top_k, strategy,
                                    input_text=context_text, context_reset=reset)

    def predict_tokens(self, tokens: Sequence[str], order: int = DEFAULT_ORDER, top_k: int = DEFAULT_TOP_K,
                       strategy: str = DEFAULT_STRATEGY, *, input_text: str | None = None,
                       context_reset: bool = False) -> PredictionResult:
        """Next-word suggestions for already tokenized context (the current sentence's tokens).

        The token-level entry point used by the text API and by evaluation;
        ``input_text`` defaults to the tokens joined by spaces.

        Raises:
            TypeError: If ``tokens`` is not a sequence of non-empty str, or for invalid argument types.
            ValueError: For an invalid order, top_k or strategy.
        """
        self.validate(order, top_k, strategy)
        tokens = _check_tokens(tokens)
        text = " ".join(tokens) if input_text is None else input_text
        return self._query(text, tokens, context_reset, None, None, order, top_k, strategy)

    def complete_tokens(self, tokens: Sequence[str], prefix: str, order: int = DEFAULT_ORDER,
                        top_k: int = DEFAULT_TOP_K, strategy: str = DEFAULT_STRATEGY, *,
                        input_text: str | None = None, context_reset: bool = False) -> PredictionResult:
        """Word completion for already tokenized context; see :meth:`complete_word`.

        Raises:
            TypeError: For non-str tokens or prefix, or invalid argument types.
            ValueError: For an empty or whitespace-containing prefix, or invalid order/top_k/strategy.
        """
        self.validate(order, top_k, strategy)
        tokens = _check_tokens(tokens)
        if not isinstance(prefix, str):
            raise TypeError(f"prefix must be a str, got {type(prefix).__name__}")
        if not prefix:
            raise ValueError("prefix must be non-empty; use predict_next() for next-word suggestions")
        if any(char.isspace() for char in prefix):
            raise ValueError(f"prefix must be a single fragment without whitespace, got {prefix!r}")
        normalized = finalize_sentence(prefix.translate(TYPOGRAPHIC_TABLE))
        text = " ".join(tokens) if input_text is None else input_text
        return self._query(text, tokens, context_reset, prefix, normalized, order, top_k, strategy)

    def successor_count(self, order: int, context: Sequence[str], word: str) -> int:
        """``C(s, w)`` for an order-``order`` context (0 if unseen); a read-only ``.get`` lookup."""
        counts = self._models[order].get(tuple(context))
        return 0 if counts is None else counts.get(word, 0)

    def context_total(self, order: int, context: Sequence[str]) -> int:
        """``C(s)``, the full successor total of a context (0 if unseen)."""
        if order == 0:
            return self._unigram_total
        counts = self._models[order].get(tuple(context))
        return 0 if counts is None else sum(counts.values())

    def validate(self, order: object, top_k: object, strategy: object) -> None:
        """Raise TypeError/ValueError unless order, top_k and strategy are valid for this predictor."""
        check_int("order", order, 0, self.max_order)
        check_int("top_k", top_k, 1)
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")

    def _query(self, text: str, tokens: Sequence[str], reset: bool, prefix: str | None,
               normalized_prefix: str | None, order: int, top_k: int, strategy: str) -> PredictionResult:
        """Try orders from ``order`` down (strict: only ``order``) and rank the selected context."""
        attempts: list[Attempt] = []
        selected = None
        for k in ([order] if strategy == "strict" else range(order, -1, -1)):
            if len(tokens) < k:
                attempts.append(Attempt(k, None, "insufficient_context"))
                continue
            context = tuple(tokens[len(tokens) - k:])
            counts = self._models[k].get(context)
            if not counts:
                attempts.append(Attempt(k, context, "unseen_context"))
                continue
            ranked = self._rank(k, counts, normalized_prefix, top_k)
            if not ranked:
                attempts.append(Attempt(k, context, "no_prefix_match"))
                continue
            attempts.append(Attempt(k, context, SELECTED))
            total = self._unigram_total if k == 0 else sum(counts.values())
            selected = (k, context, total, ranked)
            break
        if selected is None:
            statuses = {a.status for a in attempts}
            status = (attempts[0].status if strategy == "strict" else
                      "no_prefix_match" if "no_prefix_match" in statuses else "no_candidates")
            used = context = total = None
            suggestions: tuple[Suggestion, ...] = ()
        else:
            used, context, total, ranked = selected
            status = "ok"
            suggestions = tuple(Suggestion(rank, word, count, count / total)
                                for rank, (word, count) in enumerate(ranked, 1))
        return PredictionResult(
            input_text=text, normalized_tokens=tuple(tokens),
            mode=NEXT_WORD if prefix is None else WORD_COMPLETION, strategy=strategy,
            requested_order=order, used_order=used, context_used=context, context_count=total,
            status=status, suggestions=suggestions, attempts=tuple(attempts), context_reset=reset,
            prefix=prefix, normalized_prefix=normalized_prefix)

    def _rank(self, order: int, counts: Counts, prefix: str | None, top_k: int) -> list[tuple[str, int]]:
        """The top-k (word, count) successors, optionally only those starting with ``prefix``.

        Unigram queries use structures built once at load time: the ranked
        unigram list (next word) and the sorted vocabulary searched with
        ``bisect`` (prefix). Other orders rank with ``heapq.nsmallest``.
        """
        if prefix is None:
            if order == 0:
                return list(self._unigram_ranked[:top_k])
            candidates: Iterable[tuple[str, int]] = counts.items()
        elif order == 0:
            start = bisect_left(self._vocabulary, prefix)
            words = takewhile(lambda w: w.startswith(prefix), islice(self._vocabulary, start, None))
            candidates = [(word, counts.get(word, 0)) for word in words]
        else:
            candidates = [(word, count) for word, count in counts.items() if word.startswith(prefix)]
        return heapq.nsmallest(top_k, candidates, key=rank_key)

if __name__ == "__main__":
    from src.prediction_cli import main
    raise SystemExit(main())
