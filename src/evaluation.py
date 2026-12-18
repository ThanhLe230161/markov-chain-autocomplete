"""Evaluation samples, metrics, perplexity statuses and error classification (Phase 5).

Definitions (metric version ``METRIC_VERSION``; N = all evaluation samples):

- **Sample**: in each sentence, every token at index >= 3 is a target; its
  context is the previous 3 tokens (an order-``k`` model uses the last ``k``).
  Sentences are never combined. OOV targets are kept; an abstention or an
  empty suggestion list is incorrect.
- **Top-k accuracy** (k = 1, 3, 5): targets ranked within the first k
  suggestions / N.
- **MRR@5**: mean over N of 1/rank if rank <= 5, else 0.
- **Context coverage**: samples whose requested-order context was observed in
  training / N (order 0 is always observed).
- **Suggestion coverage**: samples with at least one suggestion / N.
- **OOV rate**: targets absent from the training vocabulary / N.
- **Cross-entropy and perplexity**: ``H = -(1/N) sum log2 P(target | context)``
  and ``PP = 2^H`` over the full conditional distribution of the model's
  selected context (not the top-k list). Per sample the status is ``abstain``
  (no distribution), ``zero`` (P = 0) or ``positive``. A population is
  ``undefined`` if any sample abstains, else ``infinite`` if any is zero, else
  ``finite``. ``P_all`` uses all targets, ``P_iv`` in-vocabulary targets only.
  No epsilon is ever substituted.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import math
import random

from src.interpolation import InterpolatedModel
from src.prediction import MarkovPredictor

METRIC_VERSION = "1.0"
CONTEXT_LENGTH = 3
TOP_KS = (1, 3, 5)
MAX_K = max(TOP_KS)
FAMILY_RANK = {"strict": 0, "backoff": 1, "interpolation": 2}

Context = tuple[str, ...]
Sample = tuple[int, Context, str]
"""(cluster id, 3-token context, target)."""


@dataclass(frozen=True)
class Config:
    """One evaluated configuration."""

    config_id: str
    family: str
    max_order: int
    weights: tuple[float, ...] | None = None

    @property
    def strategy(self) -> str:
        return self.family


@dataclass(frozen=True)
class Outcome:
    """What one configuration did for one sample.

    ``probability`` is None when the model abstained (no distribution).
    """

    words: tuple[str, ...]
    requested_observed: bool
    used_order: int | None
    selected_count: int | None
    probability: float | None
    selected_has_target: bool | None


def sample_statistics(sentences: Iterable[Sequence[str]]) -> dict[str, int]:
    """Count sentences, eligible samples and excluded positions; assert the token accounting."""
    stats = Counter()
    for tokens in sentences:
        n = len(tokens)
        stats["sentences"] += 1
        stats["sentences_without_samples"] += n <= CONTEXT_LENGTH
        stats["eligible_samples"] += max(n - CONTEXT_LENGTH, 0)
        stats["excluded_positions"] += min(n, CONTEXT_LENGTH)
        stats["total_tokens"] += n
    if stats["total_tokens"] != stats["eligible_samples"] + stats["excluded_positions"]:
        raise AssertionError(f"Token accounting failed: {dict(stats)}")
    return dict(stats)


def iter_samples(sentences: Iterable[tuple[int, Sequence[str]]]) -> Iterator[Sample]:
    """Yield (cluster, context, target) for every token at index >= 3 of each sentence."""
    for cluster, tokens in sentences:
        for i in range(CONTEXT_LENGTH, len(tokens)):
            yield cluster, tuple(tokens[i - CONTEXT_LENGTH:i]), tokens[i]


def engine_scorer(predictor: MarkovPredictor, config: Config) -> Callable[[Context, str], Outcome]:
    """Strict/backoff outcomes through the shipped Phase 4 engine (the single implementation)."""
    order, strategy = config.max_order, config.family

    def score(context: Context, target: str) -> Outcome:
        r = predictor.predict_tokens(context, order, MAX_K, strategy)
        if r.used_order is None:
            return Outcome((), False, None, None, None, None)
        count = predictor.successor_count(r.used_order, r.context_used, target)
        return Outcome(tuple(s.word for s in r.suggestions), r.attempts[0].status == "selected",
                       r.used_order, r.context_count, count / r.context_count, count > 0)
    return score


def interpolation_scorer(model: InterpolatedModel) -> Callable[[Context, str], Outcome]:
    """Interpolated outcomes (exact top-5 and direct target probability)."""
    def score(context: Context, target: str) -> Outcome:
        top = model.top_k(context, MAX_K)
        return Outcome(tuple(w for w, _ in top), model.requested_observed(context), None, None,
                       model.probability(context, target), None)
    return score


@dataclass
class Perplexity:
    """Accumulator for one perplexity population."""

    n: int = 0
    abstain: int = 0
    zero: int = 0
    log2_sum: float = 0.0
    terms: list[float] = field(default_factory=list, repr=False)

    def add(self, probability: float | None) -> None:
        self.n += 1
        if probability is None:
            self.abstain += 1
        elif probability == 0:
            self.zero += 1
        else:
            self.terms.append(math.log2(probability))

    def result(self) -> dict:
        """Status, and cross-entropy (bits) and perplexity only when finite (else None)."""
        status = "undefined" if self.abstain else "infinite" if self.zero else "finite"
        if status != "finite" or not self.n:
            return dict(status=status if self.n else "undefined", n=self.n, abstain=self.abstain,
                        zero=self.zero, cross_entropy_bits=None, perplexity=None)
        entropy = -math.fsum(self.terms) / self.n
        return dict(status=status, n=self.n, abstain=self.abstain, zero=self.zero,
                    cross_entropy_bits=entropy, perplexity=2 ** entropy)


@dataclass
class Tally:
    """Streaming metrics for one configuration on one sample set.

    ``clusters`` maps cluster id -> [n, hits@1, hits@3, hits@5, reciprocal-rank sum]
    for the paired bootstrap. ``subset`` holds the same five values for targets
    with at least ``subset_min_chars`` characters (the completion comparison subset).
    """

    vocabulary: Mapping[str, int]
    subset_min_chars: int = 4
    n: int = 0
    hits: Counter = field(default_factory=Counter)
    rr_sum: float = 0.0
    context_hits: int = 0
    suggestion_hits: int = 0
    oov: int = 0
    used_orders: Counter = field(default_factory=Counter)
    ppl_all: Perplexity = field(default_factory=Perplexity)
    ppl_iv: Perplexity = field(default_factory=Perplexity)
    clusters: dict[int, list] = field(default_factory=dict)
    subset: list = field(default_factory=lambda: [0, 0, 0, 0, 0.0])

    def add(self, cluster: int, target: str, outcome: Outcome) -> int | None:
        """Record one sample; returns the target's rank (1-based) or None."""
        rank = outcome.words.index(target) + 1 if target in outcome.words else None
        row = self.clusters.setdefault(cluster, [0, 0, 0, 0, 0.0])
        cells = [row] + ([self.subset] if len(target) >= self.subset_min_chars else [])
        for cell in cells:
            cell[0] += 1
        self.n += 1
        if rank is not None:
            self.rr_sum += 1 / rank
            for i, k in enumerate(TOP_KS, 1):
                if rank <= k:
                    self.hits[k] += 1
                    for cell in cells:
                        cell[i] += 1
            for cell in cells:
                cell[4] += 1 / rank
        self.context_hits += outcome.requested_observed
        self.suggestion_hits += bool(outcome.words)
        in_vocab = target in self.vocabulary
        self.oov += not in_vocab
        self.used_orders["none" if outcome.used_order is None else outcome.used_order] += 1
        self.ppl_all.add(outcome.probability)
        if in_vocab:
            self.ppl_iv.add(outcome.probability)
        return rank

    def metrics(self) -> dict:
        """Ratios with numerators and denominators; asserts the metric invariants."""
        n = self.n
        top = {k: self.hits[k] / n for k in TOP_KS}
        mrr = self.rr_sum / n
        if not 0 <= top[1] <= top[3] <= top[5] <= 1 or not top[1] <= mrr + 1e-12 <= top[5] + 2e-12:
            raise AssertionError(f"Metric invariant failed: {top}, MRR {mrr}")
        if self.suggestion_hits < self.context_hits:
            raise AssertionError("Suggestion coverage below context coverage")
        all_, iv = self.ppl_all.result(), self.ppl_iv.result()
        return dict(
            n_samples=n, **{f"top{k}_hits": self.hits[k] for k in TOP_KS},
            **{f"top{k}": top[k] for k in TOP_KS}, mrr5=mrr, rr_sum=self.rr_sum,
            context_hits=self.context_hits, context_coverage=self.context_hits / n,
            suggestion_hits=self.suggestion_hits, suggestion_coverage=self.suggestion_hits / n,
            oov_targets=self.oov, oov_rate=self.oov / n,
            ppl_all_status=all_["status"], ppl_all=all_["perplexity"], h_all_bits=all_["cross_entropy_bits"],
            ppl_iv_status=iv["status"], ppl_iv=iv["perplexity"], h_iv_bits=iv["cross_entropy_bits"],
            n_iv=iv["n"], abstain_iv=iv["abstain"], zero_iv=iv["zero"],
            used_orders={str(k): v for k, v in sorted(self.used_orders.items(), key=lambda i: str(i[0]))},
            subset=dict(min_chars=self.subset_min_chars, n=self.subset[0], top1_hits=self.subset[1],
                        top3_hits=self.subset[2], top5_hits=self.subset[3], rr_sum=self.subset[4]))


def evaluate(samples: Iterable[Sample], scorer: Callable[[Context, str], Outcome],
             vocabulary: Mapping[str, int]) -> Tally:
    """Run one configuration over the samples in a single streaming pass."""
    tally = Tally(vocabulary)
    for cluster, context, target in samples:
        tally.add(cluster, target, scorer(context, target))
    return tally


def oov_statistics(sentences: Iterable[Sequence[str]], samples: Iterable[Sample],
                   vocabulary: Mapping[str, int], top: int = 20) -> dict:
    """OOV targets, the evaluation vocabulary and unseen word types.

    The evaluation vocabulary and the distinct unseen types count every token
    of the split's sentences (including sentences too short to yield samples);
    OOV targets and contexts containing an unseen word count samples.
    """
    seen = {word for tokens in sentences for word in tokens}
    unseen_targets: Counter = Counter()
    n = context_with_oov = 0
    for _, context, target in samples:
        n += 1
        if target not in vocabulary:
            unseen_targets[target] += 1
        context_with_oov += any(w not in vocabulary for w in context)
    ranked = sorted(unseen_targets.items(), key=lambda item: (-item[1], item[0]))[:top]
    return dict(n_samples=n, oov_targets=unseen_targets.total(), evaluation_vocabulary=len(seen),
                distinct_unseen_types=sum(w not in vocabulary for w in seen),
                top_unseen_targets=[list(i) for i in ranked], samples_with_oov_in_context=context_with_oov)


COUNT_BUCKETS = ((1, 1), (2, 4), (5, 19), (20, None))


def bucket(count: int) -> str:
    """Label of the observation-count bucket (1 / 2-4 / 5-19 / >=20)."""
    for low, high in COUNT_BUCKETS:
        if count >= low and (high is None or count <= high):
            return f"{low}" if low == high else f">={low}" if high is None else f"{low}-{high}"
    raise ValueError(f"Count must be >= 1, got {count}")


def context_coverage(samples: Iterable[Sample], predictor: MarkovPredictor) -> dict[int, dict]:
    """Per order: observed requested contexts and the distribution of their counts C(s)."""
    result = {k: dict(n=0, observed=0, buckets=Counter()) for k in range(predictor.max_order + 1)}
    for _, context, _ in samples:
        for k, row in result.items():
            total = predictor.context_total(k, context[len(context) - k:])
            row["n"] += 1
            if total:
                row["observed"] += 1
                row["buckets"][bucket(total)] += 1
    previous = None
    for k, row in result.items():
        row["coverage"] = row["observed"] / row["n"]
        row["buckets"] = {label: row["buckets"].get(label, 0) for label in map(bucket, (1, 2, 5, 20))}
        if previous is not None and row["coverage"] > previous:
            raise AssertionError("Context coverage must not increase with the order")
        previous = row["coverage"]
    return result


CATEGORIES = ("oov_target", "no_distribution", "unseen_transition", "ranking")
FRAGMENTS = frozenset({"s", "t", "d", "m", "re", "ve", "ll"})
ERROR_K = 3


def classify(target: str, outcome: Outcome, rank: int | None, vocabulary: Mapping[str, int],
             k: int = ERROR_K) -> str | None:
    """Primary error category for a target outside the top-``k`` (None if it is a hit).

    Priority: OOV target; no distribution (abstained); unseen transition (the
    selected context was never followed by the target; strict/backoff only);
    ranking (positive probability, outside the top-``k``).
    """
    if rank is not None and rank <= k:
        return None
    if target not in vocabulary:
        return "oov_target"
    if outcome.probability is None:
        return "no_distribution"
    if outcome.selected_has_target is False:
        return "unseen_transition"
    return "ranking"


def attributes(context: Context, target: str, outcome: Outcome, config: Config,
               vocabulary: Mapping[str, int], predictor: MarkovPredictor) -> list[str]:
    """Supplementary, non-exclusive attributes of an error (labels, never causes)."""
    found = []
    if outcome.selected_count is not None and outcome.selected_count <= 5:
        found.append("rare_context")
    if outcome.used_order is not None and outcome.used_order != config.max_order:
        found.append("backoff_applied")
    if any(w not in vocabulary for w in context):
        found.append("context_has_oov_token")
    if config.family != "interpolation" and target in vocabulary:
        top = config.max_order if outcome.used_order is None else outcome.used_order
        if any(predictor.successor_count(j, context[len(context) - j:], target) for j in range(1, top)):
            found.append("target_seen_after_lower_order_suffix")
    if any(ch.isdigit() for ch in target):
        found.append("possible_artifact_numeric")
    if len(target) == 1:
        found.append("possible_artifact_single_character")
    if target in FRAGMENTS:
        found.append("possible_artifact_apostrophe_fragment")
    return found


def _note(category: str, context: Context, target: str, outcome: Outcome, config: Config) -> str:
    """One factual sentence about an error example."""
    if category == "oov_target":
        return f"'{target}' does not occur in the training vocabulary."
    if category == "no_distribution":
        ctx = " ".join(context[len(context) - config.max_order:])
        return f"The order-{config.max_order} context '{ctx}' never occurs in training."
    if category == "unseen_transition":
        return (f"The order-{outcome.used_order} context was seen {outcome.selected_count} times "
                f"but never followed by '{target}'.")
    return f"P('{target}') = {outcome.probability:.4g} under this model, outside the top {ERROR_K}."


def error_analysis(samples: Iterable[Sample], scorer: Callable[[Context, str], Outcome], config: Config,
                   vocabulary: Mapping[str, int], predictor: MarkovPredictor, seed: int,
                   examples: int = 5) -> dict:
    """Error counts by category (top-3 and top-1), attributes, and seeded example errors.

    Examples are chosen per category by reservoir sampling with
    ``random.Random(seed)`` over the deterministic sample order (never hand-picked).
    """
    rng = {c: random.Random(f"{seed}:{config.config_id}:{c}") for c in CATEGORIES}
    top3, top1, attrs = Counter(), Counter(), Counter()
    reservoirs: dict[str, list] = {c: [] for c in CATEGORIES}
    seen: Counter = Counter()
    n = 0
    for _, context, target in samples:
        n += 1
        outcome = scorer(context, target)
        rank = outcome.words.index(target) + 1 if target in outcome.words else None
        top1[classify(target, outcome, rank, vocabulary, 1)] += 1
        category = classify(target, outcome, rank, vocabulary)
        if category is None:
            continue
        top3[category] += 1
        attrs.update(attributes(context, target, outcome, config, vocabulary, predictor))
        seen[category] += 1
        example = dict(context=list(context), target=target, top=list(outcome.words[:ERROR_K]),
                       used_order=outcome.used_order, context_count=outcome.selected_count,
                       note=_note(category, context, target, outcome, config))
        if len(reservoirs[category]) < examples:
            reservoirs[category].append(example)
        else:
            slot = rng[category].randrange(seen[category])
            if slot < examples:
                reservoirs[category][slot] = example
    top1.pop(None, None)
    errors = sum(top3.values())
    return dict(config_id=config.config_id, n_samples=n, errors_top3=errors, errors_top1=sum(top1.values()),
                categories_top3={c: top3[c] for c in CATEGORIES},
                categories_top1={c: top1[c] for c in CATEGORIES},
                attributes_top3=dict(sorted(attrs.items())), examples=reservoirs,
                unseen_transition_applicable=config.family != "interpolation" and config.max_order > 0)
