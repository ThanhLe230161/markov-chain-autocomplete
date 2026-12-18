"""Exact linear interpolation of the Phase 3 MLE models (Phase 5 extension).

For a context ``s`` (the last ``K`` tokens) and weights ``lambda_0..lambda_K``::

    P(w | s) = sum_k lambda_k' * P_k(w | s_k),   P_k(w | s_k) = C(s_k, w) / C(s_k)

where ``s_k`` is the last ``k`` tokens. A component whose context was never
observed is *unavailable*: its weight is dropped and the remaining weights are
renormalized (``lambda_k' = lambda_k / sum of available weights``). The unigram
component is always available and ``lambda_0 > 0``, so every in-vocabulary
word has positive probability.

Top-k is exact without a dense vocabulary vector. Next-word top-k uses a
threshold algorithm over each component's successors sorted by count (sorted
lists are cached per context; the cache never changes results). Prefix top-k
uses the union argument: any word outside the union of the contextual
successors scores ``lambda_0' * P_0(w)``, monotone in its unigram count, so the
candidates are that union plus the first ``k`` matching unigram-ranked words
outside it. Ties are broken by ``(-score, word)``.
Components are always accumulated in ascending order of Markov order, in the
implementation and in the dense oracle alike. The counts are never modified.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import heapq
import math

from src.prediction import Models, rank_key

WEIGHT_TOLERANCE = 1e-12
SCAN_STEP = 8


class InterpolationError(ValueError):
    """Raised for invalid interpolation weights."""


def check_weights(weights: Sequence[float]) -> tuple[float, ...]:
    """Validate weights: nonnegative, summing to 1 (``math.isclose``, 1e-12), ``lambda_0 > 0``."""
    weights = tuple(float(w) for w in weights)
    if not weights or any(w < 0 for w in weights):
        raise InterpolationError(f"Weights must be nonnegative, got {weights}")
    if not math.isclose(math.fsum(weights), 1.0, rel_tol=0, abs_tol=WEIGHT_TOLERANCE):
        raise InterpolationError(f"Weights must sum to 1, got {math.fsum(weights)}")
    if weights[0] <= 0:
        raise InterpolationError("lambda_0 (unigram weight) must be > 0")
    return weights


@dataclass(frozen=True)
class Component:
    """One available component: its order, observed counts and total."""

    order: int
    counts: Mapping[str, int]
    total: int
    weight: float


class InterpolatedModel:
    """Interpolated next-word distribution over orders ``0..len(weights)-1``."""

    def __init__(self, models: Models, weights: Sequence[float]) -> None:
        """Hold the models by reference.

        Args:
            models: ``{order: {context: {word: count}}}`` with orders 0..K or more.
            weights: ``lambda_0..lambda_K``; ``K`` is the interpolation order.

        Raises:
            InterpolationError: For invalid weights or missing orders.
        """
        self.weights = check_weights(weights)
        self.max_order = len(self.weights) - 1
        if any(k not in models for k in range(self.max_order + 1)):
            raise InterpolationError(f"Models for orders 0..{self.max_order} are required")
        self._models = models
        unigram = models[0][()]
        self._unigram = unigram
        self._unigram_total = sum(unigram.values())
        self._unigram_items = tuple(sorted(unigram.items(), key=rank_key))
        self._unigram_ranked = tuple(word for word, _ in self._unigram_items)
        self._sorted_cache: dict[tuple[int, int], tuple[tuple[str, int], ...]] = {}

    def components(self, context: Sequence[str]) -> tuple[Component, ...]:
        """Available components for ``context`` (ascending order) with renormalized weights."""
        found = []
        for k in range(self.max_order + 1):
            if k == 0:
                found.append((0, self._unigram, self._unigram_total))
                continue
            if len(context) < k or self.weights[k] == 0:
                continue
            counts = self._models[k].get(tuple(context[len(context) - k:]))
            if counts:
                found.append((k, counts, sum(counts.values())))
        mass = math.fsum(self.weights[k] for k, _, _ in found)
        return tuple(Component(k, c, t, self.weights[k] / mass) for k, c, t in found)

    def requested_observed(self, context: Sequence[str]) -> bool:
        """True if the highest-order (order ``K``) context was observed in training."""
        k = self.max_order
        return k == 0 or (len(context) >= k and bool(self._models[k].get(tuple(context[len(context) - k:]))))

    @staticmethod
    def _score(word: str, components: Sequence[Component]) -> float:
        score = 0.0
        for c in components:
            score += c.weight * (c.counts.get(word, 0) / c.total)
        return score

    def probability(self, context: Sequence[str], word: str) -> float:
        """``P(word | context)`` by direct lookups (0.0 for out-of-vocabulary words)."""
        return self._score(word, self.components(context))

    def top_k(self, context: Sequence[str], k: int, prefix: str | None = None) -> list[tuple[str, float]]:
        """The exact top-``k`` (word, probability), optionally only words starting with ``prefix``."""
        components = self.components(context)
        if prefix is not None:
            return self._top_k_prefix(components, k, prefix)
        return self._top_k_threshold(components, k)

    def _top_k_threshold(self, components: Sequence[Component], k: int) -> list[tuple[str, float]]:
        """Threshold algorithm over each component's successors in descending count order.

        A word not yet reached in any list has, in every component, a count no
        larger than the list's current position, so its score is bounded by the
        weighted sum of those counts. The search stops once the k-th best fully
        scored word is strictly above that bound (so ties are resolved too).
        """
        lists = [self._descending(c) for c in components]
        scale = [c.weight / c.total for c in components]
        scored: dict[str, float] = {}
        position = 0
        longest = max(len(x) for x in lists)
        while position < longest:
            for ranked in lists:
                for word, _ in ranked[position:position + SCAN_STEP]:
                    if word not in scored:
                        scored[word] = self._score(word, components)
            position += SCAN_STEP
            if len(scored) >= k:
                kth = heapq.nsmallest(k, scored.values(), key=lambda v: -v)[-1]
                bound = sum(s * x[position][1] for s, x in zip(scale, lists) if position < len(x))
                if kth > bound:
                    break
        return heapq.nsmallest(k, scored.items(), key=lambda item: (-item[1], item[0]))

    def _descending(self, component: Component) -> Sequence[tuple[str, int]]:
        """(word, count) of a component's successors by descending count (cached per context)."""
        if component.order == 0:
            return self._unigram_items
        key = (component.order, id(component.counts))
        ranked = self._sorted_cache.get(key)
        if ranked is None:
            ranked = tuple(sorted(component.counts.items(), key=rank_key))
            self._sorted_cache[key] = ranked
        return ranked

    def _top_k_prefix(self, components: Sequence[Component], k: int, prefix: str) -> list[tuple[str, float]]:
        """Union of prefix-matching contextual successors plus the first k matching unigram-ranked words."""
        union = {w for c in components[1:] for w in c.counts if w.startswith(prefix)}
        extra = []
        for word in self._unigram_ranked:
            if len(extra) == k:
                break
            if word not in union and word.startswith(prefix):
                extra.append(word)
        scored = [(w, self._score(w, components)) for w in (*union, *extra)]
        return heapq.nsmallest(k, scored, key=lambda item: (-item[1], item[0]))

    def dense_distribution(self, context: Sequence[str]) -> dict[str, float]:
        """Oracle: the probability of every vocabulary word (for verification only)."""
        components = self.components(context)
        return {word: self._score(word, components) for word in self._unigram}
