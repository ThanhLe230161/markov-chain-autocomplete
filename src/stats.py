"""Article clusters, the paired cluster bootstrap and the model-selection rule (Phase 5).

Bootstrap method: articles are the resampling unit. Each replicate draws as
many articles as there are, with replacement, using ``random.Random(seed)``;
every configuration is scored on the *same* drawn articles (paired). Metrics
are recomputed from per-article tallies (n, hits@1, hits@3, hits@5,
reciprocal-rank sum). Intervals are percentile intervals at 2.5 and 97.5,
using linear interpolation between order statistics at position
``p/100 * (R - 1)``. Articles are treated as independent; with few articles
the intervals are wide. No p-values are computed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import random

from src.evaluation import FAMILY_RANK
from src.preprocessing import HEADING_RE, is_heading

PERCENTILES = (2.5, 97.5)


def is_article_heading(row: str) -> bool:
    """True for a level-1 WikiText heading (``' = Title = '``), not deeper sections."""
    return is_heading(row) and HEADING_RE.match(row.rstrip("\n")).group(1).count("=") == 1


def article_ids(raw_rows: Sequence[str]) -> list[int]:
    """Article index of every raw row; rows before the first article heading get -1."""
    ids, current = [], -1
    for row in raw_rows:
        if is_article_heading(row):
            current += 1
        ids.append(current)
    return ids


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolation percentile of sorted ``values`` at ``p`` (0-100)."""
    ordered = sorted(values)
    position = p / 100 * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _metrics(rows: Sequence[Sequence[float]], drawn: Sequence[int]) -> tuple[float, float, float]:
    n = h1 = h3 = rr = 0
    for i in drawn:
        row = rows[i]
        n += row[0]
        h1 += row[1]
        h3 += row[2]
        rr += row[4]
    return h1 / n, h3 / n, rr / n


def paired_bootstrap(clusters: Mapping[str, Mapping[int, Sequence[float]]],
                     comparisons: Sequence[tuple[str, str]], replications: int, seed: int) -> dict:
    """Percentile CIs for Top-1, Top-3 and MRR@5 per config, and for paired differences (a - b).

    Args:
        clusters: ``{config_id: {cluster_id: [n, h1, h3, h5, rr_sum]}}``; all configs
            must share the same cluster ids (same samples).
        comparisons: ``(a, b)`` config pairs; the difference is ``a - b``.
        replications: Number of bootstrap replicates (>= 1).
        seed: Seed for ``random.Random``.
    """
    ids = sorted(next(iter(clusters.values())))
    if any(sorted(c) != ids for c in clusters.values()):
        raise ValueError("All configurations must have the same clusters")
    rows = {cid: [c[i] for i in ids] for cid, c in clusters.items()}
    rng = random.Random(seed)
    draws = {cid: [] for cid in rows}
    for _ in range(replications):
        drawn = [rng.randrange(len(ids)) for _ in ids]
        for cid, data in rows.items():
            draws[cid].append(_metrics(data, drawn))
    names = ("top1", "top3", "mrr5")

    def interval(values: list[float]) -> list[float]:
        return [percentile(values, p) for p in PERCENTILES]

    configs = {cid: {name: interval([d[j] for d in values]) for j, name in enumerate(names)}
               for cid, values in draws.items()}
    differences = [dict(a=a, b=b, **{name: interval([x[j] - y[j] for x, y in zip(draws[a], draws[b])])
                                     for j, name in enumerate(names)})
                   for a, b in comparisons]
    return dict(clusters=len(ids), replications=replications, seed=seed, percentiles=list(PERCENTILES),
                configs=configs, differences=differences)


def selection_key(row: Mapping) -> tuple:
    """Rule: most Top-3 hits, higher MRR@5, simpler family, lower order, config id."""
    return (-row["top3_hits"], -row["rr_sum"], FAMILY_RANK[row["family"]], row["max_order"], row["config_id"])


def select(rows: Sequence[Mapping]) -> Mapping:
    """The row ranked first by :func:`selection_key`."""
    return min(rows, key=selection_key)
