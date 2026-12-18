"""Inline figures for the Phase 4 prediction engine (never saved to disk).

Each helper takes engine results (or measured latencies) and returns a
matplotlib ``Figure``; nothing here loads data or queries models. Figures are
built with ``Figure`` directly, not ``pyplot``, so they are only displayed when
:func:`show` is called, and therefore appear exactly once. The status colours
come from the colourblind-safe Okabe-Ito palette.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from src.prediction import PredictionResult

STATUS_COLORS = {"selected": "#0072B2", "ok": "#0072B2", "unseen_context": "#E69F00",
                 "insufficient_context": "#BBBBBB", "no_prefix_match": "#D55E00",
                 "no_candidates": "#000000"}
MATCH_COLOR, OTHER_COLOR, REST_COLOR = "#009E73", "#56B4E9", "#DDDDDD"
STRATEGY_COLORS = {"strict": "#CC79A7", "backoff": "#0072B2"}


def show(fig: Figure, display: Callable[[Figure], object] | None = None) -> None:
    """Display a figure once (IPython ``display`` by default); it is never saved."""
    if display is None:
        from IPython.display import display
    display(fig)


def _context_label(context: Sequence[str] | None) -> str:
    if context is None:
        return "-"
    return " ".join(context) if context else "(empty)"


def backoff_trace(result: PredictionResult) -> Figure:
    """Which contexts did backoff try, and which one supplied the suggestions?"""
    fig = Figure(figsize=(8, 0.8 + 0.7 * len(result.attempts)), layout="constrained")
    ax = fig.add_subplot()
    for y, attempt in enumerate(result.attempts):
        ax.barh(y, 1, color=STATUS_COLORS[attempt.status], edgecolor="white")
        text = f"order {attempt.order}: '{_context_label(attempt.context)}' -> {attempt.status}"
        if attempt.status == "selected":
            top = ", ".join(f"{s.word} {s.probability:.1%}" for s in result.suggestions[:3])
            text += f"  (C(s)={result.context_count:,}; {top})"
        ax.text(0.02, y, text, va="center", fontsize=9)
    ax.set_yticks(range(len(result.attempts)), [f"try {i + 1}" for i in range(len(result.attempts))])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_xlim(0, 1)
    ax.set_ylabel("attempt (highest order first)")
    ax.set_title(f"Backoff trace for '{result.input_text}' (requested order {result.requested_order})")
    _status_legend(ax, {a.status for a in result.attempts})
    return fig


def _status_legend(ax, statuses: set[str]) -> None:
    handles = [Patch(color=STATUS_COLORS[s], label=s) for s in STATUS_COLORS if s in statuses]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)


def strict_vs_backoff(strict: Sequence[PredictionResult], backoff: Sequence[PredictionResult]) -> Figure:
    """For one input and each requested order, which order actually answered under each strategy?"""
    fig = Figure(figsize=(10, 4), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, results, name in zip(axes, (strict, backoff), ("strict", "backoff")):
        for r in results:
            x = r.requested_order
            ax.scatter(x, x, s=160, facecolors="none", edgecolors="#555555", linewidths=1.5, zorder=3)
            if r.used_order is None:
                ax.scatter(x, -0.7, marker="X", s=120, color=STATUS_COLORS[r.status], zorder=3)
                ax.annotate(r.status.replace("_", "\n"), (x, -0.7), xytext=(0, -24),
                            textcoords="offset points", ha="center", fontsize=7)
                continue
            if r.used_order != x:
                ax.annotate("", (x, r.used_order), xytext=(x, x),
                            arrowprops=dict(arrowstyle="->", color=STRATEGY_COLORS[name]))
            ax.scatter(x, r.used_order, s=90, color=STRATEGY_COLORS[name], zorder=4)
            top = r.suggestions[0]
            ax.annotate(f"{top.word}\n{top.probability:.1%}", (x, r.used_order), xytext=(8, -4),
                        textcoords="offset points", fontsize=7)
        top_order = max(r.requested_order for r in results)
        ax.set_xticks(range(top_order + 1))
        ax.set_yticks(range(-1, top_order + 1), ["none", *map(str, range(top_order + 1))])
        ax.set_xlim(-0.5, top_order + 0.9)
        ax.set_ylim(-1.6, top_order + 0.6)
        ax.set_xlabel("requested order")
        ax.set_title(name)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("used order (hollow = requested)")
    fig.suptitle(f"Strict vs backoff for '{strict[0].input_text}': requested vs used order, top-1 word")
    return fig


def top_k_probabilities(result: PredictionResult) -> Figure:
    """How much of the selected context's probability mass do the top-k words cover?"""
    shown = [(s.word, s.probability, s.count) for s in result.suggestions]
    rest = 1 - sum(p for _, p, _ in shown)
    labels = [w for w, _, _ in shown] + ["all other successors"]
    values = [p for _, p, _ in shown] + [rest]
    fig = Figure(figsize=(8, 0.9 + 0.45 * len(labels)), layout="constrained")
    ax = fig.add_subplot()
    ax.barh(range(len(labels)), values, color=[OTHER_COLOR] * len(shown) + [REST_COLOR])
    for y, (_, p, count) in enumerate(shown):
        ax.text(p, y, f"  {count:,}/{result.context_count:,} = {p:.2%}", va="center", fontsize=8)
    ax.text(rest, len(shown), f"  {rest:.2%} (not shown, not redistributed)", va="center", fontsize=8)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.45 * max(values))
    ax.set_xlabel("P(w | s) = C(s, w) / C(s)")
    ax.set_title(f"Top-{len(shown)} after '{_context_label(result.context_used)}' "
                 f"(order {result.used_order}, C(s) = {result.context_count:,})")
    return fig


def prefix_filter(unfiltered: PredictionResult, completed: PredictionResult) -> Figure:
    """Which successors survive the prefix filter, and do they keep their original probabilities?"""
    if unfiltered.context_used != completed.context_used:
        raise ValueError("Both results must come from the same selected context")
    prefix = completed.normalized_prefix
    fig = Figure(figsize=(10, 4.5), layout="constrained")
    left, right = fig.subplots(1, 2, sharex=True)
    for ax, suggestions, title in ((left, unfiltered.suggestions, f"top {len(unfiltered.suggestions)} successors"),
                                   (right, completed.suggestions, f"successors starting with '{prefix}'")):
        colors = [MATCH_COLOR if s.word.startswith(prefix) else OTHER_COLOR for s in suggestions]
        ax.barh([s.word for s in suggestions], [s.probability for s in suggestions], color=colors)
        ax.invert_yaxis()
        ax.set_xlabel("original P(w | s) (not renormalized)")
        ax.set_title(title, fontsize=10)
    left.set_ylabel("word")
    total = sum(s.probability for s in completed.suggestions)
    right.text(0.98, 0.02, f"sum shown = {total:.2%}", transform=right.transAxes, ha="right", fontsize=8)
    left.legend(handles=[Patch(color=MATCH_COLOR, label=f"matches '{prefix}'"),
                         Patch(color=OTHER_COLOR, label="no match")], fontsize=8, loc="lower right")
    fig.suptitle(f"Prefix filtering after '{_context_label(completed.context_used)}' "
                 f"(order {completed.used_order}, C(s) = {completed.context_count:,})")
    return fig


def status_matrix(strict: Mapping[str, Sequence[PredictionResult]],
                  backoff: Mapping[str, Sequence[PredictionResult]]) -> Figure:
    """For each demo query and order, did strict answer, and which order did backoff use?"""
    queries = list(strict)
    orders = [r.requested_order for r in strict[queries[0]]]
    statuses = list(STATUS_COLORS)[1:]
    fig = Figure(figsize=(10, 1.4 + 0.45 * len(queries)), layout="constrained")
    left, right = fig.subplots(1, 2, sharey=True)
    grid = [[statuses.index(r.status) for r in strict[q]] for q in queries]
    left.imshow(grid, cmap=ListedColormap([STATUS_COLORS[s] for s in statuses]),
                vmin=-0.5, vmax=len(statuses) - 0.5, aspect="auto")
    used = [[-1 if r.used_order is None else r.used_order for r in backoff[q]] for q in queries]
    right.imshow(used, cmap="cividis", vmin=-1, vmax=max(orders), aspect="auto")
    for i, q in enumerate(queries):
        for j, r in enumerate(backoff[q]):
            right.text(j, i, "-" if r.used_order is None else f"used {r.used_order}", ha="center",
                       va="center", fontsize=8, color="white" if (r.used_order or 0) < max(orders) / 2 else "black")
    for ax, title in ((left, "strict: status"), (right, "backoff: used order")):
        ax.set_xticks(range(len(orders)), orders)
        ax.set_xlabel("requested order")
        ax.set_title(title, fontsize=10)
    left.set_yticks(range(len(queries)), queries)
    left.set_ylabel("demo query")
    present = {r.status for q in queries for r in strict[q]}
    fig.legend(handles=[Patch(color=STATUS_COLORS[s], label=s) for s in statuses if s in present],
               loc="outside lower center", ncol=len(present), fontsize=8, frameon=False)
    fig.suptitle("Query x order outcomes (fixed demo queries)")
    return fig


def latency(latencies: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]]) -> Figure:
    """How long does one query take per order, strategy and mode on this machine?"""
    modes = list(latencies)
    fig = Figure(figsize=(10, 3.8), layout="constrained")
    axes = fig.subplots(1, len(modes), sharey=True, squeeze=False)[0]
    width = 0.38
    for ax, mode in zip(axes, modes):
        for i, (strategy, per_order) in enumerate(latencies[mode].items()):
            orders = sorted(per_order, key=int)
            xs = [int(k) + (i - 0.5) * width for k in orders]
            ax.bar(xs, [per_order[k]["median"] for k in orders], width, color=STRATEGY_COLORS[strategy],
                   label=f"{strategy} median")
            ax.scatter(xs, [per_order[k]["p95"] for k in orders], marker="_", s=200, color="black",
                       zorder=3, label="p95" if i == 0 else None)
        ax.set_xticks(sorted(map(int, orders)))
        ax.set_xlabel("requested order")
        ax.set_title(mode.replace("_", " "), fontsize=10)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("latency per query (ms, log scale)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Measured query latency (environment-specific, not a guarantee)")
    return fig
