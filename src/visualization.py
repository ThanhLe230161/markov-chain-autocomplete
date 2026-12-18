"""Descriptive Phase 3 plots from supplied counts and models."""

from collections import Counter
from collections.abc import Sequence
from itertools import accumulate
import math
from pathlib import Path

from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch

from src import markov as m
from src.data_loader import PROJECT_ROOT

DPI = 150
FIGURES_DIR = PROJECT_ROOT / "results/figures"


def figure(width: float = 8, height: float = 5) -> Figure:
    """Create an independent figure with enough room for tick labels."""
    return Figure(figsize=(width, height), dpi=DPI, layout="constrained")


def save_figure(fig: Figure, name: str, directory: Path = FIGURES_DIR) -> Figure:
    """Publish a Phase 3 PNG atomically and return it for display."""
    if Path(name).name != name or not name.startswith("markov_") or not name.endswith(".png"):
        raise ValueError("Use a markov_*.png basename for Phase 3 figures")
    with m.atomic_file(PROJECT_ROOT / directory / name) as out:
        fig.savefig(out, format="png", dpi=DPI)
    return fig


def top_words(vocab: Counter) -> Figure:
    """Plot the 20 most frequent words in deterministic rank order."""
    fig = figure()
    ax = fig.subplots()
    words, counts = zip(*reversed(m.ordered_counts(vocab)[:20]))
    ax.barh(words, counts, color=colormaps["viridis"](.4))
    ax.set(title="Most frequent training words", xlabel="Token count", ylabel="Word")
    return fig


def rank_frequency(vocab: Counter) -> Figure:
    """Plot observed frequency and a reciprocal-rank reference."""
    counts = sorted(vocab.values(), reverse=True)
    ranks = range(1, len(counts)+1)
    fig = figure()
    ax = fig.subplots()
    ax.loglog(ranks, counts, label="Training vocabulary")
    ax.loglog(ranks, [counts[0]/r for r in ranks], "--", label="Rank-1 count / rank")
    ax.set(xlabel="Vocabulary rank", ylabel="Token count", title="Word frequency by rank")
    ax.legend()
    return fig


def frequency_coverage(vocab: Counter) -> Figure:
    """Show count buckets and cumulative coverage of ranked vocabulary."""
    fig = figure(12, 4.5)
    left, right = fig.subplots(1, 2)
    buckets = Counter(min(n, 21) for n in vocab.values())
    xs = range(1, 22)
    left.bar(xs, [buckets[i] for i in xs], color=colormaps["viridis"](.45))
    left.set_xticks([1, 5, 10, 15, 20, 21], ["1", "5", "10", "15", "20", ">20"], rotation=45)
    total = vocab.total()
    rare = sum(i*buckets[i] for i in range(1, 5))
    left.text(.96, .96, f"Token share\nHapax: {buckets[1]/total:.2%}\nCount <5: {rare/total:.2%}",
              transform=left.transAxes, ha="right", va="top")
    left.set(title="Vocabulary by frequency", xlabel="Occurrences per word", ylabel="Word types")
    counts = sorted(vocab.values(), reverse=True)
    right.semilogx(range(1, len(counts)+1), [n/total for n in accumulate(counts)])
    right.set(title="Cumulative token coverage", xlabel="Vocabulary rank", ylabel="Share of tokens")
    return fig


def model_growth(orders: dict) -> Figure:
    """Compare sparse model sizes and token event totals on a log scale."""
    fig = figure()
    ax = fig.subplots()
    for i, key in enumerate(("contexts", "unique_transitions", "total_transitions")):
        ax.bar([int(k)+(i-1)*.24 for k in orders], [s[key] for s in orders.values()],
               .24, label=key.replace("_", " "), color=colormaps["viridis"](.15+i*.32))
    ax.set(title="Observed model size", xlabel="Order", ylabel="Count (log scale)", yscale="log")
    ax.set_xticks(list(map(int, orders)))
    ax.legend()
    return fig


def sparsity(orders: dict) -> Figure:
    """Compare the fractions of singleton-count and single-successor contexts."""
    fig = figure()
    ax = fig.subplots()
    for i, (key, label) in enumerate((("contexts_observed_once", "Observed once"),
                                      ("contexts_with_single_successor", "One successor"))):
        ax.bar([int(k)+(i-.5)*.35 for k in orders],
               [s[key]/max(1, s["contexts"]) for s in orders.values()], .35,
               label=label, color=colormaps["viridis"](.25+i*.45))
    ax.set_xticks(list(map(int, orders)))
    ax.set(title="Context sparsity (order 0 has one empty context)", xlabel="Order",
           ylabel="Share of observed contexts", ylim=(0, 1))
    ax.legend()
    return fig


def heat_rows(model: m.MarkovModel, words: Sequence[str], other: bool) -> list[list[float]]:
    """Project full MLE rows, leaving terminal rows blank (NaN)."""
    rows = []
    for word in words:
        distribution = m.get_transition_probabilities(model, [word])
        row = [distribution.get(w, 0.) for w in words]
        if other:
            row.append(max(0., 1 - math.fsum(row)))
        if distribution and abs(math.fsum(row)-1) > m.TOLERANCE:
            raise ValueError(f"Incomplete heat-map row for {word!r}")
        rows.append(row if distribution else [math.nan]*len(row))
    return rows


def heat_map(model: m.MarkovModel, vocab: Counter, real: bool = False) -> Figure:
    """Render complete toy or top-15 training rows with the full MLE denominator."""
    words = [w for w, _ in m.ordered_counts(vocab)]
    if real:
        words = words[:15]
    rows = heat_rows(model, words, real)
    fig = figure(10 if real else 8, 7)
    ax = fig.subplots()
    img = ax.imshow(rows, cmap=colormaps["viridis"].with_extremes(bad="#dddddd"), vmin=0, vmax=1)
    ax.set_xticks(range(len(rows[0])), words + (["(other)"] if real else []), rotation=55, ha="right")
    ax.set_yticks(range(len(words)), words)
    ax.set(xlabel="Successor", ylabel="Context word",
           title="Order-1 MLE • " + ("top 15 training words" if real else "toy sentences"))
    if not real:
        for i, row in enumerate(rows):
            for j, p in enumerate(row):
                if math.isfinite(p):
                    ax.text(j, i, f"{p:.2f}", ha="center", va="center", color="black" if p>.55 else "white")
    fig.colorbar(img, ax=ax, label="Conditional probability")
    return fig


def state_diagram(model: m.MarkovModel) -> Figure:
    """Draw observed toy contexts and shifted successor states on a circle."""
    edges = [(c, m.next_state(c, w), p) for c in model
             for w, p in m.get_transition_probabilities(model, c).items()]
    nodes = sorted(set(model) | {target for _, target, _ in edges})
    positions = {node: (math.cos(i*math.tau/len(nodes)), math.sin(i*math.tau/len(nodes)))
                 for i, node in enumerate(nodes)}
    fig = figure(9, 8)
    ax = fig.subplots()
    for source, target, p in edges:
        x, y = positions[source]
        u, v = positions[target]
        bend = .17
        arrow = FancyArrowPatch((x, y), (u, v), connectionstyle=f"arc3,rad={bend}",
                                arrowstyle="-|>", mutation_scale=14, shrinkA=29, shrinkB=29,
                                color=colormaps["viridis"](.35))
        ax.add_patch(arrow)
        ax.text((x+u+bend*(v-y))/2, (y+v-bend*(u-x))/2, f"{p:.2g}", fontsize=10,
                ha="center", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    for node, (x, y) in positions.items():
        ax.add_patch(Circle((x, y), .14, facecolor="#d4eee8" if node in model else "#eeeeee",
                            edgecolor="#334455", linestyle="solid" if node in model else "dashed"))
        label = node[0] if model.order == 1 else "(" + ",\n".join(node) + ")"
        ax.text(x, y, label, ha="center", va="center", fontsize=9)
    ax.set(aspect="equal", xlim=(-1.22, 1.22), ylim=(-1.22, 1.22),
           title=f"Toy order-{model.order} transitions • dashed nodes have no outgoing edges")
    ax.set_axis_off()
    return fig


def suffix_distributions(models: Sequence[m.MarkovModel]) -> Figure:
    """Display suffix-conditioned MLEs for the highest-frequency order-3 context."""
    context = min(models[3], key=lambda c: (-models[3][c].total(), c))
    fig = figure(12, 4.5)
    for k, ax in enumerate(fig.subplots(1, 3, sharex=True), 1):
        suffix = context[-k:]
        distribution = m.get_transition_probabilities(models[k], suffix)
        pairs = sorted(distribution.items(), key=lambda pair: (-pair[1], pair[0]))[:8]
        words, probs = zip(*reversed(pairs))
        ax.barh(words, probs, color=colormaps["viridis"](.16*k))
        ax.set(title=f"Order {k}: {' '.join(suffix)}", xlabel="MLE probability", ylabel="Successor")
    fig.suptitle("Successor probabilities across nested contexts")
    return fig
