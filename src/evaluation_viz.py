"""Phase 5 figures built from the precomputed ``evaluation_summary.json``.

Every helper returns ``(Figure, facts)``: the figure for inline display
(through :func:`src.prediction_viz.show`) and a small dict of the numbers it
plots, for the notebook's "Key numbers" tables. Figures are never saved.
Colours follow one Okabe-Ito palette: strict, backoff and interpolation keep
the same colour in every figure.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

from src.prediction_viz import STRATEGY_COLORS

FAMILY_COLORS = {"strict": STRATEGY_COLORS["strict"], "backoff": STRATEGY_COLORS["backoff"],
                 "interpolation": "#009E73"}
K_COLORS = {"top1": "#56B4E9", "top3": "#0072B2", "top5": "#003F63"}
CATEGORY_COLORS = {"oov_target": "#E69F00", "no_distribution": "#999999", "unseen_transition": "#CC79A7",
                   "ranking": "#0072B2"}
ORDER_COLORS = {"0": "#999999", "1": "#56B4E9", "2": "#0072B2", "3": "#003F63", "none": "#E69F00"}
BUCKET_COLORS = {"1": "#E69F00", "2-4": "#F0E442", "5-19": "#56B4E9", ">=20": "#0072B2"}
FAMILIES = ("strict", "backoff", "interpolation")


def _pct(value: float) -> float:
    return round(100 * value, 2)


def validation_configs(summary: Mapping) -> dict[str, dict]:
    """All validation per-config results, in family order."""
    val = summary["deterministic"]["validation"]
    return {cid: r for f in FAMILIES for cid, r in val.get(f, {}).get("configs", {}).items()}


def _figure(width: float = 8.0, height: float = 4.2, ncols: int = 1) -> tuple[Figure, list]:
    fig = Figure(figsize=(width, height), layout="constrained")
    axes = fig.subplots(1, ncols, squeeze=False)[0]
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    return fig, list(axes)


def strict_accuracy(summary: Mapping) -> tuple[Figure, dict]:
    """Q1: how does next-word accuracy change with the Markov order under strict prediction?"""
    rows = {cid: r for cid, r in validation_configs(summary).items() if r["family"] == "strict"}
    fig, (ax,) = _figure()
    width = 0.26
    for j, key in enumerate(("top1", "top3", "top5")):
        xs = [i + (j - 1) * width for i in range(len(rows))]
        bars = ax.bar(xs, [_pct(r[key]) for r in rows.values()], width, color=K_COLORS[key],
                      label=key.replace("top", "Top-"))
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=1)
    ax.set_xticks(range(len(rows)), [f"{cid}\n(order {r['max_order']})" for cid, r in rows.items()])
    ax.set_ylabel("Accuracy on validation samples (%)")
    ax.set_title("Strict prediction: Top-k accuracy by Markov order")
    ax.legend(frameon=False)
    return fig, {cid: dict(top1_pct=_pct(r["top1"]), top3_pct=_pct(r["top3"]), top5_pct=_pct(r["top5"]),
                           mrr5=round(r["mrr5"], 4)) for cid, r in rows.items()}


def coverage_by_order(summary: Mapping) -> tuple[Figure, dict]:
    """Q2: how often is the context observed, and how often does each strategy return anything?"""
    rows = validation_configs(summary)
    orders = range(4)
    strict = [rows[f"M{k}"] for k in orders]
    backoff = [rows[f"M0"]] + [rows[f"B{k}"] for k in range(1, 4)]
    fig, (ax,) = _figure()
    ax.plot(orders, [_pct(r["context_coverage"]) for r in strict], "o-", color=FAMILY_COLORS["strict"],
            label="Context coverage (= strict suggestion coverage)")
    ax.plot(orders, [_pct(r["suggestion_coverage"]) for r in backoff], "s--", color=FAMILY_COLORS["backoff"],
            label="Backoff suggestion coverage")
    for k, r in zip(orders, strict):
        ax.annotate(f"{_pct(r['context_coverage']):.1f}", (k, _pct(r["context_coverage"])),
                    textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)
    ax.set_xticks(list(orders), [f"order {k}" for k in orders])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Share of validation samples (%)")
    ax.set_title("Data sparsity: observed contexts fall sharply with the order")
    ax.legend(frameon=False, loc="lower left")
    return fig, {f"order {k}": dict(context_coverage_pct=_pct(s["context_coverage"]),
                                    backoff_suggestion_coverage_pct=_pct(b["suggestion_coverage"]))
                 for k, s, b in zip(orders, strict, backoff)}


def strict_vs_backoff(summary: Mapping) -> tuple[Figure, dict]:
    """Q3: how much does backoff add over strict prediction at each order?"""
    rows = validation_configs(summary)
    fig, (ax,) = _figure()
    width, facts = 0.38, {}
    for i, k in enumerate((1, 2, 3)):
        s, b = rows[f"M{k}"], rows[f"B{k}"]
        ax.bar(i - width / 2, _pct(s["top3"]), width, color=FAMILY_COLORS["strict"], label="strict" if i == 0 else None)
        ax.bar(i + width / 2, _pct(b["top3"]), width, color=FAMILY_COLORS["backoff"],
               label="backoff" if i == 0 else None)
        diff = _pct(b["top3"] - s["top3"])
        ax.annotate(f"+{diff:.1f} pp", (i + width / 2, _pct(b["top3"])), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=8)
        facts[f"order {k}"] = dict(strict_top3_pct=_pct(s["top3"]), backoff_top3_pct=_pct(b["top3"]),
                                   difference_pp=diff,
                                   relative_improvement_pct=_pct((b["top3_hits"] - s["top3_hits"]) / s["top3_hits"])
                                   if s["top3_hits"] else None,
                                   coverage_gain_pp=_pct(b["suggestion_coverage"] - s["suggestion_coverage"]))
    ax.set_xticks(range(3), ["order 1", "order 2", "order 3"])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.set_ylabel("Top-3 accuracy on validation (%)")
    ax.set_title("Strict vs backoff Top-3 accuracy (labels: backoff minus strict)")
    ax.legend(frameon=False, ncols=2, loc="upper right")
    return fig, facts


def backoff_usage(summary: Mapping) -> tuple[Figure, dict]:
    """Q4: which order actually answers under backoff?"""
    rows = {cid: r for cid, r in validation_configs(summary).items() if r["family"] == "backoff"}
    fig, (ax,) = _figure(height=3.4)
    facts = {}
    for i, (cid, r) in enumerate(rows.items()):
        left, n = 0.0, r["n_samples"]
        for order in sorted(r["used_orders"], reverse=True):
            share = _pct(r["used_orders"][order] / n)
            ax.barh(i, share, left=left, color=ORDER_COLORS[order], label=f"order {order}" if i == len(rows) - 1 else None)
            if share >= 6:
                ax.text(left + share / 2, i, f"{share:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if order in ("2", "3") else "black")
            left += share
        facts[cid] = {f"answered by order {o}_pct": _pct(c / n) for o, c in sorted(r["used_orders"].items())}
        facts[cid]["backoff_frequency_pct"] = _pct(1 - r["used_orders"].get(str(r["max_order"]), 0) / n)
    ax.set_yticks(range(len(rows)), list(rows))
    ax.set_xlabel("Share of validation samples (%)")
    ax.set_title("Backoff: order that supplied the suggestions")
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    return fig, facts


def interpolation_grid(summary: Mapping, selected: str | None) -> tuple[Figure, dict]:
    """Q5: which interpolation weights work best, and how sensitive is accuracy to them?"""
    rows = {cid: r for cid, r in validation_configs(summary).items() if r["family"] == "interpolation"}
    fig, (a1, a2) = _figure(width=9.5, ncols=2)
    labels = list(rows)
    colors = [FAMILY_COLORS["interpolation"] if cid == selected else "#A6D8C8" for cid in labels]
    a1.barh(labels, [_pct(r["top3"]) for r in rows.values()], color=colors)
    a1.set_xlabel("Top-3 accuracy (%)")
    a1.set_xlim(min(_pct(r["top3"]) for r in rows.values()) - 2, max(_pct(r["top3"]) for r in rows.values()) + 1)
    a1.invert_yaxis()
    a2.barh(labels, [r["mrr5"] for r in rows.values()], color=colors)
    a2.set_xlabel("MRR@5")
    a2.set_xlim(min(r["mrr5"] for r in rows.values()) - 0.01, max(r["mrr5"] for r in rows.values()) + 0.005)
    a2.invert_yaxis()
    a2.set_yticklabels([])
    fig.suptitle(f"Interpolation weight grid on validation (dark bar = selected: {selected})")
    return fig, {cid: dict(weights=[round(w, 3) for w in r["weights"]], top3_pct=_pct(r["top3"]),
                           mrr5=round(r["mrr5"], 4)) for cid, r in rows.items()}


def perplexity(summary: Mapping) -> tuple[Figure, dict]:
    """Q6: which models assign a usable probability to every in-vocabulary target?"""
    rows = validation_configs(summary)
    fig, (ax,) = _figure(width=9)
    labels, values, colors, facts = [], [], [], {}
    for cid, r in rows.items():
        facts[cid] = dict(status=r["ppl_iv_status"], ppl_iv=round(r["ppl_iv"], 1) if r["ppl_iv"] else None,
                          abstain=r["abstain_iv"], zero=r["zero_iv"])
        labels.append(cid)
        values.append(r["ppl_iv"] or 0)
        colors.append(FAMILY_COLORS[r["family"]])
    bars = ax.bar(labels, values, color=colors)
    for bar, cid in zip(bars, labels):
        status = facts[cid]["status"]
        text = f"{facts[cid]['ppl_iv']:.0f}" if status == "finite" else status
        ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()), textcoords="offset points",
                    xytext=(0, 2), ha="center", fontsize=7, rotation=90 if status != "finite" else 0)
    ax.set_ylabel("Perplexity on in-vocabulary targets (P_iv)")
    ax.set_title("Perplexity on in-vocabulary targets (labels: value, or why it is not finite)")
    ax.tick_params(axis="x", rotation=45)
    return fig, facts


def learning_curve(summary: Mapping) -> tuple[Figure, dict]:
    """Q7: how do accuracy, coverage and OOV rate change with the amount of training text?"""
    sizes = sorted(summary["deterministic"]["validation"]["training-size"]["sizes"].values(),
                   key=lambda s: s["actual_tokens"])
    tokens = [s["actual_tokens"] for s in sizes]
    fig, (a1, a2) = _figure(width=10, ncols=2)
    styles = {"M1": ("o-", "#56B4E9"), "M2": ("o-", "#0072B2"), "M3": ("o-", "#003F63"),
              "B3": ("s--", FAMILY_COLORS["backoff"])}
    for cid, (style, color) in styles.items():
        a1.plot(tokens, [_pct(s["configs"][cid]["top3"]) for s in sizes], style, color=color, label=cid)
    a2.plot(tokens, [_pct(s["configs"]["M0"]["oov_rate"]) for s in sizes], "o-", color="#E69F00", label="OOV rate")
    for k, color in (("1", "#56B4E9"), ("3", "#003F63")):
        a2.plot(tokens, [_pct(s["configs"][f"M{k}"]["context_coverage"]) for s in sizes], "o-", color=color,
                label=f"order-{k} context coverage")
    for ax, ylabel in ((a1, "Top-3 accuracy (%)"), (a2, "Share of validation samples (%)")):
        ax.set_xscale("log")
        ax.set_xlabel("Training tokens (log scale)")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Learning curves on validation (nested training subsets)")
    return fig, {f"{s['actual_tokens']:,} tokens": dict(
        M1_top3_pct=_pct(s["configs"]["M1"]["top3"]), M3_top3_pct=_pct(s["configs"]["M3"]["top3"]),
        B3_top3_pct=_pct(s["configs"]["B3"]["top3"]), oov_pct=_pct(s["configs"]["M0"]["oov_rate"]),
        order3_coverage_pct=_pct(s["configs"]["M3"]["context_coverage"])) for s in sizes}


def prefix_completion(summary: Mapping, split: str = "validation") -> tuple[Figure, dict]:
    """Q8: how much does typing the first characters of a word help?"""
    det = summary["deterministic"][split]
    results = {cid: r for f in (*FAMILIES, "frozen") for cid, r in det.get(f, {}).get("configs", {}).items()}
    rows = det["prefix"]["rows"].values()
    fig, (ax,) = _figure()
    facts = {}
    for cid in dict.fromkeys(r["config_id"] for r in rows):
        sub = results[cid]["subset"]
        points = [(0, sub["top3_hits"] / sub["n"])] + [(r["prefix_len"], r["top3"]) for r in rows
                                                       if r["config_id"] == cid]
        family = results[cid]["family"]
        ax.plot([p for p, _ in points], [_pct(v) for _, v in points],
                "o-" if family == "strict" else "s--", color=FAMILY_COLORS[family],
                alpha=1.0 if family == "interpolation" else 0.4 + 0.2 * results[cid]["max_order"],
                label=cid)
        facts[cid] = {f"prefix {p}_top3_pct": _pct(v) for p, v in points}
    ax.set_xticks([0, 1, 2, 3], ["no prefix", "1 char", "2 chars", "3 chars"])
    ax.set_ylabel(f"Top-3 accuracy on targets >= {sub['min_chars']} chars (%)")
    ax.set_title(f"Partial-word completion ({split}, same target subset at every length)")
    ax.legend(frameon=False, ncols=2, fontsize=8)
    return fig, facts


def context_buckets(summary: Mapping) -> tuple[Figure, dict]:
    """Q9: how much evidence stands behind the observed contexts?"""
    orders = summary["deterministic"]["validation"]["coverage"]["orders"]
    fig, (ax,) = _figure(height=3.6)
    facts = {}
    for i, (k, row) in enumerate(orders.items()):
        left = 0.0
        for bucket, count in row["buckets"].items():
            share = _pct(count / row["n"])
            ax.barh(i, share, left=left, color=BUCKET_COLORS[bucket], label=f"C(s) {bucket}" if i == 0 else None)
            left += share
        facts[f"order {k}"] = dict(unseen_pct=_pct(1 - row["coverage"]),
                                   seen_1_to_4_times_pct=_pct(sum(c for b, c in row["buckets"].items()
                                                         if b in ("1", "2-4")) / row["n"]),
                                   **{f"C(s) {b}_pct": _pct(c / row["n"]) for b, c in row["buckets"].items()})
    ax.set_yticks(range(len(orders)), [f"order {k}" for k in orders])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of validation samples (%); the remainder is unseen contexts")
    ax.set_title("Context frequency C(s) of each validation sample's context")
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    return fig, facts


def error_categories(summary: Mapping, split: str = "validation") -> tuple[Figure, dict]:
    """Q10: why do the models miss (target outside the top 3)?"""
    configs = summary["deterministic"][split]["error-analysis"]["configs"]
    fig, (ax,) = _figure(height=3.6)
    facts = {}
    for i, (cid, e) in enumerate(configs.items()):
        left = 0.0
        for cat, count in e["categories_top3"].items():
            share = _pct(count / e["n_samples"])
            ax.barh(i, share, left=left, color=CATEGORY_COLORS[cat], label=cat if i == 0 else None)
            left += share
        facts[cid] = dict(error_rate_pct=_pct(e["errors_top3"] / e["n_samples"]),
                          **{f"{c}_pct": _pct(n / e["n_samples"]) for c, n in e["categories_top3"].items()})
    ax.set_yticks(range(len(configs)), list(configs))
    ax.set_xlabel(f"Share of {split} samples (%)")
    ax.set_title(f"Top-3 errors by cause ({split})")
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8)
    return fig, facts


def unique_differences(differences: Sequence[Mapping]) -> list[Mapping]:
    """Drop b - a when a - b is already listed (the interval is its mirror image)."""
    seen, out = set(), []
    for d in differences:
        if (d["b"], d["a"]) not in seen:
            out.append(d)
        seen.add((d["a"], d["b"]))
    return out


def bootstrap_differences(summary: Mapping, split: str = "validation") -> tuple[Figure, dict]:
    """Q11: how uncertain are the Top-3 differences, given that articles vary?"""
    boot = summary["deterministic"][split]["bootstrap"]
    estimates = boot["estimates"]
    diffs = unique_differences(boot["differences"])
    fig, (ax,) = _figure(height=0.36 * len(diffs) + 1.4)
    facts = {}
    for i, d in enumerate(diffs):
        point = _pct(estimates[d["a"]]["top3"] - estimates[d["b"]]["top3"])
        low, high = (_pct(v) for v in d["top3"])
        ax.errorbar(point, i, xerr=[[point - low], [high - point]], fmt="o", color="#0072B2", capsize=3)
        facts[f"{d['a']} - {d['b']}"] = dict(difference_pp=point, ci_low_pp=low, ci_high_pp=high)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(range(len(diffs)), [f"{d['a']} - {d['b']}" for d in diffs], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Top-3 difference (percentage points), 95% percentile interval")
    ax.set_title(f"Paired cluster bootstrap over {boot['clusters']} articles ({split}, "
                 f"{boot['replications']} replications)")
    return fig, facts


def latency_tradeoff(summary: Mapping, sizes: Mapping[str, int]) -> tuple[Figure, dict]:
    """Q12: what does extra accuracy cost in query time and model size?"""
    rows = validation_configs(summary)
    timing = summary["run"]["validation"]["latency"]
    fig, (a1, a2) = _figure(width=10, ncols=2)
    facts = {}
    for cid, r in rows.items():
        color = FAMILY_COLORS[r["family"]]
        a1.scatter(timing[cid]["median_ms"], _pct(r["top3"]), color=color, s=30)
        a2.scatter(sizes[cid] / 1e6, _pct(r["top3"]), color=color, s=30)
        if r["family"] != "interpolation" or cid.endswith("moderate"):
            a1.annotate(cid, (timing[cid]["median_ms"], _pct(r["top3"])), fontsize=7, xytext=(3, 2),
                        textcoords="offset points")
        facts[cid] = dict(median_ms=round(timing[cid]["median_ms"], 3), p95_ms=round(timing[cid]["p95_ms"], 3),
                          model_mb=round(sizes[cid] / 1e6, 2), top3_pct=_pct(r["top3"]))
    a1.set_xscale("log")
    a1.xaxis.set_minor_formatter(NullFormatter())
    a1.set_xlabel("Median warm query latency (ms, log scale; this machine)")
    a2.set_xlabel("Compressed model size (MB)")
    for ax in (a1, a2):
        ax.set_ylabel("Top-3 accuracy (%)")
    handles = [a1.scatter([], [], color=c, label=f) for f, c in FAMILY_COLORS.items()]
    a2.legend(handles=handles, frameon=False, loc="lower right")
    fig.suptitle("Accuracy vs cost (latency is environment-dependent and informational)")
    return fig, facts


def validation_vs_test(summary: Mapping) -> tuple[Figure, dict]:
    """Q13: do the frozen configurations keep their validation accuracy on unseen test text?"""
    val = validation_configs(summary)
    test = summary["deterministic"]["test"]["frozen"]["configs"]
    boot = summary["deterministic"]["test"]["bootstrap"]["configs"]
    fig, (ax,) = _figure()
    width, facts = 0.38, {}
    for i, cid in enumerate(test):
        v, t = _pct(val[cid]["top3"]), _pct(test[cid]["top3"])
        low, high = (_pct(x) for x in boot[cid]["top3"])
        ax.bar(i - width / 2, v, width, color="#A6A6A6", label="validation" if i == 0 else None)
        ax.bar(i + width / 2, t, width, color=FAMILY_COLORS[test[cid]["family"]],
               yerr=[[t - low], [high - t]], capsize=3, label="test (95% interval)" if i == 0 else None)
        facts[cid] = dict(validation_top3_pct=v, test_top3_pct=t, test_ci_pct=[low, high], change_pp=round(t - v, 2))
    ax.set_xticks(range(len(test)), list(test))
    ax.set_ylabel("Top-3 accuracy (%)")
    ax.set_title("Frozen configurations: validation vs test")
    ax.legend(frameon=False)
    return fig, facts


def all_figures(summary: Mapping, selected: str | None, sizes: Mapping[str, int]) -> Iterator[tuple[Figure, dict]]:
    """Every figure the summary can support, in notebook order (test figures only after the test run)."""
    yield strict_accuracy(summary)
    yield coverage_by_order(summary)
    yield strict_vs_backoff(summary)
    yield backoff_usage(summary)
    yield interpolation_grid(summary, selected)
    yield perplexity(summary)
    yield learning_curve(summary)
    yield prefix_completion(summary)
    yield context_buckets(summary)
    yield error_categories(summary)
    yield bootstrap_differences(summary)
    yield latency_tradeoff(summary, sizes)
    if "test" in summary["deterministic"]:
        yield validation_vs_test(summary)
        yield bootstrap_differences(summary, "test")
        yield error_categories(summary, "test")


def facts_markdown(facts: Mapping[str, Mapping]) -> str:
    """A Markdown "Key numbers" table: one row per key, one column per fact."""
    columns = list(dict.fromkeys(c for row in facts.values() for c in row))
    lines = ["| | " + " | ".join(c.replace("_", " ") for c in columns) + " |",
             "|---" * (len(columns) + 1) + "|"]
    for key, row in facts.items():
        lines.append(f"| {key} | " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    return "\n".join(lines)

