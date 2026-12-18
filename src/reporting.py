"""Result tables generated from ``evaluation_summary.json`` (Phase 5).

Writes the locked CSV files and ``error_analysis.json``, and the Markdown
tables of ``results/reports/phase5_evaluation_report.md``. Nothing here is
typed by hand: every number comes from the stored summary. CSV cells for
undefined or infinite values are empty and carry a status column; JSON uses
``null``. ``test_results.csv`` is write-once: a rerun must reproduce it exactly.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from collections.abc import Sequence
import io
import json
from pathlib import Path

from src.evaluation_viz import unique_differences
from src.experiments import (FAMILIES, Workspace, family_winners, log, model_bytes, summary_path, write_json,
                             write_text)

CONFIG_COLUMNS = ("config_id", "family", "strategy", "max_order", "weights", "split", "n_samples",
                  "top1_hits", "top3_hits", "top5_hits", "top1", "top3", "top5", "rr_sum", "mrr5",
                  "context_hits", "context_coverage", "suggestion_hits", "suggestion_coverage",
                  "oov_targets", "oov_rate", "ppl_all_status", "ppl_all", "h_all_bits", "ppl_iv_status",
                  "ppl_iv", "h_iv_bits", "n_iv", "abstain_iv", "zero_iv")
LATENCY_COLUMNS = ("latency_median_ms", "latency_mean_ms", "latency_p95_ms", "latency_queries")
SIZE_COLUMNS = ("model_bytes_compressed", "model_bytes_uncompressed")


class ReproductionError(RuntimeError):
    """Raised when a write-once result file would change."""


def cell(value: object) -> object:
    """CSV cell: empty for None, compact JSON for lists and dicts."""
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"))
    return value


def to_csv(rows: list[dict], columns: list[str]) -> str:
    """Render rows as CSV text with a fixed column order."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: cell(row.get(c)) for c in columns})
    return buffer.getvalue()


def config_rows(ws: Workspace, results: dict, split: str, run: dict | None, protocol_sha: str) -> list[dict]:
    """Per-config rows with model size and (if measured) latency columns."""
    rows = []
    for cid, r in results.items():
        row = dict(r, split=split, protocol_sha256=protocol_sha)
        sizes = model_bytes(ws, r["max_order"])
        row.update(model_bytes_compressed=sizes["compressed"], model_bytes_uncompressed=sizes["uncompressed"])
        if run and cid in run:
            t = run[cid]
            row.update(latency_median_ms=t["median_ms"], latency_mean_ms=t["mean_ms"], latency_p95_ms=t["p95_ms"],
                       latency_queries=t["n"])
        rows.append(row)
    return rows


def config_sizes(ws: Workspace, results: dict) -> dict[str, int]:
    """Compressed bytes of the model files each configuration needs (orders 0..max_order)."""
    return {cid: model_bytes(ws, r["max_order"])["compressed"] for cid, r in results.items()}


def write_result_files(ws: Workspace, summary: dict, config: dict, smoke: bool) -> None:
    """Regenerate every result file that the summary can already fill."""
    out = summary_path(ws, 1).parent if smoke else ws.metrics_dir
    det = summary["deterministic"]
    val, test = det.get("validation", {}), det.get("test", {})
    protocol_sha = config["protocol_sha256"]
    results = {}
    for name in FAMILIES:
        results.update(val.get(name, {}).get("configs", {}))
    latency = summary["run"].get("validation", {}).get("latency")
    if results:
        rows = config_rows(ws, results, "validation", latency, protocol_sha)
        columns = [*CONFIG_COLUMNS, *LATENCY_COLUMNS, *SIZE_COLUMNS, "protocol_sha256"]
        write_text(out / "validation_results.csv", to_csv(rows, columns))
        interp = [r for r in rows if r["family"] == "interpolation"]
        if interp:
            winner = family_winners(results).get("interpolation", {}).get("config_id")
            for r in interp:
                r["selected"] = r["config_id"] == winner
            write_text(out / "interpolation_results.csv", to_csv(interp, [*columns, "selected"]))
    coverage = [dict(split=s, order=int(k), **{x: v[x] for x in ("n", "observed", "coverage")},
                     **{f"count_{b}": n for b, n in v["buckets"].items()})
                for s, d in (("validation", val), ("test", test)) if "coverage" in d
                for k, v in d["coverage"]["orders"].items()]
    if coverage:
        write_text(out / "context_coverage_results.csv", to_csv(coverage, list(coverage[0])))
    prefix = prefix_rows(val, test)
    if prefix:
        write_text(out / "prefix_completion_results.csv", to_csv(prefix, list(PREFIX_COLUMNS)))
    if "training-size" in val:
        rows = learning_rows(val["training-size"]["sizes"],
                             summary["run"].get("validation", {}).get("training-size", {}).get("sizes", {}))
        write_text(out / "learning_curve_results.csv", to_csv(rows, list(rows[0])))
    errors = {s: d["error-analysis"]["configs"] for s, d in (("validation", val), ("test", test)) if "error-analysis" in d}
    if errors:
        write_json(out / "error_analysis.json", dict(protocol_sha256=protocol_sha,
                                                     config_sha256=config.get("config_sha256"), **errors))
    if "frozen" in test and not smoke:
        write_test_csv(ws, summary, config)


def write_test_csv(ws: Workspace, summary: dict, config: dict) -> None:
    """Check the write-once CSV before publishing any test rerun results."""
    results = summary["deterministic"]["test"]["frozen"]["configs"]
    rows = config_rows(ws, results, "test", None, config["protocol_sha256"])
    for row in rows:
        row["config_sha256"] = config["config_sha256"]
    columns = [*CONFIG_COLUMNS, *SIZE_COLUMNS, "protocol_sha256", "config_sha256"]
    write_once(ws.metrics_dir / "test_results.csv", to_csv(rows, columns))


def write_once(path: Path, text: str) -> None:
    """Create ``path``, or confirm an existing file is identical ("reproduced").

    Raises:
        ReproductionError: If the existing file differs (it is kept unchanged).
    """
    if path.exists():
        if path.read_text() != text:
            raise ReproductionError(f"{path.name} would change; the existing file is kept")
        log(f"{path.name}: reproduced (identical)")
        return
    write_text(path, text)


PREFIX_COLUMNS = ("split", "config_id", "family", "prefix_len", "subset", "n", "top1_hits", "top3_hits",
                  "top5_hits", "top1", "top3", "top5", "rr_sum", "mrr5", "completion_hits", "completion_coverage",
                  "mean_suggestions", "mean_latency_ms")


def prefix_rows(val: dict, test: dict) -> list[dict]:
    """Completion rows plus the like-for-like no-prefix baseline (prefix_len 0) on the same subset."""
    rows = []
    for split, d in (("validation", val), ("test", test)):
        if "prefix" not in d:
            continue
        results = {}
        for name in (*FAMILIES, "frozen"):
            results.update(d.get(name, {}).get("configs", {}))
        for key, row in d["prefix"]["rows"].items():
            rows.append(dict(row, split=split))
        for cid in dict.fromkeys(r["config_id"] for r in d["prefix"]["rows"].values()):
            if cid in results:
                sub, n = results[cid]["subset"], results[cid]["subset"]["n"]
                rows.append(dict(split=split, config_id=cid, family=results[cid]["family"], prefix_len=0,
                                 subset=f"targets >= {sub['min_chars']} chars (no prefix)", n=n,
                                 top1_hits=sub["top1_hits"], top3_hits=sub["top3_hits"], top5_hits=sub["top5_hits"],
                                 top1=sub["top1_hits"] / n, top3=sub["top3_hits"] / n, top5=sub["top5_hits"] / n,
                                 rr_sum=sub["rr_sum"], mrr5=sub["rr_sum"] / n))
    return rows


def learning_rows(det: dict, run: dict) -> list[dict]:
    """One row per (training size, configuration)."""
    rows = []
    for label, size in sorted(det.items(), key=lambda item: item[1]["actual_tokens"]):
        for cid, r in size["configs"].items():
            rows.append(dict(budget=size["budget"], actual_tokens=size["actual_tokens"], full_corpus=size["full_corpus"],
                             config_id=cid, family=r["family"], max_order=r["max_order"],
                             **{k: r[k] for k in ("n_samples", "top1_hits", "top3_hits", "top5_hits", "top1", "top3",
                                                  "top5", "mrr5", "context_hits", "context_coverage",
                                                  "suggestion_hits", "suggestion_coverage", "oov_targets",
                                                  "oov_rate")},
                             vocabulary_size=size["vocabulary_size"],
                             **{f"contexts_order{k}": v for k, v in size["contexts"].items()},
                             model_bytes=size["model_bytes"], fingerprint=size["fingerprint"],
                             train_seconds=run.get(label, {}).get("train_seconds")))
    return rows


# ---------------------------------------------------------------- Markdown report

def pct(value: float | None) -> str:
    """Percentage with two decimals (the one format used in tables and narratives)."""
    return "n/a" if value is None else f"{100 * value:.2f}%"


def pp(value: float) -> str:
    """Signed percentage points with two decimals."""
    return f"{100 * value:+.2f} pp"


def md_table(table_id: str, title: str, header: Sequence[str], rows: Sequence[Sequence]) -> str:
    """A numbered Markdown table."""
    lines = [f"**{table_id}. {title}**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def ppl_cell(r: dict, key: str) -> str:
    status = r[f"{key}_status"]
    return f"{r[key]:.1f}" if status == "finite" else status


def _results(det_split: dict) -> dict:
    out = {}
    for name in (*FAMILIES, "frozen"):
        out.update(det_split.get(name, {}).get("configs", {}))
    return out


def ci_lookup(boot: dict, a: str, b: str) -> list[float] | None:
    """Top-3 interval of the paired difference a - b, if computed."""
    return next((d["top3"] for d in boot.get("differences", []) if d["a"] == a and d["b"] == b), None)


def ci_text(ci: list[float] | None) -> str:
    return "not computed" if ci is None else f"[{pp(ci[0])}, {pp(ci[1])}]"


def ci_sign(ci: list[float] | None) -> int:
    """+1 if the interval lies above 0, -1 below, 0 if it covers 0 (or is missing)."""
    if ci is None:
        return 0
    return 1 if ci[0] > 0 else -1 if ci[1] < 0 else 0


def accuracy_rows(results: dict) -> list[list]:
    return [[cid, r["family"], r["max_order"], r["n_samples"], pct(r["top1"]), pct(r["top3"]), pct(r["top5"]),
             f"{r['mrr5']:.4f}", pct(r["context_coverage"]), pct(r["suggestion_coverage"]), pct(r["oov_rate"]),
             ppl_cell(r, "ppl_iv"), ppl_cell(r, "ppl_all")] for cid, r in results.items()]


ACCURACY_HEADER = ("Config", "Family", "Order", "N", "Top-1", "Top-3", "Top-5", "MRR@5", "Context cov.",
                   "Suggestion cov.", "OOV rate", "PPL (P_iv)", "PPL (P_all)")


@dataclass(frozen=True)
class Evidence:
    """Everything the research-question rules read."""

    val: dict
    test: dict
    frozen: dict

    @property
    def r(self) -> dict:
        return _results(self.val)

    @property
    def tr(self) -> dict:
        return _results(self.test)

    def winner(self, family: str) -> str:
        return self.frozen["family_winners"][family]


def rq_order(e: Evidence) -> tuple[str, str, str]:
    """RQ1: longer context under strict prediction."""
    r, best_s = e.r, e.winner("strict")
    ci = ci_lookup(e.val["bootstrap"], "M3", best_s) if best_s != "M3" else None
    increasing = r["M1"]["top3"] < r["M2"]["top3"] < r["M3"]["top3"]
    verdict = "supported" if increasing and ci_sign(ci) >= 0 else "contradicted" if ci_sign(ci) < 0 else "inconclusive"
    return ("RQ1. Does a longer context (higher Markov order) improve strict next-word prediction?", verdict,
            f"Rule: supported if strict Top-3 rises with every order step; contradicted if the order-3 model is "
            f"below the best strict model with a validation interval wholly below zero. Strict Top-3 on "
            f"validation: M0 {pct(r['M0']['top3'])}, M1 {pct(r['M1']['top3'])}, M2 {pct(r['M2']['top3'])}, "
            f"M3 {pct(r['M3']['top3'])} (T2). The best strict model is {best_s}; M3 - {best_s}: "
            f"{ci_text(ci)} (T9). Context coverage falls from {pct(r['M1']['context_coverage'])} (order 1) to "
            f"{pct(r['M3']['context_coverage'])} (order 3) (T2, T4).")


def rq_backoff(e: Evidence) -> tuple[str, str, str]:
    """RQ2: backoff vs strict at the same order."""
    r = e.r
    cis = {k: ci_lookup(e.val["bootstrap"], f"B{k}", f"M{k}") for k in (1, 2, 3)}
    signs = [ci_sign(c) for c in cis.values()]
    verdict = "supported" if all(x > 0 for x in signs) else "contradicted" if all(x < 0 for x in signs) \
        else "inconclusive"
    best_b, best_s = e.winner("backoff"), e.winner("strict")
    test_ci = ci_lookup(e.test["bootstrap"], best_b, best_s)
    return ("RQ2. Does backoff improve over strict prediction at the same order?", verdict,
            "Rule: supported if B_k - M_k has a validation interval above zero for k = 1, 2, 3. "
            + "; ".join(f"B{k} - M{k}: {pp(r[f'B{k}']['top3'] - r[f'M{k}']['top3'])}, interval {ci_text(c)}"
                        for k, c in cis.items())
            + f" (T2, T9). Test, best backoff {best_b} - best strict {best_s}: {ci_text(test_ci)} (T10).")


def rq_interpolation(e: Evidence) -> tuple[str, str, str]:
    """RQ3: interpolation vs the best backoff model (judged on test)."""
    r, tr = e.r, e.tr
    best_i, best_b = e.winner("interpolation"), e.winner("backoff")
    test_ci = ci_lookup(e.test["bootstrap"], best_i, best_b)
    verdict = {1: "supported", -1: "contradicted", 0: "inconclusive"}[ci_sign(test_ci)]
    return ("RQ3. Does linear interpolation of orders 0-3 outperform the best backoff model?", verdict,
            f"Rule: judged on the test interval of the selected interpolation {best_i} minus the best backoff "
            f"{best_b}. Validation Top-3: {best_i} {pct(r[best_i]['top3'])} vs {best_b} {pct(r[best_b]['top3'])} "
            f"(T3, T2), interval {ci_text(ci_lookup(e.val['bootstrap'], best_i, best_b))} (T9). Test Top-3: "
            f"{best_i} {pct(tr[best_i]['top3'])} vs {best_b} {pct(tr[best_b]['top3'])} (T8), interval "
            f"{ci_text(test_ci)} (T10). P_iv perplexity: {best_i} {ppl_cell(tr[best_i], 'ppl_iv')}, {best_b} "
            f"{ppl_cell(tr[best_b], 'ppl_iv')} on test (T8).")


def rq_training_size(e: Evidence) -> tuple[str, str, str]:
    """RQ4: more training text."""
    sizes = sorted(e.val["training-size"]["sizes"].values(), key=lambda x: x["actual_tokens"])
    small, full = sizes[0], sizes[-1]
    gains = {cid: full["configs"][cid]["top3"] - small["configs"][cid]["top3"] for cid in ("M1", "M2", "M3", "B3")}
    verdict = "supported" if all(g > 0 for g in gains.values()) else \
        "contradicted" if all(g <= 0 for g in gains.values()) else "inconclusive"
    return ("RQ4. Does more training text improve accuracy and coverage?", verdict,
            f"Rule: supported if Top-3 at the full corpus exceeds Top-3 at the smallest budget for M1, M2, M3 and "
            f"B3. From {small['actual_tokens']:,} to {full['actual_tokens']:,} tokens: "
            + ", ".join(f"{cid} {pct(small['configs'][cid]['top3'])} -> {pct(full['configs'][cid]['top3'])}"
                        for cid in gains)
            + f"; OOV rate {pct(small['configs']['M0']['oov_rate'])} -> {pct(full['configs']['M0']['oov_rate'])} "
              f"(T6). One permutation only, so no interval is available.")


def rq_prefix(e: Evidence) -> tuple[str, str, str]:
    """RQ5: a typed prefix (judged on test, frozen configurations)."""
    base = e.tr
    rows = list(e.test["prefix"]["rows"].values())
    better = all(row["top3"] > base[row["config_id"]]["subset"]["top3_hits"] / base[row["config_id"]]["subset"]["n"]
                 for row in rows if row["prefix_len"] == 1)
    shown = [row for row in rows if row["config_id"] == e.frozen["recommended"]]
    return ("RQ5. Does knowing the first characters of the next word improve completion accuracy?",
            "supported" if better else "inconclusive",
            "Rule: supported if a one-character prefix raises Top-3 over the no-prefix baseline on the same subset "
            f"for every frozen configuration on test. {e.frozen['recommended']}: no prefix "
            f"{pct(base[e.frozen['recommended']]['subset']['top3_hits'] / base[e.frozen['recommended']]['subset']['n'])}, "
            + ", ".join(f"prefix {row['prefix_len']} {pct(row['top3'])}" for row in shown)
            + " (T7). No interval is computed for completion.")


RESEARCH_QUESTIONS = (rq_order, rq_backoff, rq_interpolation, rq_training_size, rq_prefix)


def _tables(ws: Workspace, summary: dict, config: dict) -> list[str]:
    """T1-T5 (samples, accuracy, interpolation, coverage, backoff usage), then the later tables."""
    det = summary["deterministic"]
    val, test = det["validation"], det.get("test", {})
    r = _results(val)
    tables = []
    tables.append(md_table("T1", "Sample accounting (samples = token positions >= 3 in each sentence)",
                           ("Split", "Sentences", "Without samples", "Eligible samples", "Excluded positions",
                            "Tokens", "Clusters", "OOV targets", "Unseen types", "Samples with OOV in context"),
                           [[s, d["sentences"], d["sentences_without_samples"], d["eligible_samples"],
                             d["excluded_positions"], d["total_tokens"], f"{d['clusters']} {d['cluster_unit']}s",
                             d["oov"]["oov_targets"], d["oov"]["distinct_unseen_types"],
                             d["oov"]["samples_with_oov_in_context"]]
                            for s, d in (("validation", val["samples"]), ("test", test.get("samples"))) if d]))
    tables.append(md_table("T2", "Validation: strict and backoff configurations", ACCURACY_HEADER,
                           accuracy_rows({c: x for c, x in r.items() if x["family"] != "interpolation"})))
    tables.append(md_table("T3", "Validation: interpolation grid (weights for orders 0..k)",
                           ("Config", "Weights", *ACCURACY_HEADER[3:]),
                           [[row[0], "/".join(f"{w:.3g}" for w in r[row[0]]["weights"]), *row[3:]]
                            for row in accuracy_rows({c: x for c, x in r.items() if x["family"] == "interpolation"})]))
    tables.append(md_table("T4", "Validation: context coverage and context-count buckets C(s)",
                           ("Order", "Observed", "Coverage", "C=1", "C=2-4", "C=5-19", "C>=20"),
                           [[k, f"{v['observed']}/{v['n']}", pct(v["coverage"]), *v["buckets"].values()]
                            for k, v in val["coverage"]["orders"].items()]))
    tables.append(md_table("T5", "Validation: order that answered under backoff (share of samples)",
                           ("Config", "Order 3", "Order 2", "Order 1", "Order 0 (unigram)", "Backoff frequency"),
                           [[c, *(pct(x["used_orders"].get(str(k), 0) / x["n_samples"]) if k <= x["max_order"]
                                  else "-" for k in (3, 2, 1, 0)),
                             pct(1 - x["used_orders"].get(str(x["max_order"]), 0) / x["n_samples"])]
                            for c, x in r.items() if x["family"] == "backoff"]))
    return tables + _later_tables(ws, summary, config)


def _later_tables(ws: Workspace, summary: dict, config: dict) -> list[str]:
    """T6-T13: learning curve, completion, test, bootstrap, errors, cost and selection."""
    det = summary["deterministic"]
    val, test = det["validation"], det.get("test", {})
    r = _results(val)
    tables = []
    sizes = sorted(val["training-size"]["sizes"].values(), key=lambda s: s["actual_tokens"])
    tables.append(md_table("T6", "Learning curve on validation (nested seeded subsets of train)",
                           ("Tokens", "Sentences", "Vocabulary", "M1 Top-3", "M2 Top-3", "M3 Top-3", "B3 Top-3",
                            "Order-3 coverage", "OOV rate"),
                           [[f"{s['actual_tokens']:,}", s["sentences"], s["vocabulary_size"],
                             *(pct(s["configs"][c]["top3"]) for c in ("M1", "M2", "M3", "B3")),
                             pct(s["configs"]["M3"]["context_coverage"]), pct(s["configs"]["M0"]["oov_rate"])]
                            for s in sizes]))
    tables.append(md_table("T7", "Partial-word completion (targets with >= 4 characters; prefix 0 = no prefix)",
                           ("Split", "Config", "Prefix", "N", "Top-1", "Top-3", "Top-5", "MRR@5", "Coverage"),
                           [[row["split"], row["config_id"], row["prefix_len"], row["n"], pct(row["top1"]),
                             pct(row["top3"]), pct(row["top5"]), f"{row['mrr5']:.4f}",
                             pct(row.get("completion_coverage")) if "completion_coverage" in row else "-"]
                            for row in sorted(prefix_rows(val, test),
                                              key=lambda x: (x["split"] != "validation", x["config_id"],
                                                             x["prefix_len"]))]))
    if test:
        tables.append(md_table("T8", "Test: frozen configurations", ACCURACY_HEADER,
                               accuracy_rows(test["frozen"]["configs"])))
    return tables + _uncertainty_and_cost_tables(ws, summary, config)


def _uncertainty_and_cost_tables(ws: Workspace, summary: dict, config: dict) -> list[str]:
    """T9-T13: bootstrap intervals, error causes, cost and the selection."""
    det = summary["deterministic"]
    val, test = det["validation"], det.get("test", {})
    r = _results(val)
    tables = []
    for table_id, split, d in (("T9", "validation", val), ("T10", "test", test)):
        if "bootstrap" not in d:
            continue
        b = d["bootstrap"]
        est = b["estimates"]
        tables.append(md_table(table_id, f"{split.capitalize()}: paired cluster bootstrap ({b['clusters']} clusters, "
                                         f"{b['replications']} replications, 95% percentile intervals)",
                               ("Difference", "Top-3 difference", "Top-3 interval", "MRR@5 interval"),
                               [[f"{x['a']} - {x['b']}", pp(est[x["a"]]["top3"] - est[x["b"]]["top3"]),
                                 ci_text(x["top3"]), f"[{x['mrr5'][0]:+.4f}, {x['mrr5'][1]:+.4f}]"]
                                for x in unique_differences(b["differences"])]))
    rows = []
    for split, d in (("validation", val), ("test", test)):
        for cid, e in d.get("error-analysis", {}).get("configs", {}).items():
            rows.append([split, cid, pct(e["errors_top3"] / e["n_samples"]),
                         *(pct(e["categories_top3"][c] / e["n_samples"]) for c in e["categories_top3"])])
    tables.append(md_table("T11", "Top-3 errors by cause (share of all samples; priority order)",
                           ("Split", "Config", "Error rate", "OOV target", "No distribution", "Unseen transition",
                            "Ranking"), rows))
    timing = summary["run"]["validation"].get("latency", {})
    sizes_b = config_sizes(ws, r)
    tables.append(md_table("T12", "Cost: warm median/p95 latency (this machine, informational) and model size",
                           ("Config", "Median ms", "p95 ms", "Compressed MB", "Top-3 (validation)"),
                           [[c, f"{timing[c]['median_ms']:.3f}", f"{timing[c]['p95_ms']:.3f}",
                             f"{sizes_b[c] / 1e6:.2f}", pct(x["top3"])] for c, x in r.items() if c in timing]))
    if "frozen" in config:
        f = config["frozen"]
        tables.append(md_table("T13", "Selection (validation only; rule: Top-3 hits, MRR@5, simpler, id)",
                               ("Role", "Config", "Top-3 hits", "MRR@5"),
                               [[role, cid, r[cid]["top3_hits"], f"{r[cid]['mrr5']:.4f}"]
                                for role, cid in (*f["family_winners"].items(), ("recommended", f["recommended"]),
                                                  ("baseline", f["baseline"]))]))
    return tables


def write_report(ws: Workspace) -> Path:
    """Generate ``results/reports/phase5_evaluation_report.md`` from the summary and the frozen config."""
    config = json.loads(ws.config_path.read_text())
    summary = json.loads(summary_path(ws, None).read_text())
    det = summary["deterministic"]
    parts = ["# Phase 5 evaluation report", "",
             "Generated by `python -m src.experiments --report` from `results/metrics/evaluation_summary.json`. "
             "Every number below comes from that file; figures are shown inline in "
             "`notebooks/04_model_evaluation.ipynb` (sections are referred to by name, no images are stored).", "",
             "## Provenance", "",
             f"- protocol_sha256: `{config['protocol_sha256']}`",
             f"- config_sha256: `{config.get('config_sha256', 'not frozen')}`",
             f"- results_digest: `{summary['results_digest']}`",
             f"- metric definition version: {config['protocol']['metric_definition_version']}", "",
             "## Protocol", "",
             "Train supplies every count; validation alone compared strategies and chose interpolation weights; "
             "test evaluation and reproduction runs use the frozen configurations "
             "only. Samples are all token positions >= 3 (three-token context), OOV targets stay in the accuracy "
             "denominator, and abstentions count as errors. Perplexity is reported with a status and no smoothing.",
             "", "## Tables", ""]
    parts += _tables(ws, summary, config)
    if "frozen" in config and "test" in det:
        parts += ["## Research questions", "",
                  "Verdicts follow the rule stated in each answer. Intervals are paired cluster-bootstrap "
                  "percentile intervals; they describe uncertainty and are not significance tests. The verdict "
                  "rules were written during the validation run, after smoke and early validation results were "
                  "visible; unlike the selection rule they are not part of the pre-registered protocol, and they "
                  "changed nothing that was selected or frozen.", ""]
        evidence_set = Evidence(det["validation"], det["test"], config["frozen"])
        for question, verdict, evidence in (rq(evidence_set) for rq in RESEARCH_QUESTIONS):
            parts += [f"### {question}", "", f"**Verdict: {verdict}.** {evidence}", ""]
        parts += [LIMITATIONS, ""]
    path = ws.reports_dir / "phase5_evaluation_report.md"
    write_text(path, "\n".join(parts))
    return path


LIMITATIONS = """## Why, and the limits of these findings

Supported findings are the measured differences above. Possible explanations, not tested here:
higher orders condition on more history (the Markov property truncates it), but their contexts are rarer,
so strict high-order models abstain often (sparsity); backoff and interpolation recover coverage by falling
back to shorter contexts; maximum-likelihood counts give zero probability to unseen transitions, which
makes perplexity infinite for backoff; the vocabulary is closed, so OOV targets are always errors.

Limitations: one corpus (WikiText-2) and one tokenizer; one training permutation for the learning curve;
article clusters are approximate (level-1 headings); latency depends on this machine; the interpolation
grid is small and pre-registered, so better weights may exist; no smoothing beyond interpolation was tried."""
