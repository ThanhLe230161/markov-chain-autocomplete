"""The individual Phase 5 experiments (split from ``src.experiments`` for size).

Each function returns ``(deterministic, run)``: results that must reproduce
exactly, and environment-dependent measurements (timings).
"""

from __future__ import annotations

from collections.abc import Sequence
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns

from src import evaluation as ev
from src import markov as m
from src import stats
from src.interpolation import InterpolatedModel
from src.experiments import (SplitData, Workspace, evaluate_configs, log, scorer_for, sha256, suggester_for,
                             write_json)
from src.prediction import MarkovPredictor

TRAINING_CONFIGS = ([ev.Config(f"M{k}", "strict", k) for k in range(4)]
                    + [ev.Config(f"B{k}", "backoff", k) for k in range(1, 4)])


def samples_experiment(data: SplitData, vocabulary) -> tuple[dict, dict]:
    """Sample accounting and OOV statistics of the split."""
    tokens = [t for _, t in data.sentences]
    clusters = sorted({c for c, _ in data.sentences})
    return dict(**ev.sample_statistics(tokens), oov=ev.oov_statistics(tokens, data.samples, vocabulary),
                cluster_unit=data.cluster_unit, clusters=len(clusters)), {}


def family_experiment(configs: Sequence[ev.Config], data: SplitData, predictor: MarkovPredictor,
                      vocabulary) -> tuple[dict, dict]:
    """Metrics of each configuration (strict, backoff or interpolation)."""
    results, seconds = evaluate_configs(configs, data, predictor, vocabulary)
    return dict(configs=results), dict(pass_seconds=seconds)


def coverage_experiment(orders: Sequence[int], data: SplitData, predictor: MarkovPredictor) -> tuple[dict, dict]:
    """Context coverage per order and the count-bucket distribution of observed contexts."""
    result = ev.context_coverage(data.samples, predictor)
    return dict(orders={str(k): result[k] for k in orders}), {}


def prefix_experiment(configs: Sequence[ev.Config], lengths: Sequence[int], min_chars: int, data: SplitData,
                      predictor: MarkovPredictor, interpolated: Sequence[ev.Config] = ()) -> tuple[dict, dict]:
    """Partial-word completion on targets with >= ``min_chars`` characters (identical across lengths).

    The prefix is the first L characters of the target; OOV targets and empty
    results count as incorrect. Interpolated configs use the prefix-aware exact
    interpolation (an extension beyond the Phase 4 engine).
    """
    subset = [(c, ctx, t) for c, ctx, t in data.samples if len(t) >= min_chars]
    det, run = {}, {}
    for config in (*configs, *interpolated):
        complete = completer(config, predictor)
        for length in lengths:
            hits, rr, covered, returned = [0, 0, 0], 0.0, 0, 0
            start = perf_counter()
            for _, ctx, target in subset:
                words = complete(ctx, target[:length])
                covered += bool(words)
                returned += len(words)
                if target in words:
                    rank = words.index(target) + 1
                    rr += 1 / rank
                    for i, k in enumerate(ev.TOP_KS):
                        hits[i] += rank <= k
            elapsed = perf_counter() - start
            n = len(subset)
            det[f"{config.config_id}|{length}"] = dict(
                config_id=config.config_id, family=config.family, prefix_len=length,
                subset=f"targets >= {min_chars} chars", n=n,
                **{f"top{k}_hits": h for k, h in zip(ev.TOP_KS, hits)},
                **{f"top{k}": h / n for k, h in zip(ev.TOP_KS, hits)}, mrr5=rr / n, rr_sum=rr,
                completion_hits=covered, completion_coverage=covered / n, mean_suggestions=returned / n)
            run[f"{config.config_id}|{length}"] = dict(mean_latency_ms=elapsed / n * 1000)
        log(f"prefix {config.config_id} done")
    return dict(rows=det, eligible={str(L): sum(len(t) > L for *_, t in data.samples) for L in lengths}), run


def completer(config: ev.Config, predictor: MarkovPredictor):
    """A callable(context, prefix) -> up to five completions, best first.

    Results are memoised per (visible context suffix, prefix): a config of
    order k only sees the last k tokens and the models are read-only, so the
    cache changes speed, never results.
    """
    if config.family == "interpolation":
        model = InterpolatedModel(predictor.models, config.weights)

        def compute(ctx, prefix):
            return [w for w, _ in model.top_k(ctx, ev.MAX_K, prefix)]
    else:
        def compute(ctx, prefix):
            result = predictor.complete_tokens(ctx, prefix, config.max_order, ev.MAX_K, config.family)
            return [s.word for s in result.suggestions]
    cache: dict[tuple, list[str]] = {}
    k = config.max_order

    def complete(ctx, prefix):
        key = (tuple(ctx[len(ctx) - k:]), prefix)
        if key not in cache:
            cache[key] = compute(list(key[0]) if k else list(ctx[-1:]), prefix)
        return cache[key]
    return complete


def latency_experiment(configs: Sequence[ev.Config], data: SplitData, predictor: MarkovPredictor,
                       settings: dict) -> tuple[dict, dict]:
    """Warm per-query latency (top-5 next word) on a seeded set of validation contexts."""
    rng = random.Random(settings["seed"])
    picks = rng.sample(range(len(data.samples)), min(settings["queries"], len(data.samples)))
    contexts = [data.samples[i][1] for i in picks]
    run = {}
    for config in configs:
        suggest = suggester_for(config, predictor)
        for ctx in contexts[:settings["warmup"]]:
            suggest(ctx)
        times = []
        for ctx in contexts:
            start = perf_counter_ns()
            suggest(ctx)
            times.append((perf_counter_ns() - start) / 1e6)
        times.sort()
        run[config.config_id] = dict(n=len(times), median_ms=statistics.median(times),
                                     mean_ms=statistics.fmean(times),
                                     p95_ms=times[max(0, -(-95 * len(times) // 100) - 1)])
    det = dict(queries=len(contexts), warmup=settings["warmup"], seed=settings["seed"],
               query_set_sha256=sha256([list(c) for c in contexts]), model_preloaded=True,
               cache=("engine: no result cache; interpolation: per-context successor lists sorted once and "
                      "reused (warm-up included), results unaffected"))
    return det, run


def error_experiment(configs: Sequence[ev.Config], data: SplitData, predictor: MarkovPredictor,
                     vocabulary, seed: int, examples: int) -> tuple[dict, dict]:
    """Error taxonomy for the given configurations (descriptive)."""
    return dict(configs={c.config_id: ev.error_analysis(data.samples, scorer_for(c, predictor), c, vocabulary,
                                                        predictor, seed, examples) for c in configs}), {}


def bootstrap_experiment(results: dict, config_ids: Sequence[str], comparisons: Sequence[tuple[str, str]],
                         settings: dict) -> tuple[dict, dict]:
    """Paired cluster bootstrap CIs from stored per-cluster tallies."""
    clusters = {cid: {row[0]: row[1:] for row in results[cid]["clusters"]} for cid in config_ids}
    estimates = {cid: dict(top1=results[cid]["top1"], top3=results[cid]["top3"], mrr5=results[cid]["mrr5"])
                 for cid in config_ids}
    boot = stats.paired_bootstrap(clusters, comparisons, settings["replications"], settings["seed"])
    return dict(estimates=estimates, **boot), {}


# ---------------------------------------------------------------- training size

def training_subsets(sentences: Sequence[Sequence[str]], budgets: Sequence, seed: int) -> list[dict]:
    """Nested prefixes of one seeded permutation: the smallest prefix with >= budget tokens.

    A budget of ``"full"`` or one at least the corpus size gives the full corpus (flagged).
    """
    order = list(range(len(sentences)))
    random.Random(seed).shuffle(order)
    cumulative, total = [], 0
    for i in order:
        total += len(sentences[i])
        cumulative.append(total)
    subsets = []
    for budget in budgets:
        if budget == "full" or budget >= total:
            size = len(order)
        else:
            size = next(j + 1 for j, c in enumerate(cumulative) if c >= budget)
        subsets.append(dict(budget=budget, sentences=size, actual_tokens=cumulative[size - 1],
                            full_corpus=size == len(order), indices=order[:size]))
    return subsets


def subset_fingerprint(sentences: Sequence[Sequence[str]], indices: Sequence[int]) -> str:
    """SHA-256 over the subset's token lists in permutation order (canonical JSON lines)."""
    digest = hashlib.sha256()
    for i in indices:
        digest.update(m.canonical_line(list(sentences[i])))
    return digest.hexdigest()


def _save_or_reuse(models: list, folder: Path, meta: dict) -> dict:
    """Save experimental models with Phase 3 serialization, or reuse an identical earlier save."""
    meta_path = folder / "metadata.json"
    if meta_path.is_file():
        stored = json.loads(meta_path.read_text())
        if stored.get("fingerprint") != meta["fingerprint"]:
            raise FileExistsError(f"{folder} holds a different subset; not overwriting")
        return stored
    files = {str(model.order): m.save_model(model, folder / f"order_{model.order}.jsonl.gz") for model in models}
    meta = dict(meta, model_files=files)
    write_json(meta_path, meta)
    return meta


def training_size_experiment(ws: Workspace, train: Sequence[Sequence[str]], data: SplitData,
                             settings: dict, splitter, original_meta: dict) -> tuple[dict, dict]:
    """Train orders 0-3 on nested subsets and evaluate strict M0-M3 and backoff B1-B3 on validation."""
    det, run = {}, {}
    for subset in training_subsets(train, settings["budgets"], settings["permutation_seed"]):
        label = str(subset["budget"])
        chosen = [train[i] for i in subset["indices"]]
        fingerprint = subset_fingerprint(train, subset["indices"])
        start = perf_counter()
        models = m.train_markov_models(chosen, max_order=3)
        train_seconds = perf_counter() - start
        meta = dict(seed=settings["permutation_seed"], budget=subset["budget"], sentences=subset["sentences"],
                    actual_tokens=subset["actual_tokens"], full_corpus=subset["full_corpus"],
                    fingerprint=fingerprint)
        if subset["full_corpus"]:
            with TemporaryDirectory() as tmp:
                files = {str(x.order): m.save_model(x, Path(tmp) / f"order_{x.order}.jsonl.gz") for x in models}
            equal = all(files[k]["content_sha256"] == original_meta["model_files"][k]["content_sha256"]
                        for k in files)
            if not equal:
                raise AssertionError("Full-corpus retraining does not reproduce the Phase 3 models")
            meta.update(equivalent_to_original=True, model_files=files, reused="models/wikitext-2-markov-v1")
        else:
            meta = _save_or_reuse(models, ws.experiments_dir / f"size_{subset['actual_tokens']}", meta)
        vocabulary = models[0].transitions[()]
        predictor = MarkovPredictor({x.order: x for x in models}, splitter=splitter)
        results, seconds = evaluate_configs(TRAINING_CONFIGS, data, predictor, vocabulary)
        for result in results.values():
            result.pop("clusters")
        det[label] = dict(budget=subset["budget"], actual_tokens=subset["actual_tokens"],
                          sentences=subset["sentences"], full_corpus=subset["full_corpus"],
                          fingerprint=fingerprint, vocabulary_size=len(vocabulary),
                          contexts={str(x.order): len(x) for x in models},
                          model_bytes=sum(f["compressed"] for f in meta["model_files"].values()),
                          configs=results)
        run[label] = dict(train_seconds=train_seconds, pass_seconds=seconds)
        log(f"training size {label}: {subset['actual_tokens']} tokens done")
        del models, predictor, vocabulary
        gc.collect()
    check_learning_curve(det)
    return dict(sizes=det), dict(sizes=run)


def check_learning_curve(det: dict) -> None:
    """Assert coverage, vocabulary and contexts are non-decreasing and OOV non-increasing with size."""
    rows = sorted(det.values(), key=lambda r: r["actual_tokens"])
    for a, b in zip(rows, rows[1:]):
        problems = [b["vocabulary_size"] < a["vocabulary_size"],
                    any(b["contexts"][k] < a["contexts"][k] for k in a["contexts"])]
        for cid in a["configs"]:
            x, y = a["configs"][cid], b["configs"][cid]
            problems += [y["context_hits"] < x["context_hits"], y["oov_targets"] > x["oov_targets"]]
        if any(problems):
            raise AssertionError(f"Learning-curve monotonicity failed between {a['actual_tokens']} "
                                 f"and {b['actual_tokens']} tokens")
