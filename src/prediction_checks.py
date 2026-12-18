"""Preflight, functional checks, latency measurement and the Phase 4 checks report.

``python -m src.prediction_checks [--output PATH] [--repeats N]`` writes
``results/metrics/phase4_prediction_checks.json`` with two blocks:

- ``deterministic``: artifact checksums, demo query results (with a canonical
  JSON digest), invariant outcomes and the unit-test summary. Two runs on the
  same artifacts produce an identical block.
- ``run``: init and per-query latency, platform and timestamp. These are
  measurements on this machine, not guarantees.

Latency definitions: each query class (order x strategy x mode) is timed with
``time.perf_counter`` around one public API call, after discarding warm-up
calls; ``median``, ``p95`` (nearest-rank 95th percentile) and ``max`` are in
milliseconds over ``repeats`` calls. No accuracy or other evaluation metric
is computed, and no validation or test data is read.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import nltk

from src import markov as m
from src.data_loader import PROJECT_ROOT
from src.markov_pipeline import STATS_PATH
from src.prediction import (DEFAULT_MODEL_DIR, STRATEGIES, MarkovPredictor, PredictionResult, file_sha256,
                            verify_model_files)
from src.preprocessing import PUNKT_LANGUAGE

SCHEMA_VERSION = 1
CHECKS_PATH = PROJECT_ROOT / "results/metrics/phase4_prediction_checks.json"
DEMO_QUERIES = ("natural language", "the united", "one of the", "in the", "was born", "as a result",
                "the history of", "unprecedented unknownxyz")
COMPLETION_DEMOS = (("the united", "s"), ("one of the", "f"), ("he was born in", "l"))
WARMUP = 20
DEFAULT_REPEATS = 200
HELD_OUT_TESTS = ("tests.test_preprocessing.ProcessedDatasetIntegrationTests.test_invariants_on_saved_data",)
ISOLATION_REASON = "split isolation (approved in Phase 3): this test reads validation/test records"


class PreflightError(RuntimeError):
    """Raised when the Phase 3 artifacts or environment fail a preflight check."""


def artifact_hashes(folder: Path = DEFAULT_MODEL_DIR) -> dict[str, str]:
    """SHA-256 of every file in the model folder, by file name."""
    return {path.name: file_sha256(path) for path in sorted(folder.iterdir()) if path.is_file()}


def preflight(folder: Path = DEFAULT_MODEL_DIR) -> dict:
    """Check the Phase 3 gate, Punkt and versions without loading the models.

    Raises:
        PreflightError: If integrity totals disagree, the vocabulary total differs
            from the unigram total, or Punkt is not installed.
    """
    metadata = json.loads((folder / "metadata.json").read_text())
    stats = json.loads((PROJECT_ROOT / STATS_PATH).read_text())
    vocabulary = json.loads((folder / "vocabulary.json").read_text())
    integrity = {k: metadata["per_order"][k]["integrity"] for k in metadata["per_order"]}
    if any(v["expected"] != v["observed"] for v in integrity.values()):
        raise PreflightError(f"Phase 3 integrity totals differ: {integrity}")
    unigram_total = stats["deterministic"]["orders"]["0"]["total_transitions"]
    if vocabulary["total_tokens"] != unigram_total:
        raise PreflightError(f"vocabulary total {vocabulary['total_tokens']} != order-0 total {unigram_total}")
    try:
        punkt = nltk.data.find(f"tokenizers/punkt_tab/{PUNKT_LANGUAGE}/")
    except LookupError as error:
        raise PreflightError("Punkt is missing: python -c \"import nltk; nltk.download('punkt_tab')\"") from error
    import datasets
    import matplotlib
    return dict(artifacts=artifact_hashes(folder), integrity=integrity, vocabulary_total=unigram_total,
                punkt=str(punkt), versions=dict(python=platform.python_version(), nltk=nltk.__version__,
                                                datasets=datasets.__version__,
                                                matplotlib=matplotlib.__version__))


def run_unit_tests(start_dir: Path = PROJECT_ROOT / "tests", *, split_isolation: bool = True) -> dict:
    """Run the unittest suite in-process and summarize counts, failures and skips with reasons.

    With ``split_isolation`` the tests in ``HELD_OUT_TESTS``, which read
    validation/test records, are skipped in memory (the skip approved in
    Phase 3); they appear in ``skipped`` with that reason. No file is changed.
    """
    with ExitStack() as stack:
        if split_isolation:
            for test_id in HELD_OUT_TESTS:
                module, cls, method = test_id.rsplit(".", 2)
                owner = getattr(importlib.import_module(module), cls)
                stack.enter_context(patch.object(owner, method, unittest.skip(ISOLATION_REASON)(
                    getattr(owner, method))))
        suite = unittest.TestLoader().discover(str(start_dir), top_level_dir=str(PROJECT_ROOT))
        result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
    return dict(ran=result.testsRun, failures=[t.id() for t, _ in result.failures],
                errors=[t.id() for t, _ in result.errors],
                skipped=[dict(test=t.id(), reason=reason) for t, reason in result.skipped],
                successful=result.wasSuccessful())


def summarize(result: PredictionResult) -> dict:
    """A compact, JSON-ready summary of one result for the report."""
    return dict(requested_order=result.requested_order, used_order=result.used_order,
                context=None if result.context_used is None else list(result.context_used),
                status=result.status, context_count=result.context_count,
                top=[[s.word, s.count, s.probability] for s in result.suggestions],
                trace=[[a.order, a.status] for a in result.attempts])


def demo_results(predictor: MarkovPredictor) -> list[PredictionResult]:
    """Every demo query at every order and strategy, then the completion demos."""
    orders = range(predictor.max_order + 1)
    results = [predictor.predict_next(q, order=k, strategy=s)
               for q in DEMO_QUERIES for k in orders for s in STRATEGIES]
    results += [predictor.complete_word(c, prefix, order=k, strategy=s)
                for c, prefix in COMPLETION_DEMOS for k in orders for s in STRATEGIES]
    return results


def order_grid(predictor: MarkovPredictor, queries: Sequence[str], strategy: str) -> dict[str, list[PredictionResult]]:
    """Next-word results for each query at every order ``0..max_order`` under one strategy."""
    return {q: [predictor.predict_next(q, order=k, strategy=strategy) for k in range(predictor.max_order + 1)]
            for q in queries}


def digest(results: list[PredictionResult]) -> str:
    """SHA-256 of the canonical JSON of all results (sorted keys, compact separators)."""
    payload = json.dumps([r.to_dict() for r in results], sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _raises(call: Callable[[], object], error: type[Exception]) -> bool:
    try:
        call()
    except error:
        return True
    return False


def functional_checks(predictor: MarkovPredictor) -> dict:
    """Invariants on a loaded predictor: determinism, no mutation, errors, unseen and unknown input."""
    before = predictor.fingerprint()
    first, second = digest(demo_results(predictor)), digest(demo_results(predictor))
    p = predictor
    invalid = {
        "order=-1": _raises(lambda: p.predict_next("a", order=-1), ValueError),
        "order=max+1": _raises(lambda: p.predict_next("a", order=p.max_order + 1), ValueError),
        "order=True": _raises(lambda: p.predict_next("a", order=True), TypeError),
        "top_k=0": _raises(lambda: p.predict_next("a", top_k=0), ValueError),
        "strategy=foo": _raises(lambda: p.predict_next("a", strategy="foo"), ValueError),
        "text=None": _raises(lambda: p.predict_next(None), TypeError),
        "prefix=''": _raises(lambda: p.complete_word("a", ""), ValueError),
        "prefix='a b'": _raises(lambda: p.complete_word("a", "a b"), ValueError),
    }
    unseen = p.predict_next("unprecedented unknownxyz", order=1, strategy="strict")
    unknown_prefix = p.complete_word("the united", "qqzx")
    return dict(repeated_requests_identical=first == second, demo_digest=first,
                models_unchanged=predictor.fingerprint() == before,
                invalid_inputs_rejected=invalid,
                unseen_context_strict=unseen.status, unknown_prefix_backoff=unknown_prefix.status)


def _percentiles(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return dict(n=len(ordered), median=statistics.median(ordered),
                p95=ordered[math.ceil(0.95 * len(ordered)) - 1], max=ordered[-1])


def measure_latency(predictor: MarkovPredictor, repeats: int = DEFAULT_REPEATS) -> dict:
    """Milliseconds per call for each mode, strategy and order, cycling through the demo inputs."""
    report: dict = {"next_word": {}, "word_completion": {}}
    for strategy in STRATEGIES:
        for mode, call in (("next_word", lambda i, k, s: predictor.predict_next(
                                DEMO_QUERIES[i % len(DEMO_QUERIES)], order=k, strategy=s)),
                           ("word_completion", lambda i, k, s: predictor.complete_word(
                                *COMPLETION_DEMOS[i % len(COMPLETION_DEMOS)], order=k, strategy=s))):
            per_order = report[mode].setdefault(strategy, {})
            for k in range(predictor.max_order + 1):
                for i in range(WARMUP):
                    call(i, k, strategy)
                samples = []
                for i in range(repeats):
                    start = perf_counter()
                    call(i, k, strategy)
                    samples.append((perf_counter() - start) * 1000)
                per_order[str(k)] = _percentiles(samples)
    return report


@contextmanager
def count_model_loads() -> Iterator[list[int]]:
    """Count calls to the Phase 3 ``load_model`` while the block runs (result in ``counter[0]``)."""
    counter = [0]
    original = m.load_model

    def counting(*args, **kwargs):
        counter[0] += 1
        return original(*args, **kwargs)

    with patch.object(m, "load_model", counting):
        yield counter


def _timed_load(verify: bool) -> tuple[MarkovPredictor, float]:
    start = perf_counter()
    predictor = MarkovPredictor.from_directory(verify=verify)
    return predictor, perf_counter() - start


def run_prediction_checks(output: Path = CHECKS_PATH, repeats: int = DEFAULT_REPEATS) -> dict:
    """Run preflight, unit tests, functional checks and timing, then write the report."""
    pre = preflight()
    tests = run_unit_tests()
    unverified, no_verify_seconds = _timed_load(verify=False)
    del unverified
    gc.collect()
    metadata = json.loads((DEFAULT_MODEL_DIR / "metadata.json").read_text())
    start = perf_counter()
    verify_model_files(DEFAULT_MODEL_DIR, metadata, map(int, metadata["orders_trained"]))
    checksum_seconds = perf_counter() - start
    with count_model_loads() as loads:
        predictor, verify_seconds = _timed_load(verify=True)
        checks = functional_checks(predictor)
        latency = measure_latency(predictor, repeats)
        demos = demo_results(predictor)
    checks["artifact_loads_after_all_queries"] = loads[0]
    checks["models_loaded_once"] = loads[0] == predictor.max_order + 1
    checks["artifacts_unchanged"] = artifact_hashes() == pre["artifacts"]
    report = dict(
        deterministic=dict(
            schema_version=SCHEMA_VERSION, model_dir=os.path.relpath(DEFAULT_MODEL_DIR, PROJECT_ROOT),
            artifact_sha256=pre["artifacts"], verified_content_sha256={str(k): v["content_sha256"]
                                                                      for k, v in predictor.checksums.items()},
            phase3_gate=dict(integrity=pre["integrity"], vocabulary_total=pre["vocabulary_total"]),
            demo_digest=digest(demos), demo_queries=[dict(input=r.input_text, mode=r.mode, strategy=r.strategy,
                                                          prefix=r.prefix, **summarize(r)) for r in demos],
            invariants=checks, unit_tests=tests),
        run=dict(utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                 machine=platform.machine(), cpu_count=os.cpu_count(), python=sys.version.split()[0],
                 versions=pre["versions"], init_seconds=dict(verify=verify_seconds, no_verify=no_verify_seconds,
                                  checksum_verification_only=checksum_seconds),
                 latency_ms=latency, warmup_discarded=WARMUP, repeats=repeats,
                 cache="none (unigram ranking and sorted vocabulary are built once at load time)",
                 note="Measurements on this machine and run only; not guarantees."))
    output.parent.mkdir(parents=True, exist_ok=True)
    with m.atomic_file(output) as out:
        out.write((json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode())
    return report


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns 1 if any check failed."""
    parser = argparse.ArgumentParser(prog="python -m src.prediction_checks", description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=CHECKS_PATH)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    report = run_prediction_checks(args.output, args.repeats)
    det = report["deterministic"]
    inv, tests = det["invariants"], det["unit_tests"]
    passed = (tests["successful"] and inv["repeated_requests_identical"] and inv["models_unchanged"]
              and inv["models_loaded_once"] and inv["artifacts_unchanged"]
              and all(inv["invalid_inputs_rejected"].values()))
    print(f"tests: ran {tests['ran']}, failures {len(tests['failures'])}, errors {len(tests['errors'])}, "
          f"skipped {len(tests['skipped'])}")
    print(f"demo digest {det['demo_digest']}; invariants {'PASS' if passed else 'FAIL'}; wrote {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
