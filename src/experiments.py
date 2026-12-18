"""Phase 5 orchestration: protocol, test gate, experiments, result files and CLI.

Usage (from the project root, ``.venv`` active)::

    python -m src.experiments --register-protocol
    python -m src.experiments --split validation --experiment strict   # or backoff, ...
    python -m src.experiments --experiment training-size
    python -m src.experiments --freeze-config
    python -m src.experiments --split test

The test split can only be loaded after ``--freeze-config`` has written a
frozen configuration whose hashes and model checksums verify
(:func:`verify_frozen`); otherwise :class:`TestGateError` is raised before any
test data is touched. Results accumulate in ``evaluation_summary.json``
(``deterministic`` and ``run`` blocks); the CSV files are regenerated from it.
Smoke runs (``--limit-sentences``) write only under ``results/logs/smoke/``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, perf_counter_ns

from datasets import load_from_disk

from src import evaluation as ev
from src import markov as m
from src import stats
from src.data_loader import PROJECT_ROOT, RAW_DIR, text_column
from src.interpolation import InterpolatedModel
from src.pipeline import PROCESSED_DIR
from src.prediction import DEFAULT_MODEL_DIR, MarkovPredictor, file_sha256

INTERPOLATION_GRID = {
    "I1-high": (0.1, 0.9), "I1-mid": (0.3, 0.7), "I1-equal": (0.5, 0.5),
    "I2-high": (0.1, 0.2, 0.7), "I2-mid": (0.2, 0.3, 0.5), "I2-equal": (1 / 3, 1 / 3, 1 / 3),
    "I3-balanced": (0.25, 0.25, 0.25, 0.25), "I3-higher": (0.10, 0.10, 0.20, 0.60),
    "I3-moderate": (0.10, 0.20, 0.30, 0.40), "I3-lower": (0.40, 0.30, 0.20, 0.10),
}
VALIDATION_EXPERIMENTS = ("samples", "strict", "backoff", "interpolation", "coverage", "prefix",
                          "latency", "error-analysis", "bootstrap")
EXPERIMENTS = VALIDATION_EXPERIMENTS + ("training-size",)
FAMILIES = ("strict", "backoff", "interpolation")


def log(message: str) -> None:
    """Progress messages go to stderr."""
    print(f"[{datetime.now():%H:%M:%S}] {message}", file=sys.stderr, flush=True)


def canonical(value: object) -> bytes:
    """Canonical JSON bytes (sorted keys, compact, UTF-8, no NaN/Infinity)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def sha256(value: object) -> str:
    """SHA-256 of the canonical JSON of ``value``."""
    return hashlib.sha256(canonical(value)).hexdigest()


def write_text(path: Path, text: str) -> None:
    """Atomic UTF-8 write (temporary file in the same folder, then ``os.replace``)."""
    with m.atomic_file(path) as out:
        out.write(text.encode())


def write_json(path: Path, value: object) -> None:
    """Atomic, readable JSON write that rejects NaN and Infinity."""
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


class TestGateError(RuntimeError):
    """Raised when the test split is requested without a verified frozen configuration."""


class ProtocolError(RuntimeError):
    """Raised when the registered protocol or frozen configuration is missing or inconsistent."""


@dataclass(frozen=True)
class Workspace:
    """All input and output locations (defaults anchored at ``PROJECT_ROOT``)."""

    root: Path = PROJECT_ROOT
    processed_dir: Path = PROCESSED_DIR
    raw_dir: Path = RAW_DIR
    model_dir: Path = DEFAULT_MODEL_DIR

    @property
    def config_path(self) -> Path:
        return self.root / "configs" / "evaluation_config.json"

    @property
    def metrics_dir(self) -> Path:
        return self.root / "results" / "metrics"

    @property
    def reports_dir(self) -> Path:
        return self.root / "results" / "reports"

    @property
    def experiments_dir(self) -> Path:
        return self.root / "models" / "experiments"

    @property
    def logs_dir(self) -> Path:
        return self.root / "results" / "logs"


# ---------------------------------------------------------------- protocol and freeze

def build_protocol() -> dict:
    """The pre-registered Stage A protocol (written before any validation experiment)."""
    return dict(
        metric_definition_version=ev.METRIC_VERSION,
        samples=dict(context_length=ev.CONTEXT_LENGTH, first_target_index=ev.CONTEXT_LENGTH,
                     oov_targets_retained=True, abstentions_incorrect=True),
        top_k=list(ev.TOP_KS),
        candidates=dict(strict={f"M{k}": k for k in range(4)}, backoff={f"B{k}": k for k in range(1, 4)},
                        interpolation={cid: list(w) for cid, w in INTERPOLATION_GRID.items()}),
        selection_rule=["most Top-3 hits on validation", "higher MRR@5",
                        "simpler: family strict < backoff < interpolation, then lower order, then config id",
                        "config id ascending"],
        overall_recommendation="same rule applied to the three family winners",
        baseline="M0",
        thresholds=dict(rare_context_max_count=5, count_buckets=[list(b) for b in ev.COUNT_BUCKETS]),
        error_analysis=dict(error="target not in top-3 (top-1 also reported)", categories=list(ev.CATEGORIES),
                            examples_per_category=5, seed=505),
        bootstrap=dict(replications=1000, seed=2027, percentiles=list(stats.PERCENTILES),
                       method="paired percentile cluster bootstrap; cluster = article (level-1 heading)",
                       interpolation="linear between order statistics at p/100*(R-1)"),
        latency=dict(queries=2000, warmup=200, seed=11, timer="perf_counter_ns", top_k=5),
        training_size=dict(budgets=[10_000, 50_000, 100_000, 500_000, 1_000_000, "full"],
                           permutation_seed=310, rule="smallest prefix of one seeded permutation of train "
                           "sentences with cumulative tokens >= budget; complete sentences; nested"),
        prefix=dict(lengths=[1, 2, 3], comparison_min_characters=4, top_k=5),
        latency_and_size_informational_only=True)


def candidate_configs(protocol: dict) -> list[ev.Config]:
    """Every candidate configuration in the protocol, in family order."""
    c = protocol["candidates"]
    return ([ev.Config(cid, "strict", k) for cid, k in c["strict"].items()]
            + [ev.Config(cid, "backoff", k) for cid, k in c["backoff"].items()]
            + [ev.Config(cid, "interpolation", len(w) - 1, tuple(w)) for cid, w in c["interpolation"].items()])


def register_protocol(ws: Workspace, amend_reason: str | None = None) -> dict:
    """Write Stage A once; an existing protocol must match the code unless amended with a reason.

    Raises:
        ProtocolError: If the stored protocol differs from the code without an
            amendment, or an amendment is requested after the freeze.
    """
    protocol = build_protocol()
    if not ws.config_path.exists():
        config = dict(stage="A", protocol=protocol, protocol_sha256=sha256(protocol), amendments=[],
                      registered_utc=datetime.now(timezone.utc).isoformat())
        write_json(ws.config_path, config)
        return config
    config = read_config(ws)
    if config["protocol"] == protocol:
        return config
    if amend_reason is None:
        raise ProtocolError("The code protocol differs from the registered one; pass --amend-protocol REASON")
    if "frozen" in config:
        raise ProtocolError("The configuration is frozen; protocol amendments are not allowed")
    config["amendments"].append(dict(reason=amend_reason, previous_sha256=config["protocol_sha256"],
                                     utc=datetime.now(timezone.utc).isoformat()))
    config.update(protocol=protocol, protocol_sha256=sha256(protocol))
    write_json(ws.config_path, config)
    return config


def read_config(ws: Workspace) -> dict:
    """Read the evaluation config and check its protocol hash.

    Raises:
        ProtocolError: If it is missing or the protocol block does not match its hash.
    """
    if not ws.config_path.is_file():
        raise ProtocolError(f"No protocol at {ws.config_path}; run: python -m src.experiments --register-protocol")
    config = json.loads(ws.config_path.read_text())
    if sha256(config["protocol"]) != config["protocol_sha256"]:
        raise ProtocolError("The registered protocol does not match protocol_sha256")
    return config


def artifact_hashes(model_dir: Path) -> dict[str, str]:
    """SHA-256 of every model artifact file, by name."""
    return {p.name: file_sha256(p) for p in sorted(model_dir.iterdir()) if p.is_file()}


def config_hash(config: dict) -> str:
    """SHA-256 of the config without its own ``config_sha256`` field."""
    return sha256({k: v for k, v in config.items() if k != "config_sha256"})


def verify_frozen(ws: Workspace, config: dict | None = None) -> dict:
    """Check that a frozen configuration exists and verifies; the gate before any test access.

    Raises:
        TestGateError: If there is no frozen config, a hash differs, or the
            model artifacts changed since the freeze.
    """
    try:
        config = config or read_config(ws)
    except ProtocolError as error:
        raise TestGateError(f"Test split locked: {error}") from error
    if "frozen" not in config or config.get("stage") != "B":
        raise TestGateError("Test split locked: run --freeze-config after all validation experiments")
    if config_hash(config) != config.get("config_sha256"):
        raise TestGateError("Test split locked: config_sha256 does not verify")
    if artifact_hashes(ws.model_dir) != config["frozen"]["model_artifacts_sha256"]:
        raise TestGateError("Test split locked: model artifacts differ from the frozen checksums")
    return config


# ---------------------------------------------------------------- data

def load_split(path: Path):
    """Load one saved split (a module-level hook so tests can poison test access)."""
    return load_from_disk(str(path))


@dataclass
class SplitData:
    """Sentences of one split with their cluster ids, and derived samples."""

    split: str
    sentences: list[tuple[int, list[str]]]
    cluster_unit: str
    samples: list[ev.Sample] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.samples = list(ev.iter_samples(self.sentences))


def load_sentences(split: str, ws: Workspace, limit: int | None = None) -> SplitData:
    """Load a processed split with article clusters; the test split requires :func:`verify_frozen`.

    Articles come from the raw split: level-1 headings start a new article and
    each processed sentence maps to its article through ``source_row_id``. If
    fewer than two articles are found, ``source_row_id`` groups are used.
    """
    if split == "test":
        verify_frozen(ws)
    elif split != "validation":
        raise ValueError(f"split must be 'validation' or 'test', got {split!r}")
    processed = load_split(ws.processed_dir / split)
    rows = processed["source_row_id"]
    articles = stats.article_ids(text_column(load_split(ws.raw_dir / split)))
    unit = "article"
    if len(set(articles)) < 2:
        articles, unit = list(range(max(rows) + 1)), "source_row_id"
    data = [(articles[r], t) for r, t in zip(rows, processed["tokens"])]
    return SplitData(split, data[:limit] if limit else data, unit)


# ---------------------------------------------------------------- evaluation helpers

def scorer_for(config: ev.Config, predictor: MarkovPredictor) -> Callable:
    """The scorer of a configuration: the Phase 4 engine, or exact interpolation."""
    if config.family == "interpolation":
        return ev.interpolation_scorer(InterpolatedModel(predictor.models, config.weights))
    return ev.engine_scorer(predictor, config)


def tally_result(config: ev.Config, tally: ev.Tally) -> dict:
    """Metrics plus per-cluster tallies of one configuration."""
    return dict(config_id=config.config_id, family=config.family, strategy=config.strategy,
                max_order=config.max_order, weights=list(config.weights) if config.weights else None,
                **tally.metrics(), clusters=[[c, *row] for c, row in sorted(tally.clusters.items())])


def evaluate_configs(configs: Sequence[ev.Config], data: SplitData, predictor: MarkovPredictor,
                     vocabulary) -> tuple[dict, dict]:
    """Evaluate each configuration in one streaming pass; returns (results, seconds)."""
    results, seconds = {}, {}
    for config in configs:
        start = perf_counter()
        tally = ev.evaluate(data.samples, scorer_for(config, predictor), vocabulary)
        seconds[config.config_id] = perf_counter() - start
        results[config.config_id] = tally_result(config, tally)
        log(f"{data.split} {config.config_id}: top3 {results[config.config_id]['top3']:.4f} "
            f"({seconds[config.config_id]:.1f}s)")
    return results, seconds


def model_bytes(ws: Workspace, max_order: int) -> dict[str, int]:
    """Compressed and uncompressed bytes of the artifacts for orders 0..max_order."""
    files = json.loads((ws.model_dir / "metadata.json").read_text())["model_files"]
    orders = [files[str(k)] for k in range(max_order + 1)]
    return dict(compressed=sum(f["compressed"] for f in orders), uncompressed=sum(f["uncompressed"] for f in orders))


def suggester_for(config: ev.Config, predictor: MarkovPredictor) -> Callable:
    """A callable(context) -> top-5 words, used for latency (prediction only, no target lookup)."""
    if config.family == "interpolation":
        model = InterpolatedModel(predictor.models, config.weights)
        return lambda ctx: model.top_k(ctx, ev.MAX_K)
    return lambda ctx: predictor.predict_tokens(ctx, config.max_order, ev.MAX_K, config.family)


# ---------------------------------------------------------------- summary store

def summary_path(ws: Workspace, limit: int | None) -> Path:
    """Full runs write the locked summary; smoke runs write under ``results/logs/smoke/``."""
    if limit:
        return ws.logs_dir / "smoke" / f"evaluation_summary_limit{limit}.json"
    return ws.metrics_dir / "evaluation_summary.json"


def read_summary(path: Path) -> dict:
    """The stored summary, or an empty one."""
    if path.is_file():
        return json.loads(path.read_text())
    return dict(deterministic={}, run={})


def results_digest(summary: dict) -> str:
    """SHA-256 of the canonical deterministic block."""
    return sha256(summary["deterministic"])


def store(path: Path, summary: dict, split: str, name: str, det: dict, run: dict, inputs: str) -> None:
    """Record one experiment's results atomically and refresh the digest."""
    record(summary, split, name, det, run, inputs)
    write_json(path, summary)


def record(summary: dict, split: str, name: str, det: dict, run: dict, inputs: str) -> None:
    """Collect one experiment in memory before publishing a complete result."""
    summary["deterministic"].setdefault(split, {})[name] = dict(det, inputs_digest=inputs)
    summary["run"].setdefault(split, {})[name] = dict(run, utc=datetime.now(timezone.utc).isoformat(),
                                                      python=platform.python_version(),
                                                      platform=platform.platform(), machine=platform.machine(),
                                                      cpu_count=os.cpu_count())
    summary["results_digest"] = results_digest(summary)


def inputs_digest(config: dict, ws: Workspace, split: str, name: str, limit: int | None, extra=None) -> str:
    """Digest of everything an experiment depends on (protocol, models, split, limit, extra)."""
    return sha256(dict(protocol=config["protocol_sha256"], models=artifact_hashes(ws.model_dir), split=split,
                       experiment=name, limit=limit, extra=extra))


# ---------------------------------------------------------------- orchestration

@dataclass
class Session:
    """Lazily loaded shared state for one command."""

    ws: Workspace
    limit: int | None = None
    init_seconds: float | None = None
    _predictor: MarkovPredictor | None = None
    _data: dict = field(default_factory=dict)

    @property
    def predictor(self) -> MarkovPredictor:
        if self._predictor is None:
            start = perf_counter()
            self._predictor = MarkovPredictor.from_directory(self.ws.model_dir, verify=True)
            self.init_seconds = perf_counter() - start
            log(f"models loaded in {self.init_seconds:.1f}s")
        return self._predictor

    def data(self, split: str) -> SplitData:
        if split not in self._data:
            self._data[split] = load_sentences(split, self.ws, self.limit)
        return self._data[split]


def family_winners(results: dict) -> dict[str, dict]:
    """The selection-rule winner of each family, and ``overall`` among those winners."""
    rows = [r for r in results.values()]
    winners = {f: stats.select([r for r in rows if r["family"] == f]) for f in FAMILIES
               if any(r["family"] == f for r in rows)}
    if len(winners) == len(FAMILIES):
        winners["overall"] = stats.select(list(winners.values()))
    return winners


def config_results(det_split: dict) -> dict:
    """All per-config results of one split, across the family experiments."""
    out = {}
    for name in ("strict", "backoff", "interpolation", "frozen"):
        out.update(det_split.get(name, {}).get("configs", {}))
    return out


def analysis_set(protocol: dict, results: dict) -> list[ev.Config]:
    """Baseline plus the winner of each family (the configurations analysed in depth)."""
    configs = {c.config_id: c for c in candidate_configs(protocol)}
    winners = family_winners(results)
    ids = [protocol["baseline"]] + [winners[f]["config_id"] for f in FAMILIES if f in winners]
    return [configs[i] for i in dict.fromkeys(ids)]


def experiment_configs(name: str, protocol: dict, results: dict) -> list[str] | None:
    """Config ids a dependent validation experiment covers (None for independent experiments).

    Error analysis covers the baseline and the family winners; the bootstrap
    covers every strict and backoff configuration plus the interpolation winner;
    prefix completion adds the interpolation winner to all strict and backoff configs.
    """
    if name == "error-analysis":
        return [c.config_id for c in analysis_set(protocol, results)]
    winner = family_winners(results)["interpolation"]["config_id"]
    if name == "bootstrap":
        return [cid for cid, r in results.items() if r["family"] != "interpolation"] + [winner]
    if name == "prefix":
        return [winner]  # prefix-aware exact interpolation for the selected weights
    return None


def comparisons_for(ids: Sequence[str], baseline: str, results: dict) -> list[tuple[str, str]]:
    """Paired differences: every config vs the baseline, best strict and best backoff."""
    winners = family_winners({i: results[i] for i in ids})
    refs = [baseline] + [winners[f]["config_id"] for f in ("strict", "backoff") if f in winners]
    return [(a, b) for b in dict.fromkeys(refs) for a in ids if a != b]


DEPENDENT = ("prefix", "error-analysis", "bootstrap")  # need the family results first


def run_validation(session: Session, name: str, rerun: bool = False) -> None:
    """Run one validation experiment (idempotent unless ``rerun``)."""
    config = read_config(session.ws)
    if "frozen" in config and not session.limit:
        raise ProtocolError("The configuration is frozen; validation results can no longer change")
    path = summary_path(session.ws, session.limit)
    summary = read_summary(path)
    stored = summary["deterministic"].get("validation", {})
    results = config_results(stored)
    extra = None
    if name in DEPENDENT:
        missing = [f for f in FAMILIES if f not in stored]
        if missing:
            raise ProtocolError(f"Run the {', '.join(missing)} experiment(s) first")
        extra = experiment_configs(name, config["protocol"], results)
    digest = inputs_digest(config, session.ws, "validation", name, session.limit, extra)
    if not rerun and stored.get(name, {}).get("inputs_digest") == digest:
        log(f"{name}: results exist with matching inputs; skipped (use --rerun)")
        return
    det, run = compute_validation(session, name, config["protocol"], results, extra)
    store(path, summary, "validation", name, det, run, digest)
    from src import reporting
    reporting.write_result_files(session.ws, read_summary(path), config, smoke=bool(session.limit))
    log(f"{name}: written to {path}")


def compute_validation(session: Session, name: str, protocol: dict, results: dict,
                       extra: list[str] | None) -> tuple[dict, dict]:
    """Dispatch one validation experiment to :mod:`src.experiment_runs`."""
    from src import experiment_runs as runs
    configs = {c.config_id: c for c in candidate_configs(protocol)}
    if name == "bootstrap":
        same_order = [(f"B{k}", f"M{k}") for k in range(1, 4) if f"B{k}" in extra and f"M{k}" in extra]
        pairs = list(dict.fromkeys(comparisons_for(extra, protocol["baseline"], results) + same_order))
        return runs.bootstrap_experiment(results, extra, pairs, protocol["bootstrap"])
    predictor, data = session.predictor, session.data("validation")
    vocabulary = predictor.models[0][()]
    if name == "samples":
        return runs.samples_experiment(data, vocabulary)
    if name in FAMILIES:
        return runs.family_experiment([c for c in configs.values() if c.family == name], data, predictor, vocabulary)
    if name == "coverage":
        return runs.coverage_experiment(range(predictor.max_order + 1), data, predictor)
    if name == "prefix":
        p = protocol["prefix"]
        return runs.prefix_experiment([c for c in configs.values() if c.family != "interpolation"], p["lengths"],
                                      p["comparison_min_characters"], data, predictor, [configs[i] for i in extra])
    if name == "latency":
        det, run = runs.latency_experiment(list(configs.values()), data, predictor, protocol["latency"])
        return det, dict(run, init_seconds_verified_load=session.init_seconds)
    if name == "error-analysis":
        e = protocol["error_analysis"]
        return runs.error_experiment([configs[i] for i in extra], data, predictor, vocabulary, e["seed"],
                                     e["examples_per_category"])
    raise ValueError(f"Unknown validation experiment {name!r}")


def run_training_size(session: Session, rerun: bool = False) -> None:
    """Experiment D (train split only, evaluated on validation)."""
    from src import experiment_runs as runs
    config = read_config(session.ws)
    if "frozen" in config and not session.limit:
        raise ProtocolError("The configuration is frozen; validation results can no longer change")
    path = summary_path(session.ws, session.limit)
    summary = read_summary(path)
    digest = inputs_digest(config, session.ws, "validation", "training-size", session.limit)
    if not rerun and summary["deterministic"].get("validation", {}).get("training-size", {}).get(
            "inputs_digest") == digest:
        log("training-size: results exist with matching inputs; skipped (use --rerun)")
        return
    train = load_split(session.ws.processed_dir / "train")["tokens"]
    from src.preprocessing import load_sentence_splitter
    meta = json.loads((session.ws.model_dir / "metadata.json").read_text())
    det, run = runs.training_size_experiment(session.ws, train, session.data("validation"),
                                             config["protocol"]["training_size"], load_sentence_splitter(), meta)
    store(path, summary, "validation", "training-size", det, run, digest)
    from src import reporting
    reporting.write_result_files(session.ws, read_summary(path), config, smoke=bool(session.limit))


def freeze_config(ws: Workspace) -> dict:
    """Stage B: record the selected configurations and their validation evidence, then lock.

    Raises:
        ProtocolError: If already frozen, validation results are incomplete or
            were produced under another protocol.
    """
    config = read_config(ws)
    if "frozen" in config:
        raise ProtocolError("Already frozen; refusing to overwrite the frozen configuration")
    summary = read_summary(summary_path(ws, None))
    validation = summary["deterministic"].get("validation", {})
    missing = [e for e in EXPERIMENTS if e not in validation]
    if missing:
        raise ProtocolError(f"Validation results incomplete: {missing}")
    for name in EXPERIMENTS:
        extra = experiment_configs(name, config["protocol"], config_results(validation))
        if validation[name]["inputs_digest"] != inputs_digest(config, ws, "validation", name, None, extra):
            raise ProtocolError(f"Validation '{name}' was produced with other inputs; rerun it")
    results = config_results(validation)
    winners = family_winners(results)
    evidence_keys = ("n_samples", "top1_hits", "top3_hits", "top5_hits", "rr_sum", "mrr5", "context_hits",
                     "suggestion_hits")
    frozen_ids = [c.config_id for c in analysis_set(config["protocol"], results)]
    model_meta = json.loads((ws.model_dir / "metadata.json").read_text())
    config["frozen"] = dict(
        configs={cid: dict(family=results[cid]["family"], max_order=results[cid]["max_order"],
                           weights=results[cid]["weights"],
                           validation_evidence={k: results[cid][k] for k in evidence_keys})
                 for cid in frozen_ids},
        family_winners={f: winners[f]["config_id"] for f in FAMILIES},
        recommended=winners["overall"]["config_id"], baseline=config["protocol"]["baseline"],
        model_artifacts_sha256=artifact_hashes(ws.model_dir),
        training_fingerprint=model_meta["training_fingerprint"],
        validation_results_digest=sha256(validation),
        git=dict(commit=None, dirty=None, note="not a git repository (informational)"),
        frozen_utc=datetime.now(timezone.utc).isoformat())
    config["stage"] = "B"
    config["config_sha256"] = config_hash(config)
    write_json(ws.config_path, config)
    return config


def selection_hash(frozen: dict) -> str:
    """Hash of the frozen selection without its timestamp and git note (keeps ``results_digest`` stable)."""
    return sha256({k: v for k, v in frozen.items() if k not in ("frozen_utc", "git")})


def run_test(session: Session) -> dict:
    """Evaluate the frozen configurations once on the test split (descriptive analyses included)."""
    from src import experiment_runs as runs
    from src import reporting
    config = verify_frozen(session.ws)
    protocol, frozen = config["protocol"], config["frozen"]
    configs = [c for c in candidate_configs(protocol) if c.config_id in frozen["configs"]]
    data = session.data("test")
    predictor = session.predictor
    vocabulary = predictor.models[0][()]
    path = summary_path(session.ws, None)
    summary = read_summary(path)
    digest = inputs_digest(config, session.ws, "test", "frozen", None, selection_hash(frozen))
    steps = {"samples": lambda: runs.samples_experiment(data, vocabulary),
             "frozen": lambda: runs.family_experiment(configs, data, predictor, vocabulary),
             "coverage": lambda: runs.coverage_experiment(sorted({c.max_order for c in configs}), data, predictor),
             "prefix": lambda: runs.prefix_experiment(
                 [c for c in configs if c.family != "interpolation"], protocol["prefix"]["lengths"],
                 protocol["prefix"]["comparison_min_characters"], data, predictor,
                 [c for c in configs if c.family == "interpolation" and c.config_id == frozen["recommended"]]),
             "error-analysis": lambda: runs.error_experiment(
                 configs, data, predictor, vocabulary, protocol["error_analysis"]["seed"],
                 protocol["error_analysis"]["examples_per_category"])}
    previous = summary["deterministic"].pop("test", {})
    for name, step in steps.items():
        det, run = step()
        record(summary, "test", name, det, run, digest)
        log(f"test {name} done")
    results = summary["deterministic"]["test"]["frozen"]["configs"]
    ids = list(frozen["configs"])
    det, run = runs.bootstrap_experiment(results, ids, comparisons_for(ids, frozen["baseline"], results),
                                         protocol["bootstrap"])
    record(summary, "test", "bootstrap", det, run, digest)
    for name, existing in previous.items():
        if summary["deterministic"]["test"].get(name) != existing:
            raise reporting.ReproductionError(f"Test {name} differs from its saved result")
    reporting.write_test_csv(session.ws, summary, config)
    if previous.keys() == summary["deterministic"]["test"].keys():
        return read_summary(path)
    write_json(path, summary)
    reporting.write_result_files(session.ws, summary, config, smoke=False)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m src.experiments", description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("validation", "test"))
    parser.add_argument("--experiment", choices=EXPERIMENTS + ("all",))
    parser.add_argument("--register-protocol", action="store_true")
    parser.add_argument("--amend-protocol", metavar="REASON")
    parser.add_argument("--freeze-config", action="store_true")
    parser.add_argument("--limit-sentences", type=int, metavar="N", help="smoke run on the first N sentences")
    parser.add_argument("--rerun", action="store_true", help="recompute even if inputs are unchanged")
    parser.add_argument("--report", action="store_true", help="regenerate CSV files and the Markdown report")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="output root (configs/, results/, models/)")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns a non-zero exit code on any failure."""
    parser = build_parser()
    args = parser.parse_args(argv)
    ws = Workspace(args.root, args.processed_dir, args.raw_dir, args.model_dir)
    session = Session(ws, args.limit_sentences)
    try:
        if args.register_protocol or args.amend_protocol:
            config = register_protocol(ws, args.amend_protocol)
            print(f"protocol_sha256 {config['protocol_sha256']}")
        if args.freeze_config:
            config = freeze_config(ws)
            print(f"frozen: recommended {config['frozen']['recommended']}; config_sha256 {config['config_sha256']}")
        if args.split == "test":
            if args.limit_sentences or args.experiment:
                parser.error("--split test runs every frozen analysis once on the full split")
            summary = run_test(session)
            print(f"test done; results_digest {summary['results_digest']}")
        elif args.experiment == "training-size":
            run_training_size(session, args.rerun)
        elif args.experiment:
            names = VALIDATION_EXPERIMENTS + ("training-size",) if args.experiment == "all" else (args.experiment,)
            for name in names:
                if name == "training-size":
                    run_training_size(session, args.rerun)
                else:
                    run_validation(session, name, args.rerun)
        elif args.split == "validation":
            parser.error("--split validation needs --experiment NAME (or all)")
        if args.report:
            from src import reporting
            reporting.write_result_files(ws, read_summary(summary_path(ws, None)), read_config(ws), smoke=False)
            reporting.write_report(ws)
    except (TestGateError, ProtocolError, FileExistsError, AssertionError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    from src.experiments import main as _main  # run inside the importable module instance
    raise SystemExit(_main())
