"""Phase 5 tests: hand-computed fixture metrics, interpolation, gate, bootstrap and hygiene.

Run from the project root: ``python -m unittest tests.test_evaluation``.
Expectations come from the hand-computed values in the Phase 5 specification,
not from this code. Integration tests on the real artifacts share one
predictor and skip with a reason if the artifacts are missing.
"""

from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
import io
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from datasets import Dataset
from matplotlib.figure import Figure

from src import evaluation as ev
from src import experiments as ex
from src import experiment_runs as runs
from src import markov as m
from src import stats
from src.interpolation import InterpolatedModel, InterpolationError, check_weights
from src.prediction import DEFAULT_MODEL_DIR, MarkovPredictor
from src.preprocessing import tokenize
from tests.test_preprocessing import punkt_installed

TRAIN = [["i", "like", "machine", "learning"], ["i", "like", "natural", "language"],
         ["i", "like", "machine", "translation"], ["you", "like", "natural", "language"]]
VALIDATION = [["i", "like", "machine", "translation"], ["you", "like", "natural", "language", "models"],
              ["i", "like", "music"], ["we", "like", "machine", "learning"]]
EXPECTED = {  # config: (top1, top3, top5, MRR@5, context hits, suggestion hits), out of 4
    "M0": (0, 1, 1, Fraction(1, 12), 4, 4), "M1": (2, 3, 3, Fraction(5, 8), 3, 3),
    "M2": (2, 3, 3, Fraction(5, 8), 3, 3), "M3": (1, 2, 2, Fraction(3, 8), 2, 2),
    "B1": (2, 3, 3, Fraction(5, 8), 3, 4), "B2": (2, 3, 3, Fraction(5, 8), 3, 4),
    "B3": (2, 3, 3, Fraction(5, 8), 2, 4)}
PUNKT = "NLTK Punkt is not installed; run: python -c \"import nltk; nltk.download('punkt_tab')\""


def fixture_models(sentences=TRAIN) -> dict:
    return {x.order: x for x in m.train_markov_models(sentences, max_order=3)}


def config(cid: str) -> ev.Config:
    family = {"M": "strict", "B": "backoff"}[cid[0]]
    return ev.Config(cid, family, int(cid[1]))


@unittest.skipUnless(punkt_installed(), PUNKT)
class FixtureMetricTests(unittest.TestCase):
    """Hand-computed metrics on the fixture."""

    @classmethod
    def setUpClass(cls):
        cls.models = fixture_models()
        cls.p = MarkovPredictor(cls.models)
        cls.vocab = cls.models[0][()]
        cls.samples = list(ev.iter_samples(enumerate(VALIDATION)))

    def tally(self, cid):
        return ev.evaluate(self.samples, ev.engine_scorer(self.p, config(cid)), self.vocab).metrics()

    def test_context_target_construction_and_exclusions(self):
        self.assertEqual([(c, t) for _, c, t in self.samples],
                         [(("i", "like", "machine"), "translation"), (("you", "like", "natural"), "language"),
                          (("like", "natural", "language"), "models"), (("we", "like", "machine"), "learning")])
        stats_ = ev.sample_statistics(VALIDATION)
        self.assertEqual((stats_["eligible_samples"], stats_["excluded_positions"], stats_["total_tokens"],
                          stats_["sentences_without_samples"]), (4, 12, 16, 1))

    def test_no_cross_sentence_samples(self):
        for cluster, context, target in self.samples:
            sentence = VALIDATION[cluster]
            joined = list(context) + [target]
            self.assertTrue(any(sentence[i:i + 4] == joined for i in range(len(sentence) - 3)))

    def test_identical_targets_across_orders(self):
        for cid in EXPECTED:
            self.assertEqual(self.tally(cid)["n_samples"], 4)

    def test_topk_mrr_and_coverage_table(self):
        for cid, (t1, t3, t5, mrr, ctx, sug) in EXPECTED.items():
            r = self.tally(cid)
            self.assertEqual((r["top1_hits"], r["top3_hits"], r["top5_hits"], r["context_hits"],
                              r["suggestion_hits"]), (t1, t3, t5, ctx, sug), cid)
            self.assertAlmostEqual(r["mrr5"], float(mrr), places=12, msg=cid)
            self.assertTrue(r["top1"] <= r["mrr5"] <= r["top5"])

    def test_empty_predictions_count_as_incorrect(self):
        r = self.tally("M3")
        self.assertEqual(r["n_samples"] - r["suggestion_hits"], 2)
        self.assertEqual(r["top5_hits"], 2)
        self.assertEqual(r["top5"], 2 / 4)

    def test_oov_statistics(self):
        o = ev.oov_statistics(VALIDATION, self.samples, self.vocab)
        self.assertEqual((o["oov_targets"], o["evaluation_vocabulary"], o["distinct_unseen_types"],
                          o["samples_with_oov_in_context"]), (1, 11, 3, 1))
        self.assertEqual(o["top_unseen_targets"], [["models", 1]])

    def test_backoff_frequencies_and_comparison(self):
        b3, m3 = self.tally("B3"), self.tally("M3")
        self.assertEqual(b3["used_orders"], {"0": 1, "2": 1, "3": 2})
        self.assertEqual((b3["top3_hits"] - m3["top3_hits"]) / 4, 0.25)
        self.assertEqual((b3["top3_hits"] - m3["top3_hits"]) / m3["top3_hits"], 0.5)
        self.assertEqual((b3["suggestion_hits"] - m3["suggestion_hits"]) / 4, 0.5)

    def test_perplexity_statuses(self):
        m0, m1, m2, m3 = (self.tally(c) for c in ("M0", "M1", "M2", "M3"))
        self.assertEqual((m0["ppl_iv_status"], m0["n_iv"]), ("finite", 3))
        self.assertAlmostEqual(m0["ppl_iv"], 2 ** (11 / 3), places=9)
        self.assertAlmostEqual(m0["h_iv_bits"], 11 / 3, places=12)
        for r in (m1, m2):
            self.assertEqual(r["ppl_iv_status"], "finite")
            self.assertAlmostEqual(r["ppl_iv"], 2 ** (2 / 3), places=9)
        self.assertEqual((m3["ppl_iv_status"], m3["ppl_iv"], m3["abstain_iv"]), ("undefined", None, 1))
        self.assertEqual((m0["ppl_all_status"], m0["ppl_all"]), ("infinite", None))

    def test_zero_probability_event(self):
        t = ev.evaluate([(0, ("x", "y", "like"), "language")], ev.engine_scorer(self.p, config("M1")), self.vocab)
        r = t.metrics()
        self.assertEqual((r["ppl_iv_status"], r["zero_iv"], r["ppl_iv"]), ("infinite", 1, None))

    def test_context_coverage_monotone(self):
        cov = ev.context_coverage(self.samples, self.p)
        self.assertEqual([cov[k]["observed"] for k in range(4)], [4, 3, 3, 2])

    def test_token_and_text_api_parity(self):
        rng = random.Random(0)
        for _, context, _ in rng.sample(self.samples, 4):
            self.assertEqual(tokenize(" ".join(context)), list(context))
            for k in range(4):
                for strategy in ("strict", "backoff"):
                    a = self.p.predict_tokens(context, k, 5, strategy)
                    b = self.p.predict_next(" ".join(context), k, 5, strategy)
                    self.assertEqual((a.suggestions, a.attempts, a.used_order), (b.suggestions, b.attempts, b.used_order))

    def test_prefix_completion(self):
        r = self.p.complete_tokens(["i", "like", "machine"], "t", 3, 5, "backoff")
        self.assertEqual(r.suggestions[0].word, "translation")
        data = ex.SplitData("validation", list(enumerate(VALIDATION + [["you", "like", "natural", "art"]])), "fixture")
        det, _ = runs.prefix_experiment([config("B3")], [1, 2, 3], 4, data, self.p)
        self.assertEqual({row["n"] for row in det["rows"].values()}, {4})  # 'art' (3 chars) excluded
        self.assertEqual(det["eligible"], {"1": 5, "2": 5, "3": 4})  # 'art' eligible for L = 1, 2 only
        # B3, prefix length 1: 't' -> translation, 'l' -> language, 'l' after (we like machine) backs off to
        # (like machine) -> learning: all rank 1; 'models' is OOV.
        self.assertEqual(det["rows"]["B3|1"]["top1_hits"], 3)


class InterpolationTests(unittest.TestCase):
    """Exact interpolation against hand-computed values and a dense oracle."""

    @classmethod
    def setUpClass(cls):
        cls.models = fixture_models()
        cls.balanced = InterpolatedModel(cls.models, (0.25, 0.25, 0.25, 0.25))

    def test_weight_validity(self):
        for bad in ((0.5, 0.6), (-0.1, 1.1), (0.0, 1.0), ()):
            with self.assertRaises(InterpolationError):
                check_weights(bad)
        self.assertEqual(len(check_weights((1 / 3, 1 / 3, 1 / 3))), 3)

    def test_hand_computed_probabilities(self):
        ctx = ("i", "like", "machine")
        self.assertAlmostEqual(self.balanced.probability(ctx, "translation"), 25 / 64, places=15)
        self.assertAlmostEqual(self.balanced.probability(ctx, "learning"), 25 / 64, places=15)
        self.assertEqual([w for w, _ in self.balanced.top_k(ctx, 5)],
                         ["learning", "translation", "like", "i", "language"])
        self.assertAlmostEqual(self.balanced.probability(("you", "like", "natural"), "language"), 25 / 32, places=15)

    def test_unavailable_component_renormalizes(self):
        ctx = ("we", "like", "machine")
        weights = [c.weight for c in self.balanced.components(ctx)]
        self.assertEqual([c.order for c in self.balanced.components(ctx)], [0, 1, 2])
        for w in weights:
            self.assertAlmostEqual(w, 1 / 3, places=15)
        self.assertAlmostEqual(self.balanced.probability(ctx, "learning"), 17 / 48, places=15)

    def test_normalized_and_oracle(self):
        rng = random.Random(0)
        words = sorted(self.models[0][()]) + ["zzz"]
        for weights in ((0.25,) * 4, (0.4, 0.3, 0.2, 0.1), (0.1, 0.9), (1 / 3,) * 3):
            model = InterpolatedModel(self.models, weights)
            for _ in range(30):
                ctx = tuple(rng.choice(words) for _ in range(3))
                dense = model.dense_distribution(ctx)
                self.assertTrue(math.isclose(math.fsum(dense.values()), 1, abs_tol=1e-9))
                oracle = sorted(dense.items(), key=lambda i: (-i[1], i[0]))[:5]
                self.assertEqual(model.top_k(ctx, 5), oracle)
                for prefix in ("l", "m", "n"):
                    naive = sorted(((w, p) for w, p in dense.items() if w.startswith(prefix)),
                                   key=lambda i: (-i[1], i[0]))[:5]
                    self.assertEqual(model.top_k(ctx, 5, prefix), naive)

    def test_ties_resolved_by_word_on_a_tie_heavy_corpus(self):
        rng = random.Random(7)
        words = [f"{c}{d}" for c in "zyxwvu" for d in "ba"]
        rng.shuffle(words)
        corpus = [[rng.choice(words) for _ in range(rng.randint(2, 6))] for _ in range(120)]
        models = fixture_models(corpus)
        for weights in ((0.25,) * 4, (0.1, 0.2, 0.3, 0.4), (0.5, 0.5)):
            model = InterpolatedModel(models, weights)
            for _ in range(40):
                ctx = tuple(rng.choice(words) for _ in range(3))
                dense = model.dense_distribution(ctx)
                for prefix in (None, "z", "x"):
                    expected = sorted(((w, p) for w, p in dense.items() if prefix is None or w.startswith(prefix)),
                                      key=lambda i: (-i[1], i[0]))[:5]
                    self.assertEqual(model.top_k(ctx, 5, prefix), expected)

    def test_ties_in_prefix_union_resolved_by_word(self):
        words = [f"w{i}" for i in range(10)]
        model = InterpolatedModel(fixture_models([["hub", w] for w in words]), (0.5, 0.5))
        dense = model.dense_distribution(("hub",))
        expected = sorted(((w, p) for w, p in dense.items() if w.startswith("w")), key=lambda i: (-i[1], i[0]))[:5]
        self.assertEqual(model.top_k(("hub",), 5, "w"), expected)
        self.assertEqual([w for w, _ in expected], words[:5])

    def test_target_probability_outside_top_k(self):
        ctx = ("i", "like", "machine")
        top2 = [w for w, _ in self.balanced.top_k(ctx, 2)]
        self.assertNotIn("you", top2)
        self.assertAlmostEqual(self.balanced.probability(ctx, "you"), 0.25 * 1 / 16, places=15)

    def test_iv_perplexity_finite(self):
        samples = list(ev.iter_samples(enumerate(VALIDATION)))
        r = ev.evaluate(samples, ev.interpolation_scorer(self.balanced), self.models[0][()]).metrics()
        self.assertEqual((r["ppl_iv_status"], r["ppl_all_status"]), ("finite", "infinite"))


class BootstrapAndSubsetTests(unittest.TestCase):
    """Paired cluster bootstrap and training subsets."""

    def test_identical_models_zero_difference(self):
        rows = {1: [3, 1, 2, 2, 1.5], 2: [5, 2, 3, 4, 2.5], 7: [2, 0, 1, 1, 0.5]}
        a = stats.paired_bootstrap({"A": rows, "B": dict(rows)}, [("A", "B")], 200, 1)
        self.assertEqual(a["differences"][0]["top3"], [0.0, 0.0])
        self.assertEqual(a, stats.paired_bootstrap({"A": rows, "B": dict(rows)}, [("A", "B")], 200, 1))
        self.assertEqual(a["clusters"], 3)

    def test_resampling_unit_is_the_cluster(self):
        rows = {1: [100, 100, 100, 100, 100.0], 2: [1, 0, 0, 0, 0.0]}
        boot = stats.paired_bootstrap({"A": rows}, [], 300, 3)
        low, high = boot["configs"]["A"]["top3"]
        self.assertEqual((low, high), (0.0, 1.0))

    def test_article_ids(self):
        rows = ["", " = A = \n", " text \n", " = = Sub = = \n", " more \n", " = B = \n", " x \n"]
        self.assertEqual(stats.article_ids(rows), [-1, 0, 0, 0, 0, 1, 1])

    def test_training_subsets(self):
        sentences = [["a"] * n for n in (3, 5, 2, 7, 4, 6)]
        subsets = runs.training_subsets(sentences, [4, 10, 100, "full"], seed=5)
        again = runs.training_subsets(sentences, [4, 10, 100, "full"], seed=5)
        self.assertEqual(subsets, again)
        for s in subsets:
            prefix = s["indices"]
            self.assertEqual(s["actual_tokens"], sum(len(sentences[i]) for i in prefix))
            if not s["full_corpus"]:
                self.assertGreaterEqual(s["actual_tokens"], s["budget"])
                self.assertLess(s["actual_tokens"] - len(sentences[prefix[-1]]), s["budget"])
        for a, b in zip(subsets, subsets[1:]):
            self.assertEqual(b["indices"][:len(a["indices"])], a["indices"])
        self.assertTrue(subsets[2]["full_corpus"] and subsets[3]["full_corpus"])

    def test_learning_curve_monotone_on_synthetic_corpus(self):
        models_small, models_big = fixture_models(TRAIN[:2]), fixture_models(TRAIN)
        samples = list(ev.iter_samples(enumerate(VALIDATION)))
        cov = [sum(1 for _, c, _ in samples if mm[3].get(c)) for mm in (models_small, models_big)]
        self.assertLessEqual(cov[0], cov[1])
        self.assertLessEqual(len(models_small[0][()]), len(models_big[0][()]))


def write_fixture_workspace(root: Path) -> ex.Workspace:
    """A tiny workspace: raw and processed splits plus fixture models."""
    raw = {"validation": [" = V = \n", " i like machine translation . \n", " = W = \n", " x \n", " y \n", " z \n"],
           "test": [" = T = \n", " i like machine learning . \n"]}
    processed = {"validation": [(1, VALIDATION[0]), (3, VALIDATION[1]), (4, VALIDATION[2]), (5, VALIDATION[3])],
                 "test": [(1, ["i", "like", "machine", "learning"])], "train": [(0, t) for t in TRAIN]}
    for name, rows in raw.items():
        Dataset.from_dict({"text": rows}).save_to_disk(str(root / "raw" / name))
    for name, rows in processed.items():
        Dataset.from_dict({"source_row_id": [r for r, _ in rows], "tokens": [t for _, t in rows]}).save_to_disk(
            str(root / "processed" / name))
    model_dir = root / "models_in"
    files = {str(k): m.save_model(x, model_dir / f"order_{k}.jsonl.gz") for k, x in fixture_models().items()}
    (model_dir / "metadata.json").write_text(json.dumps(dict(orders_trained=[0, 1, 2, 3], model_files=files,
                                                             training_fingerprint="fixture")))
    return ex.Workspace(root, root / "processed", root / "raw", model_dir)


@unittest.skipUnless(punkt_installed(), PUNKT)
class GateTests(unittest.TestCase):
    """The test split is unreachable before a verified freeze."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.ws = write_fixture_workspace(Path(self.tmp.name))
        original = ex.load_split

        def poisoned(path):
            if path.name == "test":
                raise AssertionError("test split accessed")
            return original(path)
        patcher = patch.object(ex, "load_split", poisoned)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def argv(self, *extra):
        return ["--root", str(self.ws.root), "--processed-dir", str(self.ws.processed_dir), "--raw-dir",
                str(self.ws.raw_dir), "--model-dir", str(self.ws.model_dir), *extra]

    def run_cli(self, *extra):
        with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            code = ex.main(self.argv(*extra))
        return code, err.getvalue()

    def test_gate_and_freeze(self):
        code, err = self.run_cli("--split", "test")
        self.assertEqual(code, 1)
        self.assertIn("Test split locked", err)
        self.assertEqual(self.run_cli("--register-protocol")[0], 0)
        self.assertEqual(self.run_cli("--freeze-config")[0], 1)  # validation incomplete
        for name in ex.EXPERIMENTS:
            self.assertEqual(self.run_cli("--experiment", name)[0], 0, name)
        self.assertEqual(self.run_cli("--experiment", "strict")[1].count("skipped"), 1)  # idempotent
        summary = json.loads((self.ws.metrics_dir / "evaluation_summary.json").read_text())
        self.assertEqual(summary["deterministic"]["validation"]["samples"]["clusters"], 2)
        self.assertEqual(self.run_cli("--freeze-config")[0], 0)
        self.assertEqual(self.run_cli("--freeze-config")[0], 1)  # refuses to overwrite
        self.assertEqual(self.run_cli("--experiment", "strict", "--rerun")[0], 1)  # frozen
        ex.verify_frozen(self.ws)
        self.check_test_run_and_figures()
        meta = self.ws.model_dir / "metadata.json"
        meta.write_text(meta.read_text() + " ")
        with self.assertRaises(ex.TestGateError):
            ex.verify_frozen(self.ws)

    def check_test_run_and_figures(self):
        patch.stopall()  # lift the poison: the configuration is frozen now
        self.assertEqual(self.run_cli("--split", "test")[0], 0)
        csv_text = (self.ws.metrics_dir / "test_results.csv").read_text()
        code, err = self.run_cli("--split", "test")
        self.assertEqual(code, 0)
        self.assertIn("reproduced", err)
        self.assertEqual((self.ws.metrics_dir / "test_results.csv").read_text(), csv_text)
        summary_path = self.ws.metrics_dir / "evaluation_summary.json"
        before = summary_path.read_bytes()
        with patch.object(runs, "samples_experiment", return_value=({"changed": True}, {})):
            from src.reporting import ReproductionError
            with self.assertRaisesRegex(ReproductionError, "Test samples differs"):
                self.run_cli("--split", "test")
        self.assertEqual(summary_path.read_bytes(), before)
        self.assertEqual((self.ws.metrics_dir / "test_results.csv").read_text(), csv_text)
        from src import evaluation_viz as viz
        from src import reporting
        summary = json.loads((self.ws.metrics_dir / "evaluation_summary.json").read_text())
        config = json.loads(self.ws.config_path.read_text())
        sizes = reporting.config_sizes(self.ws, viz.validation_configs(summary))
        with patch("matplotlib.figure.Figure.savefig") as save:
            figures = list(viz.all_figures(summary, config["frozen"]["recommended"], sizes))
        save.assert_not_called()
        self.assertEqual(len(figures), 15)
        for fig, facts in figures:
            self.assertIsInstance(fig, Figure)
            self.assertTrue(fig.get_suptitle() or fig.axes[0].get_title())
            self.assertTrue(all(ax.get_xlabel() or ax.get_ylabel() for ax in fig.axes))
            self.assertTrue(facts)
            self.assertIn("|", viz.facts_markdown(facts))
        json.dumps([facts for _, facts in figures], allow_nan=False)
        report = reporting.write_report(self.ws).read_text()
        self.assertEqual(report.count("**Verdict: "), 5)
        self.assertIn(summary["results_digest"], report)
        self.assertNotIn("![", report)
        for name in ("validation_results", "test_results", "prefix_completion_results", "learning_curve_results",
                     "interpolation_results", "context_coverage_results"):
            self.assertNotIn("nan", (self.ws.metrics_dir / f"{name}.csv").read_text().lower(), name)

    def test_protocol_hash_mismatch_refused(self):
        self.run_cli("--register-protocol")
        config = json.loads(self.ws.config_path.read_text())
        config["protocol"]["baseline"] = "M1"
        self.ws.config_path.write_text(json.dumps(config))
        code, err = self.run_cli("--freeze-config")
        self.assertEqual(code, 1)
        self.assertIn("protocol_sha256", err)

    def test_load_sentences_refuses_test_before_freeze(self):
        self.run_cli("--register-protocol")
        with self.assertRaises(ex.TestGateError):
            ex.load_sentences("test", self.ws, None)

    def test_verify_frozen_requires_freeze(self):
        with self.assertRaises(ex.TestGateError):
            ex.verify_frozen(self.ws)


class HygieneTests(unittest.TestCase):
    """JSON safety, atomic writes and figure helpers."""

    def test_no_nan_in_json(self):
        with self.assertRaises(ValueError):
            ex.canonical({"x": float("nan")})
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            ex.write_json(Path(tmp) / "a.json", {"x": float("inf")})

    def test_atomic_write_keeps_old_file_on_failure(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.json"
            ex.write_json(path, {"a": 1})
            with self.assertRaises(ValueError):
                ex.write_json(path, {"a": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"a": 1})
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["a.json"])


@unittest.skipUnless(punkt_installed() and (DEFAULT_MODEL_DIR / "metadata.json").is_file(),
                     f"Needs Punkt and the Phase 3 models in {DEFAULT_MODEL_DIR}")
class RealArtifactTests(unittest.TestCase):
    """Determinism and artifact integrity on the real models (one shared predictor)."""

    @classmethod
    def setUpClass(cls):
        cls.before = ex.artifact_hashes(DEFAULT_MODEL_DIR)
        cls.p = MarkovPredictor.from_directory()

    @classmethod
    def tearDownClass(cls):
        del cls.p

    def test_determinism_and_artifacts_unchanged(self):
        samples = [(0, ("one", "of", "the"), "most"), (0, ("the", "united", "states"), "army"),
                   (1, ("as", "a", "result"), "of")]
        for cid in ("M3", "B3"):
            a = ev.evaluate(samples, ev.engine_scorer(self.p, config(cid)), self.p.models[0][()]).metrics()
            b = ev.evaluate(samples, ev.engine_scorer(self.p, config(cid)), self.p.models[0][()]).metrics()
            self.assertEqual(a, b)
        interp = InterpolatedModel(self.p.models, (0.1, 0.2, 0.3, 0.4))
        dense = interp.dense_distribution(("one", "of", "the"))
        self.assertTrue(math.isclose(math.fsum(dense.values()), 1, abs_tol=1e-9))
        self.assertEqual(interp.top_k(("one", "of", "the"), 5),
                         sorted(dense.items(), key=lambda i: (-i[1], i[0]))[:5])
        self.assertEqual(ex.artifact_hashes(DEFAULT_MODEL_DIR), self.before)


if __name__ == "__main__":
    unittest.main()
