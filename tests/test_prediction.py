"""Unit, property and integration tests for the Phase 4 prediction engine.

Run from the project root: ``python -m unittest discover -s tests -t .``
Fixture tests train the Phase 3 models on a four-sentence toy corpus. Tests
that need Punkt, the real model artifacts or the raw/processed train data skip
with an explicit reason when those are missing. No network is used.
"""

import gzip
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

from src import markov as m
from src import prediction as pr
from src import prediction_cli as cli
from src import prediction_viz as viz
from src.data_loader import PROJECT_ROOT
from src.markov_pipeline import TOY
from src.pipeline import PROCESSED_DIR
from tests.test_preprocessing import punkt_installed

PUNKT_REASON = "NLTK Punkt is not installed; run: python -c \"import nltk; nltk.download('punkt_tab')\""
MODELS_PRESENT = (pr.DEFAULT_MODEL_DIR / "metadata.json").is_file()
DATA_PRESENT = (PROCESSED_DIR / "dataset_dict.json").is_file()


def toy_models(sentences=TOY) -> dict:
    """Train orders 0-3 on a fixture with the Phase 3 trainer (never hand-written counts)."""
    return {model.order: model for model in m.train_markov_models(sentences, max_order=3)}


def write_model_dir(folder: Path, models: dict) -> None:
    """Save fixture models with Phase 3 ``save_model`` plus a minimal metadata.json."""
    files = {str(k): m.save_model(model, folder / f"order_{k}.jsonl.gz") for k, model in models.items()}
    (folder / "metadata.json").write_text(json.dumps(dict(orders_trained=sorted(models), model_files=files)))


def words(result: pr.PredictionResult) -> list[str]:
    return [s.word for s in result.suggestions]


@unittest.skipUnless(punkt_installed(), PUNKT_REASON)
class FixtureTests(unittest.TestCase):
    """Tests A-R on the toy fixture."""

    @classmethod
    def setUpClass(cls):
        cls.models = toy_models()
        cls.p = pr.MarkovPredictor(cls.models)

    def assertSuggestions(self, result, expected):
        self.assertEqual(result.status, "ok")
        self.assertEqual([(s.word, s.probability) for s in result.suggestions], expected)

    def test_a_first_order(self):
        self.assertSuggestions(self.p.predict_next("like", order=1), [("machine", 0.5), ("natural", 0.5)])

    def test_b_second_order(self):
        self.assertSuggestions(self.p.predict_next("i like", order=2), [("machine", 2/3), ("natural", 1/3)])

    def test_c_third_order(self):
        self.assertSuggestions(self.p.predict_next("i like machine", order=3),
                               [("learning", 0.5), ("translation", 0.5)])

    def test_d_strict_unseen(self):
        r = self.p.predict_next("you like machine", order=3, strategy="strict")
        self.assertEqual((r.status, r.suggestions, r.backoff_applied, r.used_order),
                         ("unseen_context", (), False, None))
        self.assertEqual(r.attempts, (pr.Attempt(3, ("you", "like", "machine"), "unseen_context"),))

    def test_e_backoff_unseen(self):
        r = self.p.predict_next("you like machine", order=3)
        self.assertSuggestions(r, [("learning", 0.5), ("translation", 0.5)])
        self.assertEqual((r.used_order, r.context_used, r.backoff_applied), (2, ("like", "machine"), True))
        self.assertEqual([a.status for a in r.attempts], ["unseen_context", "selected"])

    def test_f_unknown_word_unigram(self):
        r = self.p.predict_next("unknownxyz", order=3)
        self.assertEqual(r.used_order, 0)
        self.assertSuggestions(r, [(w, c/16) for w, c in
                                   [("like", 4), ("i", 3), ("language", 2), ("machine", 2), ("natural", 2)]])
        self.assertEqual([(a.order, a.status) for a in r.attempts],
                         [(3, "insufficient_context"), (2, "insufficient_context"),
                          (1, "unseen_context"), (0, "selected")])
        self.assertEqual(r.normalized_tokens, ("unknownxyz",))

    def test_g_empty_input(self):
        for text in ("", "   ", "\n\t"):
            self.assertEqual(self.p.predict_next(text).used_order, 0)
            self.assertEqual(self.p.predict_next(text, order=2, strategy="strict").status, "insufficient_context")
            self.assertEqual(self.p.predict_next(text, order=0, strategy="strict").status, "ok")
        self.assertEqual(self.p.predict_next("?!...").normalized_tokens, ())

    def test_h_short_input(self):
        self.assertEqual(self.p.predict_next("like", order=3, strategy="strict").status, "insufficient_context")
        self.assertEqual(self.p.predict_next("like", order=3).used_order, 1)

    def test_i_top_k_not_renormalized(self):
        r = self.p.predict_next("i like", order=2, top_k=1)
        self.assertSuggestions(r, [("machine", 2/3)])

    def test_j_tie_order_independent(self):
        a = pr.MarkovPredictor(toy_models([["i", "like", "natural"], ["i", "like", "machine"]]))
        b = pr.MarkovPredictor(toy_models([["i", "like", "machine"], ["i", "like", "natural"]]))
        self.assertEqual(list(a._models[2][("i", "like")]), ["natural", "machine"])
        for p in (a, b):
            self.assertEqual(words(p.predict_next("i like", order=2)), ["machine", "natural"])

    def test_k_completion(self):
        self.assertSuggestions(self.p.complete_word("i like", "m", order=2), [("machine", 2/3)])

    def test_l_prefix_backoff(self):
        r = self.p.complete_word("i like", "l", order=2)
        self.assertEqual([a.status for a in r.attempts], ["no_prefix_match", "no_prefix_match", "selected"])
        self.assertSuggestions(r, [("like", 4/16), ("language", 2/16), ("learning", 1/16)])
        self.assertEqual(self.p.complete_word("i like", "l", order=2, strategy="strict").status, "no_prefix_match")

    def test_m_unknown_prefix(self):
        for prefix in ("zzz", "@@", "é"):
            r = self.p.complete_word("i like", prefix)
            self.assertEqual((r.status, r.suggestions), ("no_prefix_match", ()))
        r = self.p.complete_word("i like", "\u2019M")
        self.assertEqual((r.prefix, r.normalized_prefix), ("\u2019M", "'m"))

    def test_n_sentence_boundary(self):
        self.assertEqual(self.p.predict_next("I like machine. I like").to_dict()["context_used"],
                         self.p.predict_next("I like").to_dict()["context_used"])
        for text in ("I like machine learning.", "I like machine learning. "):
            r = self.p.predict_next(text)
            self.assertEqual((r.normalized_tokens, r.context_reset, r.used_order), ((), True, 0))
        self.assertEqual(self.p.current_sentence("I don't know")[0], ["i", "don't", "know"])

    def test_o_case_insensitive(self):
        results = [self.p.predict_next(t).to_dict() for t in ("I Like", "i like", "I LIKE")]
        for r in results:
            del r["input_text"]
        self.assertTrue(results[0] == results[1] == results[2])

    def test_p_probability_invariants(self):
        for text in ("", "i", "like", "i like", "like natural", "i like machine"):
            for k in range(4):
                r = self.p.predict_next(text, order=k, top_k=10)
                for s in r.suggestions:
                    self.assertTrue(0 < s.probability <= 1)
                    self.assertEqual(s.probability, s.count / r.context_count)
                self.assertLessEqual(math.fsum(s.probability for s in r.suggestions), 1 + 1e-9)
                keys = [(-s.count, s.word) for s in r.suggestions]
                self.assertEqual(keys, sorted(keys))
                self.assertEqual([s.rank for s in r.suggestions], list(range(1, len(keys) + 1)))

    def test_q_invalid_inputs(self):
        for order, error in ((-1, ValueError), (4, ValueError), (3.5, TypeError), ("3", TypeError),
                             (True, TypeError)):
            with self.assertRaises(error):
                self.p.predict_next("i like", order=order)
        for top_k, error in ((0, ValueError), (-1, ValueError), (2.5, TypeError), (True, TypeError),
                             (None, TypeError)):
            with self.assertRaises(error):
                self.p.predict_next("i like", top_k=top_k)
        with self.assertRaises(ValueError):
            self.p.predict_next("i like", strategy="foo")
        for text in (None, 3, ["i"]):
            with self.assertRaises(TypeError):
                self.p.predict_next(text)
        for prefix, error in (("", ValueError), (" ", ValueError), ("a b", ValueError), (None, TypeError)):
            with self.assertRaises(error):
                self.p.complete_word("i like", prefix)
        with self.assertRaisesRegex(ValueError, "predict_next"):
            self.p.complete_word("i like", "")

    def test_r_models_not_mutated(self):
        before, sizes = pr.model_fingerprint(self.models), {k: len(v) for k, v in self.models.items()}
        for r in (self.p.predict_next("i like"), self.p.predict_next("you like machine", strategy="strict"),
                  self.p.complete_word("i like", "zz"), self.p.predict_next("zz yy xx", order=3)):
            data = r.to_dict()
            data["suggestions"].append({"word": "x"})
            data["normalized_tokens"].append("x")
            if r.suggestions:
                with self.assertRaises(AttributeError):
                    r.suggestions[0].count = 99
        self.assertEqual(pr.model_fingerprint(self.models), before)
        self.assertEqual({k: len(v) for k, v in self.models.items()}, sizes)
        self.assertNotIn(("zz", "yy", "xx"), self.models[3].transitions)
        self.assertNotIn(("you", "like", "machine"), self.models[3].transitions)


@unittest.skipUnless(punkt_installed(), PUNKT_REASON)
class EngineBehaviourTests(unittest.TestCase):
    """Tier B: oracle, property and structural tests on the fixture."""

    @classmethod
    def setUpClass(cls):
        cls.models = toy_models()
        cls.p = pr.MarkovPredictor(cls.models)

    def test_seeded_backoff_property(self):
        rng = random.Random(0)
        pool = sorted({w for s in TOY for w in s}) + ["unknownxyz"]
        for _ in range(300):
            tokens = rng.choices(pool, k=rng.randint(0, 4))
            order = rng.randint(0, 3)
            r = self.p.predict_next(" ".join(tokens), order=order)
            expected = next(k for k in range(order, -1, -1)
                            if len(tokens) >= k and tuple(tokens[len(tokens) - k:]) in self.models[k])
            self.assertEqual(r.used_order, expected)
            context = tuple(tokens[len(tokens) - expected:])
            self.assertEqual(r.context_used, context)
            selected = self.models[expected][context]
            for s in r.suggestions:
                self.assertEqual(s.count, selected[s.word])
            self.assertEqual(r.context_count, selected.total())
            strict = self.p.predict_next(" ".join(tokens), order=order, strategy="strict")
            if expected == order:
                self.assertEqual(strict.suggestions, r.suggestions)
            else:
                self.assertEqual(strict.suggestions, ())

    def test_oracle_probabilities_and_prefix(self):
        for k, model in self.models.items():
            for context in model:
                r = self.p.predict_next(" ".join(context), order=k, top_k=100, strategy="strict")
                oracle = m.get_transition_probabilities(model, context)
                self.assertEqual({s.word: s.probability for s in r.suggestions}, oracle)
                for prefix in ("l", "m", "n", "t"):
                    c = self.p.complete_word(" ".join(context), prefix, order=k, top_k=100, strategy="strict")
                    naive = sorted(((w, n) for w, n in model[context].items() if w.startswith(prefix)),
                                   key=lambda item: (-item[1], item[0]))
                    self.assertEqual([(s.word, s.count) for s in c.suggestions], naive)

    def test_trace_lists_orders_down_to_selection(self):
        r = self.p.complete_word("you like machine", "zzz", order=3)
        self.assertEqual([a.order for a in r.attempts], [3, 2, 1, 0])
        self.assertEqual(r.status, "no_prefix_match")
        self.assertIsNone(r.used_order)

    def test_to_dict_schema(self):
        d = self.p.complete_word("i like", "m", order=2).to_dict()
        self.assertEqual(set(d), {"input_text", "normalized_tokens", "mode", "strategy", "requested_order",
                                  "used_order", "context_used", "backoff_applied", "context_count", "status",
                                  "suggestions", "backoff_trace", "context_reset", "prefix", "normalized_prefix"})
        self.assertEqual(json.loads(json.dumps(d)), d)
        self.assertNotIn("prefix", self.p.predict_next("i").to_dict())

    def test_constructor_rejects_bad_models(self):
        with self.assertRaises(pr.ModelIntegrityError):
            pr.MarkovPredictor({0: self.models[0], 2: self.models[2]})
        with self.assertRaises(pr.ModelIntegrityError):
            pr.MarkovPredictor({0: self.models[0], 1: self.models[2]})

    def test_directory_loading_and_checksums(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_model_dir(folder, self.models)
            loaded = pr.MarkovPredictor.from_directory(folder)
            self.assertEqual((loaded.max_order, sorted(loaded.checksums)), (3, [0, 1, 2, 3]))
            self.assertEqual(pr.MarkovPredictor.from_directory(folder, max_order=1).max_order, 1)
            path = folder / "order_1.jsonl.gz"
            content = gzip.decompress(path.read_bytes())
            path.write_bytes(gzip.compress(content, compresslevel=1, mtime=1))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pr.MarkovPredictor.from_directory(folder)
            self.assertTrue(any("content matches" in str(w.message) for w in caught))
            path.write_bytes(gzip.compress(content.replace(b"machine", b"machina")))
            with self.assertRaises(pr.ModelIntegrityError):
                pr.MarkovPredictor.from_directory(folder)
            with self.assertRaises(pr.ModelIntegrityError):
                pr.MarkovPredictor.from_directory(folder / "missing")


@unittest.skipUnless(punkt_installed(), PUNKT_REASON)
class CliTests(unittest.TestCase):
    """Scripted terminal sessions on a fixture model directory."""

    def run_session(self, script, argv=()):
        with TemporaryDirectory() as tmp:
            write_model_dir(Path(tmp), toy_models())
            out = []
            code = cli.main(["--model-dir", tmp, *argv], input_fn=lambda _: next(script),
                            print_fn=lambda *a: out.append(" ".join(map(str, a))))
        return code, "\n".join(out)

    def test_scripted_session(self):
        lines = ["", "i like", ":order 9", ":strategy foo", ":topk x", ":bogus", ":help",
                 ":mode word", "i like m", "i like ", ":strategy strict", ":order 1", "zz q"]
        code, out = self.run_session(_Script(lines))
        self.assertEqual(code, 0)
        for expected in ("used order 0 (backoff)", "machine", "order must be between 0 and 3",
                         "strategy must be one of", "Invalid value", "Unknown command", ":mode next|word",
                         "No prefix", "status: unseen_context"):
            self.assertIn(expected, out)
        self.assertNotIn("Traceback", out)

    def test_keyboard_interrupt_and_bad_order(self):
        code, _ = self.run_session(_Script([], KeyboardInterrupt))
        self.assertEqual(code, 0)
        code, out = self.run_session(_Script([]), argv=["--order", "7"])
        self.assertEqual((code, "order must be between" in out), (2, True))

    def test_help_subprocess_without_runpy_warning(self):
        done = subprocess.run([sys.executable, "-m", "src.prediction", "--help"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("--strategy", done.stdout)
        self.assertNotIn("RuntimeWarning", done.stderr)


class _Script:
    """An input function that replays lines, then raises ``end`` (EOF by default)."""

    def __init__(self, lines, end=EOFError):
        self.lines, self.end = list(lines), end

    def __iter__(self):
        return self

    def __next__(self):
        if not self.lines:
            raise self.end
        return self.lines.pop(0)


@unittest.skipUnless(punkt_installed(), PUNKT_REASON)
class VisualizationSmokeTests(unittest.TestCase):
    """Every figure helper returns a labelled Figure and writes no files."""

    def test_figures(self):
        p = pr.MarkovPredictor(toy_models())
        queries = ("i like", "you like machine")
        strict = {q: [p.predict_next(q, order=k, strategy="strict") for k in range(4)] for q in queries}
        backoff = {q: [p.predict_next(q, order=k) for k in range(4)] for q in queries}
        stats = {"median": 1.0, "p95": 2.0, "max": 3.0}
        figures = [viz.backoff_trace(backoff["you like machine"][3]),
                   viz.strict_vs_backoff(strict["you like machine"], backoff["you like machine"]),
                   viz.top_k_probabilities(p.predict_next("", order=0, top_k=3)),
                   viz.prefix_filter(p.predict_next("i like", order=2, strategy="strict"),
                                     p.complete_word("i like", "m", order=2, strategy="strict")),
                   viz.status_matrix(strict, backoff),
                   viz.latency({"next_word": {s: {str(k): stats for k in range(4)} for s in pr.STRATEGIES}})]
        with TemporaryDirectory() as tmp, patch("matplotlib.figure.Figure.savefig") as save:
            self.assertGreaterEqual(len(figures), 4)
            for fig in figures:
                self.assertIsInstance(fig, Figure)
                self.assertGreaterEqual(len(fig.axes), 1)
                self.assertTrue(fig.get_suptitle() or fig.axes[0].get_title())
                ax = fig.axes[0]
                self.assertTrue(ax.get_xlabel() or ax.get_ylabel())
                viz.show(fig, display=lambda f: None)
            save.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])


@unittest.skipUnless(punkt_installed() and DATA_PRESENT,
                     f"Needs Punkt and the raw/processed train data ({PROCESSED_DIR}); run Phases 1-2")
class InputParityTests(unittest.TestCase):
    """The user-input path reproduces the Phase 2 tokens of seeded train rows (train split only)."""

    def test_parity_with_processed_train(self):
        from datasets import load_from_disk
        from src.data_loader import RAW_DIR, text_column
        raw = text_column(load_from_disk(str(RAW_DIR / "train")))
        train = load_from_disk(str(PROCESSED_DIR / "train"))
        by_row: dict[int, list[list[str]]] = {}
        for row_id, tokens in zip(train["source_row_id"], train["tokens"]):
            by_row.setdefault(row_id, []).append(tokens)
        p = pr.MarkovPredictor(toy_models())
        sample = random.Random(0).sample(sorted(by_row), 200)
        for row_id in sample:
            self.assertEqual([t for t in p.sentence_tokens(raw[row_id]) if t], by_row[row_id], row_id)
            current, _ = p.current_sentence(raw[row_id])
            self.assertIn(current, ([], by_row[row_id][-1]), row_id)


@unittest.skipUnless(punkt_installed() and MODELS_PRESENT,
                     f"Needs Punkt and the Phase 3 models in {pr.DEFAULT_MODEL_DIR}; run: python -m src.markov")
class RealModelTests(unittest.TestCase):
    """Test S plus oracle checks on the saved WikiText-2 models (loaded once)."""

    @classmethod
    def setUpClass(cls):
        cls.p = pr.MarkovPredictor.from_directory()

    @classmethod
    def tearDownClass(cls):
        del cls.p

    def check_result(self, r):
        d = r.to_dict()
        self.assertEqual(json.loads(json.dumps(d)), d)
        keys = [(-s.count, s.word) for s in r.suggestions]
        self.assertEqual(keys, sorted(keys))
        for s in r.suggestions:
            self.assertEqual(s.probability, s.count / r.context_count)
        orders = [a.order for a in r.attempts]
        self.assertEqual(orders, sorted(orders, reverse=True))
        if r.status == "ok":
            self.assertEqual(r.attempts[-1], pr.Attempt(r.used_order, r.context_used, "selected"))

    def test_s_real_queries(self):
        self.assertEqual(self.p.max_order, 3)
        for text in ("natural language", "the united", "one of the", "in the", "was born", "as a result",
                     "the history of", "unprecedented unknownxyz", "", "He met Dr."):
            for k in range(4):
                for strategy in pr.STRATEGIES:
                    self.check_result(self.p.predict_next(text, order=k, strategy=strategy))
                    self.check_result(self.p.complete_word(text, "s", order=k, strategy=strategy))

    def test_oracle_on_sampled_contexts(self):
        rng = random.Random(0)
        for k in range(4):
            model = self.p._models[k]
            for context in rng.sample(sorted(model), min(40, len(model))):
                r = self.p.predict_next(" ".join(context), order=k, top_k=10, strategy="strict")
                self.assertEqual(r.normalized_tokens[len(r.normalized_tokens) - k:], context)
                oracle = m.get_transition_probabilities(model, context)
                naive = sorted(model[context].items(), key=lambda item: (-item[1], item[0]))[:10]
                self.assertEqual([(s.word, s.count, s.probability) for s in r.suggestions],
                                 [(w, n, oracle[w]) for w, n in naive])
                prefix = naive[0][0][:1]
                c = self.p.complete_word(" ".join(context), prefix, order=k, top_k=10, strategy="strict")
                naive_prefix = [(w, n) for w, n in sorted(model[context].items(),
                                                          key=lambda item: (-item[1], item[0]))
                                if w.startswith(prefix)][:10]
                self.assertEqual([(s.word, s.count) for s in c.suggestions], naive_prefix)


if __name__ == "__main__":
    unittest.main()
