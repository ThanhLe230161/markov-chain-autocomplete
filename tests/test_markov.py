"""Phase 3 unit and fixture-only integration checks."""

from collections import Counter, defaultdict
import gzip
import hashlib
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

from src import markov as m
from src import markov_pipeline as pipeline
from src import visualization as plots


class MarkovTests(unittest.TestCase):
    def setUp(self):
        self.sentences = pipeline.TOY
        self.models = m.train_markov_models(iter(self.sentences))
        self.vocab = m.build_vocabulary(self.sentences)

    def test_vocabulary(self):
        self.assertEqual(self.vocab, Counter(w for s in self.sentences for w in s))
        self.assertEqual(len(self.vocab), 8)

    def test_counts_and_mle(self):
        for ctx, expected in [(("like",), {"machine": 2, "natural": 2}),
                              (("i", "like"), {"machine": 2, "natural": 1}),
                              (("i", "like", "machine"), {"learning": 1, "translation": 1})]:
            model = self.models[len(ctx)]
            self.assertEqual(m.get_transition_counts(model, ctx), expected)
            self.assertEqual(m.get_transition_probabilities(model, list(ctx)),
                             {w: n/sum(expected.values()) for w, n in expected.items()})

    def test_integrity_and_normalization(self):
        lengths = [len(s) for s in self.sentences]
        targets = m.expected_transition_counts(lengths)
        self.assertEqual(targets, [16, 12, 8, 4])
        for model, expected in zip(self.models, targets):
            self.assertIs(type(model.transitions), dict)
            self.assertEqual(m.validate_model(model, self.vocab, expected), expected)
            for ctx in model:
                self.assertEqual(len(ctx), model.order)
                self.assertAlmostEqual(math.fsum(m.get_transition_probabilities(model, ctx).values()),
                                       1, delta=1e-9)

    def test_corruption_detected(self):
        self.models[1][("like",)]["machine"] += 1
        with self.assertRaisesRegex(ValueError, "expected 12, observed 13"):
            m.validate_model(self.models[1], self.vocab, 12)

    def test_boundaries_and_queries(self):
        model = self.models[1]
        size = len(model)
        for ctx in [("learning",), ("translation",), ["unseen"]]:
            self.assertEqual(m.get_transition_counts(model, ctx), {})
            self.assertEqual(m.get_transition_probabilities(model, ctx), {})
        self.assertEqual(len(model), size)
        for query in (m.get_transition_counts, m.get_transition_probabilities):
            with self.assertRaises(TypeError):
                query(model, "like")
            with self.assertRaises(ValueError):
                query(model, [])
            query(model, ["like"]).clear()
            self.assertEqual(model[("like",)]["machine"], 2)

    def test_short_sentences(self):
        zero, one, two, three = m.train_markov_models([["a"], [], ["b", "c"]])
        self.assertEqual(zero[()], {"a": 1, "b": 1, "c": 1})
        self.assertEqual(one.transitions, {("b",): {"c": 1}})
        self.assertFalse(two)
        self.assertFalse(three)
        self.assertEqual(m.get_transition_counts(two, ["a", "b"]), {})

    def test_oracles(self):
        rng = random.Random(210)
        corpus = [rng.choices("abcd", k=rng.randrange(12)) for _ in range(50)]
        for model in m.train_markov_models(iter(corpus), 5):
            k = model.order
            naive, extracted = defaultdict(Counter), defaultdict(Counter)
            for sentence in corpus:
                for gram in zip(*(sentence[j:] for j in range(k+1))):
                    naive[gram[:-1]][gram[-1]] += 1
                for ctx, word in m.extract_transitions(sentence, k):
                    extracted[ctx][word] += 1
            self.assertEqual(model.transitions, dict(naive))
            self.assertEqual(model.transitions, dict(extracted))

    def test_next_state(self):
        self.assertEqual(m.next_state((), "i"), ())
        self.assertEqual(m.next_state(("like",), "machine"), ("machine",))
        self.assertEqual(m.next_state(("i", "like"), "machine"), ("like", "machine"))

    def test_storage(self):
        with TemporaryDirectory() as tmp:
            for a, b in zip(self.models, m.train_markov_models(self.sentences)):
                self.assertEqual(a, b)
                path = Path(tmp)/f"order_{a.order}.jsonl.gz"
                info = m.save_model(a, path)
                raw = path.read_bytes()
                self.assertEqual(raw[4:8], bytes(4))
                self.assertEqual(info["content_sha256"], hashlib.sha256(gzip.decompress(raw)).hexdigest())
                self.assertEqual(m.load_model(path), a)
                self.assertEqual(m.save_model(b, path), info)
                self.assertEqual(path.read_bytes(), raw)

    def test_split_isolation_and_overwrite(self):
        class HeldOut:
            features = pipeline.FEATURES
            num_rows = 1

            def __init__(self, sentinel):
                self.sentinel = sentinel

            def __getitem__(self, key):
                raise AssertionError(f"Held-out access to {self.sentinel}")

        records = [dict(sentence_id=str(i), source_row_id=i, sentence_index=0,
                        sentence_text=" ".join(s), tokens=list(s), token_count=len(s))
                   for i, s in enumerate(self.sentences)]
        data = dict(train=Dataset.from_list(records, features=pipeline.FEATURES),
                    validation=HeldOut("zzval"), test=HeldOut("zztest"))
        splits = {k: dict(sentences_kept=v.num_rows) for k, v in data.items()}
        splits["train"].update(total_tokens=16, vocabulary_size=8)
        with TemporaryDirectory() as tmp, patch.object(pipeline, "load_from_disk", return_value=data):
            root = Path(tmp)
            metadata = root/"input.json"
            metadata.write_text(json.dumps(dict(splits=splits, preprocessing_version="fixture",
                                                repository="fixture", configuration="fixture")))
            kwargs = dict(input_dir=root, output_dir=root, metadata_path=metadata)
            meta = pipeline.run_phase3(**kwargs)
            self.assertTrue(meta["independent_runs_equal"])
            self.assertEqual(pipeline.run_phase3(**kwargs), meta)
            with self.assertRaisesRegex(ValueError, "training_fingerprint"):
                pipeline.run_phase3(**kwargs, training_limit=1)
            self.assertTrue({"zzval", "zztest"}.isdisjoint(pipeline.read_artifacts(root)[0]))

    def test_plots_and_heat_mass(self):
        stats = {str(model.order): m.calculate_model_statistics(model) for model in self.models}
        for fig in (plots.top_words(self.vocab), plots.rank_frequency(self.vocab),
                    plots.frequency_coverage(self.vocab), plots.model_growth(stats), plots.sparsity(stats),
                    plots.heat_map(self.models[1], self.vocab), plots.heat_map(self.models[1], self.vocab, True),
                    plots.state_diagram(self.models[1]), plots.state_diagram(self.models[2]),
                    plots.suffix_distributions(self.models)):
            with TemporaryDirectory() as tmp:
                plots.save_figure(fig, "markov_smoke.png", Path(tmp))
                self.assertGreater((Path(tmp)/"markov_smoke.png").stat().st_size, 0)
        rows = plots.heat_rows(self.models[1], ["like", "machine", "learning"], True)
        self.assertEqual(rows[0], [0, .5, 0, .5])
        self.assertTrue(all(math.isnan(p) for p in rows[-1]))

