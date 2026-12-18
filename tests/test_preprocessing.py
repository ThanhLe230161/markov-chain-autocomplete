"""Unit and integration tests for Phase 2 preprocessing.

Run from the project root: ``python -m unittest discover -s tests -t .``
Unit tests use small inline fixtures and need the NLTK Punkt model installed
locally (no network). Integration tests skip if the processed dataset is absent.
"""

import unittest

import nltk
from datasets import load_from_disk

from src import preprocessing as pp
from src.data_loader import load_raw_splits, text_column
from src.pipeline import PROCESSED_DIR, check_split_records, make_sentence_id, process_split


def punkt_installed() -> bool:
    """Return True if a Punkt model is available without downloading."""
    for path in ("tokenizers/punkt_tab/english/", "tokenizers/punkt/english.pickle"):
        try:
            nltk.data.find(path)
            return True
        except LookupError:
            continue
    return False


class TokenizationTests(unittest.TestCase):
    """Tests A-E and the tokenizer refinements."""

    def test_a_lowercase(self) -> None:
        self.assertEqual(pp.finalize_sentence("HELLO WORLD"), "hello world")

    def test_b_contraction(self) -> None:
        self.assertEqual(pp.tokenize("I don't know"), ["i", "don't", "know"])

    def test_c_punctuation_dropped(self) -> None:
        self.assertEqual(pp.tokenize("Hello, world!"), ["hello", "world"])

    def test_d_numbers_kept(self) -> None:
        self.assertEqual(pp.tokenize("The year is 2026"), ["the", "year", "is", "2026"])

    def test_e_hyphen_splits(self) -> None:
        self.assertEqual(pp.tokenize("Well-known researcher"), ["well", "known", "researcher"])

    def test_prompt_examples(self) -> None:
        self.assertEqual(pp.tokenize("i like natural language."), ["i", "like", "natural", "language"])
        self.assertEqual(pp.tokenize("i don't know!"), ["i", "don't", "know"])
        self.assertEqual(pp.tokenize("the year was 1995."), ["the", "year", "was", "1995"])
        self.assertEqual(pp.tokenize("well-known researchers work here."),
                         ["well", "known", "researchers", "work", "here"])

    def test_number_separators(self) -> None:
        self.assertEqual(pp.tokenize("It cost 1,000 or 3.5 units, in 1995."),
                         ["it", "cost", "1,000", "or", "3.5", "units", "in", "1995"])

    def test_unicode_letters_kept(self) -> None:
        self.assertEqual(pp.tokenize("Café Ōsaka über"), ["café", "ōsaka", "über"])


class NormalizationTests(unittest.TestCase):
    """Markers, detokenization, typography and headings."""

    def normalize(self, row: str) -> str:
        return pp.normalize_row(row)[0]

    def test_markers(self) -> None:
        self.assertEqual(self.normalize(" a well @-@ known value of 1 @,@ 000 and 3 @.@ 5 \n"),
                         "a well-known value of 1,000 and 3.5")

    def test_detached_punctuation_and_contractions(self) -> None:
        self.assertEqual(self.normalize(" He said no , but it 's ( maybe ) fine . \n"),
                         "He said no, but it's (maybe) fine.")
        self.assertEqual(self.normalize(" I don 't know . \n"), "I don't know.")

    def test_curly_quotes_and_spaced_apostrophes(self) -> None:
        self.assertEqual(self.normalize(" don ’ t say “ hello ” \n"), 'don\'t say "hello"')

    def test_unbalanced_quotes_left_alone(self) -> None:
        self.assertEqual(self.normalize(' he said " yes . \n'), 'he said " yes.')

    def test_nfc(self) -> None:
        self.assertEqual(self.normalize("Café"), "Café")

    def test_dashes(self) -> None:
        self.assertEqual(self.normalize(" 2000 – 2005 — x − 1 \n"), "2000 - 2005 - x - 1")

    def test_headings(self) -> None:
        for row in (" = Valkyria Chronicles III = \n", " = = Plot = = \n", " = = = 2000 – 2005 = = = \n"):
            self.assertTrue(pp.is_heading(row), row)
        for row in (" = Qualified for the next round \n", " The value x = 5 . \n",
                    " = = Unbalanced = \n", " = = \n"):
            self.assertFalse(pp.is_heading(row), row)


@unittest.skipUnless(punkt_installed(), "NLTK Punkt is not installed; run: python -c \"import nltk; nltk.download('punkt_tab')\"")
class SegmentationTests(unittest.TestCase):
    """Tests F-J: rows, sentences and splits stay independent."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.split = staticmethod(pp.load_sentence_splitter())

    def test_f_empty_input(self) -> None:
        for row in ("", "   ", " \n"):
            result = pp.process_row(row, self.split)
            self.assertEqual((result.kind, result.sentences), ("empty", []))

    def test_g_multi_sentence_paragraph(self) -> None:
        result = pp.process_row(" Dr. Smith arrived at 3 p.m. today . He left . It rained . \n", self.split)
        self.assertEqual([s.tokens for s in result.sentences],
                         [["dr", "smith", "arrived", "at", "3", "p", "m", "today"], ["he", "left"], ["it", "rained"]])

    def test_extra_abbreviations_do_not_split(self) -> None:
        self.assertEqual(len(self.split("He was ranked No. 1 in 1990. Sonata Op. 27 followed. Then vs. Jones.")), 3)

    def test_h_no_cross_sentence_tokens(self) -> None:
        records = process_split("train", [" Alpha beta . Gamma delta . \n", " Epsilon zeta . \n"], self.split)[0]
        self.assertEqual(records["tokens"], [["alpha", "beta"], ["gamma", "delta"], ["epsilon", "zeta"]])
        self.assertEqual(list(zip(records["source_row_id"], records["sentence_index"])), [(0, 0), (0, 1), (1, 0)])

    def test_i_split_integrity(self) -> None:
        rows = {"train": [" One sentence . \n"], "validation": [" Two words . \n"], "test": ["", " Three . \n"]}
        ids = {name: process_split(name, r, self.split)[0]["sentence_id"] for name, r in rows.items()}
        self.assertEqual(ids, {"train": ["train_000000_000"], "validation": ["validation_000000_000"],
                               "test": ["test_000001_000"]})

    def test_j_deterministic(self) -> None:
        rows = [" = Title = \n", "", " It 's 1 @,@ 000 km . Then , well @-@ known . \n"]
        self.assertEqual(process_split("test", rows, self.split), process_split("test", rows, self.split))

    def test_sentence_id_format(self) -> None:
        self.assertEqual(make_sentence_id("validation", 42, 3), "validation_000042_003")

    def test_heading_rows_counted_not_emitted(self) -> None:
        records, accounting, _ = process_split("train", [" = = Plot = = \n", " x = 5 here . \n"], self.split)
        self.assertEqual((accounting["heading_rows"], accounting["content_rows"]), (1, 1))
        self.assertEqual(records["tokens"], [["x", "5", "here"]])


@unittest.skipUnless((PROCESSED_DIR / "dataset_dict.json").is_file(),
                     f"Processed dataset not found at {PROCESSED_DIR}; run: python -m src.pipeline")
class ProcessedDatasetIntegrationTests(unittest.TestCase):
    """Invariants on the real processed dataset."""

    def test_invariants_on_saved_data(self) -> None:
        processed, raw = load_from_disk(str(PROCESSED_DIR)), load_raw_splits()
        self.assertEqual(list(processed), list(raw))
        for name, split in processed.items():
            check_split_records(name, split.to_dict(), text_column(raw[name]))


if __name__ == "__main__":
    unittest.main()
