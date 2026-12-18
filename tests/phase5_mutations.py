"""Run four isolated fixture mutations. Invoke with python -m tests.phase5_mutations."""

import unittest
from unittest.mock import patch

from src import evaluation as ev
from src import experiments as ex
from src.interpolation import InterpolatedModel


def main() -> None:
    """Require each mutant to turn its named passing test into an assertion failure."""
    metrics = ev.Tally.metrics
    top_k = InterpolatedModel.top_k
    add_probability = ev.Perplexity.add
    compute = ex.compute_validation

    def omit_abstentions(tally):
        row = metrics(tally)
        for k in ev.TOP_KS:
            row[f"top{k}"] = row[f"top{k}_hits"] / max(1, row["suggestion_hits"])
        return row

    def renormalize(model, *args, **kwargs):
        pairs = top_k(model, *args, **kwargs)
        total = sum(prob for _, prob in pairs)
        return [(word, prob / total) for word, prob in pairs]

    def smooth(accumulator, probability):
        return add_probability(accumulator, 1e-12 if probability == 0 else probability)

    def leak(session, name, *args):
        if name == "interpolation":
            ex.load_split(session.ws.processed_dir / "test")
        return compute(session, name, *args)

    mutants = [
        ("accuracy denominator", ev.Tally, "metrics", omit_abstentions,
         "FixtureMetricTests.test_empty_predictions_count_as_incorrect"),
        ("renormalized top-k", InterpolatedModel, "top_k", renormalize,
         "InterpolationTests.test_normalized_and_oracle"),
        ("epsilon perplexity", ev.Perplexity, "add", smooth,
         "FixtureMetricTests.test_zero_probability_event"),
        ("test access during weight selection", ex, "compute_validation", leak,
         "GateTests.test_gate_and_freeze"),
    ]
    for label, owner, method, mutant, case in mutants:
        test_id = "tests.test_evaluation." + case
        for mutated in (False, True):
            suite = unittest.defaultTestLoader.loadTestsFromName(test_id)
            result = unittest.TestResult()
            with patch.object(owner, method, mutant if mutated else getattr(owner, method)):
                suite.run(result)
            if result.errors or result.skipped or result.testsRun != 1:
                raise AssertionError(f"{test_id}: {result.errors}, {result.skipped}")
            if bool(result.failures) != mutated:
                raise AssertionError(f"{test_id}: unexpected outcome with mutant={mutated}")
        print(f"CAUGHT {label} | {case} | {result.failures[0][1].splitlines()[-1]}")


if __name__ == "__main__":
    main()
