"""Read-only acceptance checks for the frozen Phase 5 run and its notebook."""

from contextlib import ExitStack
import json
from unittest.mock import patch

from IPython.display import Markdown
from IPython.terminal.interactiveshell import TerminalInteractiveShell
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src import experiment_runs, experiments as ex
from src.prediction import file_sha256


def verify_results(ws: ex.Workspace) -> None:
    """Reconcile the frozen config with the saved results and Phase 4 evidence."""
    config = ex.verify_frozen(ws)
    recorded = json.loads((ws.metrics_dir / "phase4_prediction_checks.json").read_bytes())
    assert recorded["deterministic"]["artifact_sha256"] == ex.artifact_hashes(ws.model_dir)
    summary = ex.read_summary(ex.summary_path(ws, None))
    assert ex.results_digest(summary) == summary["results_digest"]
    val = summary["deterministic"]["validation"]
    assert ex.sha256(val) == config["frozen"]["validation_results_digest"]
    assert ex.family_winners(ex.config_results(val))["overall"]["config_id"] == config["frozen"]["recommended"]
    for split, experiments in summary["deterministic"].items():
        samples = experiments["samples"]
        n = samples["eligible_samples"]
        assert n + samples["excluded_positions"] == samples["total_tokens"]
        rows = ex.config_results(experiments) if split == "validation" else experiments["frozen"]["configs"]
        for row in rows.values():
            assert row["n_samples"] == n
            assert row["n_iv"] == n - samples["oov"]["oov_targets"]
            assert row["top1"] <= row["top3"] <= row["top5"]
            assert row["top1"] <= row["mrr5"] <= row["top5"]
            assert row["suggestion_hits"] >= row["context_hits"]
        coverage = experiments["coverage"]["orders"]
        counts = [coverage[k]["observed"] for k in sorted(coverage, key=int)]
        assert counts == sorted(counts, reverse=True)
        print(f"{split}: {n} samples, {samples['excluded_positions']} exclusions, "
              f"{samples['clusters']} {samples['cluster_unit']}s")
    sizes = val["training-size"]["sizes"]
    assert set(sizes) == set(map(str, config["protocol"]["training_size"]["budgets"]))
    experiment_runs.check_learning_curve(sizes)
    print("Six budgets, metric invariants, split accounting, frozen selection and SHA-256 checks passed.")


def verify_notebook(ws: ex.Workspace) -> None:
    """Execute cells through IPython, draw figures, and compare every saved key-numbers table."""
    nb = json.loads((ws.root / "notebooks/04_model_evaluation.ipynb").read_bytes())
    images = ws.root / "results/figures"
    def inventory() -> dict:
        return {p.name: file_sha256(p) for p in images.iterdir() if p.is_file()}

    before = inventory()
    shell = TerminalInteractiveShell.instance()
    # Let pyplot bind its wrappers before instrumenting Figure.savefig.
    import matplotlib.pyplot

    shown = []
    tables = []
    def display(value):
        if isinstance(value, Figure):
            FigureCanvasAgg(value).draw()
            shown.append(value)
        elif isinstance(value, Markdown) and value.data.startswith("**Key numbers**"):
            tables.append(value.data)

    with ExitStack() as guards:
        guards.enter_context(patch("IPython.display.display", display))
        for name in ("src.experiments.load_split", "src.markov.train_markov_models",
                     "src.experiments.run_test", "matplotlib.figure.Figure.savefig"):
            guards.enter_context(patch(name, side_effect=AssertionError(f"Unexpected call to {name}")))
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            old_count = len(tables)
            result = shell.run_cell("".join(cell["source"]), store_history=False)
            result.raise_error()
            if len(tables) > old_count:
                cached = cell["outputs"][0]["data"]["text/markdown"]
                assert tables[-1] == "".join(cached), f"Key numbers differ in cell {i}"
                assert "Significance" in "".join(nb["cells"][i + 1]["source"])
    assert len(tables) == len(set(shown)) == len(shown) == 15
    assert before == inventory()
    print("15 unique inline figures, 15 matching key-numbers tables, 15 significance cells.")
    print("Figure directory unchanged. Notebook executed through IPython, including the inline magic.")


if __name__ == "__main__":
    workspace = ex.Workspace()
    verify_results(workspace)
    verify_notebook(workspace)
