"""Markov chain autocomplete package.

Reusable source code for the ``markov-chain-autocomplete`` project. Modules:

- ``data_loader``: dataset loading (WikiText-2 from Hugging Face).
- ``preprocessing``: text cleaning, tokenization and sentence segmentation.
- ``markov``: Markov chain construction, transition probabilities and prediction.
- ``evaluation``: evaluation metrics and model comparison.
- ``prediction``: read-only next-word prediction and word completion (Phase 4),
  with ``prediction_cli`` (terminal prototype), ``prediction_checks`` (checks
  report) and ``prediction_viz`` (inline figures). Not imported here, so that
  ``python -m src.prediction`` runs without a double-import warning.

Notebooks import from this package; logic is not duplicated in notebooks.
"""
