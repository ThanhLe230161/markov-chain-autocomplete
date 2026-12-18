# markov-chain-autocomplete

A next-word autocomplete system built on Markov chains and trained on the
WikiText-2 dataset from Hugging Face.

> **Status:** phases 1–5 (data, preprocessing, Markov models, prediction engine,
> evaluation) are implemented. The interactive application is **not implemented
> yet**. See the roadmap below.

## Objective

Build a simplified autocomplete system that predicts the next word of a text
from the words before it, and compare how prediction quality changes with the
amount of context the model uses. Four models will be compared:

| Model        | Context used to predict the next word |
|--------------|---------------------------------------|
| Unigram      | none (word frequency only)            |
| First-order  | the previous 1 word                   |
| Second-order | the previous 2 words                  |
| Third-order  | the previous 3 words                  |

## How the Markov chain approach works

A Markov chain of order *n* assumes the next word depends only on the previous
*n* words. Training counts how often each word follows each *n*-word context
in the corpus and normalizes those counts into transition probabilities

P(w_t | w_{t-n}, …, w_{t-1}) = count(context, w_t) / count(context).

To autocomplete, the model looks up the current context and suggests the most
probable next words (or samples from the distribution). Higher orders capture
more context but see each context less often, so unseen contexts will be
handled explicitly by backing off to a lower order. The project uses plain
Python data structures (`collections`, `math`, `random`) rather than
machine-learning frameworks.

## Planned architecture

```
markov-chain-autocomplete/
├── data/
│   ├── cache/          # Hugging Face dataset cache
│   ├── raw/            # unmodified WikiText-2 copy (Phase 1)
│   ├── processed/      # tokenized sentence dataset (Phase 2)
│   └── metadata/       # provenance JSON for raw and processed data
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_markov_training.ipynb
│   ├── 03b_prediction_engine.ipynb
│   └── 04_model_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py   # dataset loading
│   ├── preprocessing.py # cleaning, tokenization, sentence segmentation
│   ├── pipeline.py      # Phase 2 dataset build, save, verify, metadata
│   ├── inspection.py    # notebook display helpers
│   ├── markov.py        # chain construction, transition probabilities, prediction
│   ├── markov_pipeline.py   # Phase 3 training, audit and artifacts
│   ├── visualization.py     # Phase 3 figures
│   ├── prediction.py        # Phase 4 read-only prediction engine
│   ├── prediction_cli.py    # terminal prototype
│   ├── prediction_checks.py # Phase 4 checks report
│   ├── prediction_viz.py    # Phase 4 inline figures
│   └── evaluation.py    # metrics and model comparison
├── tests/              # unittest suite
├── models/             # serialized trained models
├── results/
│   ├── figures/        # charts and visualizations
│   └── metrics/        # evaluation results and reports
├── app.py              # interactive autocomplete application
├── requirements.txt
├── README.md
└── .gitignore
```

Reusable logic lives in `src/`; notebooks import from `src/` and only explore,
demonstrate or visualize.

## Environment setup (macOS)

Requires Python 3. From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
which python            # should end in markov-chain-autocomplete/.venv/bin/python
```

## Installing dependencies

With the virtual environment active:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dependencies: `datasets` and `huggingface_hub` (WikiText-2 download and dataset
card), `matplotlib` (figures), `ipykernel` (Jupyter kernel for the notebooks),
`nltk` (Punkt sentence segmentation only).

## Phase 1: data acquisition

`python -m src.data_loader` downloads `Salesforce/wikitext` (`wikitext-2-raw-v1`),
saves it unmodified to `data/raw/wikitext-2-raw-v1/` and writes
`data/metadata/wikitext-2-raw-v1_metadata.json`. `python -m src.data_loader --verify-offline`
re-checks the local copy against the recorded SHA-256 fingerprints.

## Phase 2: preprocessing and tokenization

- **Input:** `data/raw/wikitext-2-raw-v1/` (read-only, loaded offline).
- **Output:** `data/processed/wikitext-2-processed-v1/`, a `DatasetDict` with the
  original `train` / `validation` / `test` splits and one record per sentence:
  `sentence_id`, `source_row_id`, `sentence_index`, `sentence_text`, `tokens`,
  `token_count`. Metadata in `data/metadata/wikitext-2-processed-v1_metadata.json`.
- **Method:** each raw row is processed on its own. Empty rows and `= Heading =`
  rows are skipped and counted; text is NFC-normalized, typographic quotes and
  dashes are mapped to ASCII, WikiText markers are rejoined (`1 @,@ 000` → `1,000`)
  and the corpus's space-separated punctuation is reattached; NLTK Punkt splits
  sentences; each sentence is lowercased and tokenized (letters/digits with internal
  apostrophes, numbers with internal separators; no punctuation tokens). No
  sentence-boundary tokens are added, and splits are never mixed.
- **Code:** `src/preprocessing.py` (text functions), `src/pipeline.py`
  (dataset build, save, verify, metadata), `src/inspection.py` (notebook display),
  `notebooks/02_preprocessing.ipynb` (walkthrough).

From the project root, with `.venv` active:

```bash
python -c "import nltk; nltk.download('punkt_tab')"
```

```bash
python -m src.pipeline
```

```bash
python -m unittest discover -s tests -t .
```

The first command is needed once. `python -m src.pipeline` refuses to replace
existing output; add `--overwrite` to regenerate it.

## Using the environment in VS Code

1. Open the `markov-chain-autocomplete` folder in VS Code (**File → Open Folder…**).
2. Install the **Python** and **Jupyter** extensions if they are missing.
3. **Cmd+Shift+P → Python: Select Interpreter** and pick `./.venv/bin/python`.
4. In a notebook, click the kernel picker (top right) → **Python Environments**
   → `.venv`.

## Roadmap

1. **Project initialization** — folder structure, environment, placeholders. *(done)*
2. **WikiText-2 data collection** — load the dataset splits from Hugging Face. *(done)*
3. **Text preprocessing** — cleaning, tokenization, sentence segmentation. *(done)*
4. **Markov chain construction** — order-*n* chains with normalized transition probabilities. *(done)*
5. **Next-word prediction** — top-k suggestions with backoff for unseen contexts. *(done)*
6. **Model evaluation** — compare unigram, first-, second- and third-order models on held-out data. *(done)*
7. **Interactive autocomplete application** — `app.py`. *(planned)*

## Phase 3 — Markov model construction

From the project root with `.venv` active, run `python -m src.markov`. The
pipeline verifies the training corpus, fits orders 0–3 twice, and checks sparse
MLE counts and saved distributions. Matching artifacts are reused. Pass
`--overwrite` to rebuild, or `--output-dir PATH` to use another output root.
Models and provenance are in `models/wikitext-2-markov-v1/`, run statistics
are in `results/metrics/markov_training_statistics.json`, and the Phase 3
notebook creates ten `results/figures/markov_*.png` figures. Open
`notebooks/03_markov_training.ipynb` with the project virtual environment.

Run `python -m unittest tests.test_markov` for the offline Phase 3 fixtures.
For full discovery under Phase 3 split isolation, apply the approved skip
in memory (the Phase 2 integration test reads held-out records):

```bash
python - <<'PY'
from unittest import main, skip
from tests.test_preprocessing import ProcessedDatasetIntegrationTests as T
T.test_invariants_on_saved_data = skip("Phase 3 split isolation")(T.test_invariants_on_saved_data)
main(module=None, argv=["unittest","discover","-s","tests","-t","."])
PY
```

## Phase 4 — Next-word prediction engine

`src/prediction.py` is a read-only engine over the Phase 3 models (orders 0–3).
`predict_next(text)` suggests the next word and `complete_word(context, prefix)`
completes a partly typed word. Input follows the Phase 2 rules, and only the
current (final) sentence is used as context. The `strict` strategy uses exactly
the requested order; `backoff` falls back to shorter contexts down to the
unigram model. Probabilities are `C(s, w) / C(s)` over the one selected context
and are never renormalized. Each result is a JSON-serializable record with a
backoff trace.

From the project root with `.venv` active:

```bash
python -m src.prediction
```

Type text to get suggestions; `:mode word` switches to word completion (the
last fragment on the line is the prefix), and `:help` lists the commands.

```bash
python -m src.prediction_checks
```

This writes `results/metrics/phase4_prediction_checks.json`: artifact
checksums, demo query results, invariants, the unit-test summary and measured
latency. It runs the test suite with the Phase 3 split-isolation skip applied.
The Phase 4 tests alone run with:

```bash
python -m unittest tests.test_prediction
```

`notebooks/03b_prediction_engine.ipynb` walks through the engine with inline
figures; no figures are saved. The models have no sentence-start tokens, so
after a sentence boundary the engine answers from the unigram model. No
smoothing or evaluation is done in this phase.

## Phase 5 — Evaluation, comparison and interpolation

Phase 5 evaluates the frozen Phase 3 models through the Phase 4 engine. Every
token at position 3 or later in a sentence is one sample, with the previous
three tokens as context. OOV targets stay in the denominator, and an empty
answer counts as a miss. The metrics are Top-1/3/5, MRR@5, context and
suggestion coverage, OOV rate, and perplexity reported with a status
(finite / infinite / undefined) instead of smoothing. The configurations are
strict M0–M3, backoff B1–B3, and a pre-registered grid of exact linear
interpolations (`src/interpolation.py`). Further analyses cover training size
(nested subsets saved under `models/experiments/`), prefix completion,
latency, error causes, and a paired article-level bootstrap.

The split protocol is enforced in code. The protocol is registered in
`configs/evaluation_config.json` before any experiment. Validation alone
selects the configurations. `--freeze-config` then locks them, and only after
that does `--split test` read the test split, once. Without a verified frozen
configuration it exits non-zero and reads nothing.

```bash
python -m src.experiments --register-protocol
python -m src.experiments --split validation --experiment all
python -m src.experiments --freeze-config
python -m src.experiments --split test
python -m src.experiments --report
```

Re-running is safe. An experiment whose inputs digest is unchanged is skipped
(`--rerun` forces it), and `test_results.csv` is write-once: a rerun must
reproduce it exactly. `--limit-sentences N` runs a smoke test into
`results/logs/smoke/`. The results go to `results/metrics/`
(`evaluation_summary.json`, with a stable `results_digest`, plus the CSV files
and `error_analysis.json`), and the report goes to
`results/reports/phase5_evaluation_report.md`. `notebooks/04_model_evaluation.ipynb`
displays the precomputed results with inline figures; no figures are saved.
The tests:

```bash
python -m unittest tests.test_evaluation
```

### Reproduce or inspect the frozen evaluation

To view the saved evaluation on a fresh clone, open
`notebooks/04_model_evaluation.ipynb` in VS Code, select the project
`.venv` kernel and use **Run All**. It reads the committed metrics, frozen
configuration and model metadata. The report tables are also available in
`results/reports/phase5_evaluation_report.md`.

In the original workspace, run the following offline acceptance checks:

```bash
python -m tests.phase5_audit
python -m tests.phase5_mutations
python -c 'from src.prediction_checks import run_unit_tests; r = run_unit_tests(); print(r); raise SystemExit(not r["successful"])'
```

The audit checks the original model files against the frozen SHA-256 values,
executes the notebook through IPython and compares its key-numbers tables.
The mutation checks use temporary fixtures. One legacy Phase 2 integration
test reads held-out records directly and is skipped by the isolation suite.

For a new experiment on a clone, first reproduce the local data and model
artifacts using Phases 1–3 and install the Punkt resource described above.
Keep the published freeze as the record of the original experiment. Use a
separate output root for the new protocol, for example:

```bash
python -m src.experiments --root results/logs/new-run --register-protocol
python -m src.experiments --root results/logs/new-run --split validation --experiment all
python -m src.experiments --root results/logs/new-run --freeze-config
python -m src.experiments --root results/logs/new-run --split test
python -m src.experiments --root results/logs/new-run --report
```

To run an individual validation experiment before the freeze, replace
`all` with `samples`, `strict`, `backoff`, `interpolation`, `coverage`, `prefix`,
`latency`, `error-analysis`, `bootstrap`, or `training-size`. Run the three
model families before their dependent analyses. The frozen test results
require the exact model artifacts from that run. Local datasets, compressed
models, experimental models and run logs are excluded from Git.
