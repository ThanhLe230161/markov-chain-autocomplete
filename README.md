# markov-chain-autocomplete

A next-word autocomplete system built on Markov chains and trained on Wikipedia
text (WikiText-2). Type a phrase and it suggests the most likely next words;
type the first letters of a word and it completes it.

```
[next] > one of the
   1. most                 count     112   12.89%
   2. best                 count      52    5.98%
   3. first                count      43    4.95%
```

The project uses plain word counts, with no machine-learning framework, and
measures how much the previous one, two or three words help prediction.

## Quick start

You need Git, Python 3 and an internet connection for the setup. The project was
developed with Python 3.14 on macOS.

**1. Download the project and install its packages**

```bash
git clone https://github.com/ThanhLe230161/markov-chain-autocomplete.git
cd markov-chain-autocomplete
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

**2. Prepare the text and train the models (once)**

The dataset and trained models are not stored in this repository, so this step
builds them on your computer. It usually takes a few minutes.

```bash
python -c "import nltk; nltk.download('punkt_tab')"
python -m src.data_loader --if-exists overwrite
python -m src.pipeline --overwrite
python -m src.markov --overwrite
```

The overwrite options are needed because the repository already includes the
metadata files from our original run. Afterwards, `git status` lists a few
modified metadata files. This is expected.

**3. Start the system**

```bash
python -m src.prediction --top-k 3
```

Type a phrase and press Enter. Useful commands:

| Command | What it does |
|---|---|
| `:mode word` | Complete a partly typed word, e.g. `I like ma` |
| `:mode next` | Return to next-word suggestions |
| `:topk 5` | Show five suggestions |
| `:order 2` | Use at most two previous words (0 to 3) |
| `:strategy strict` | Answer only when the exact context was seen in training |
| `:strategy backoff` | Fall back to shorter contexts (default) |
| `:help`, `:quit` | List the commands, or exit |

### Try the blend

The terminal tool uses backoff. The blend, our most accurate model, is available
from Python. Run this from the project root:

```python
from src.prediction import MarkovPredictor
from src.interpolation import InterpolatedModel

models = MarkovPredictor.from_directory().models
blend = InterpolatedModel(models, (0.1, 0.2, 0.3, 0.4))

print(blend.top_k(["one", "of", "the"], 3))           # next word
print(blend.top_k(["i", "like"], 3, prefix="ma"))     # complete "ma"
```

Enter the words in lowercase, as separate list items.

## How it works

A Markov chain of order *n* assumes that the next word depends only on the
previous *n* words. Training counts how often each word follows each context and
turns the counts into probabilities:

    P(next word | context) = count(context, next word) / count(context)

Longer contexts are more specific, but many never appear in the training text.
We compare three ways of handling this:

| Approach | What it does |
|---|---|
| **Strict** | Uses exactly *n* previous words. Gives no suggestion if that context is new. |
| **Backoff** | Uses the longest context it has seen, up to *n* words, and falls back to overall word frequency if necessary. |
| **Blend** (interpolation) | Takes a weighted average of the predictions from zero to *n* previous words. |

## Results

**Top-3 accuracy** is how often the author's actual next word is among the first
three suggestions. These scores come from 174,425 positions in test articles
that were not used for training or for choosing the models.

| Model | Previous words used | Test Top-3 accuracy |
|---|---|---|
| Word frequency | 0 | 14.15% |
| Best strict model | 1 | 23.12% |
| Best backoff model | 1 | 23.65% |
| **Selected blend** | 0 to 3 | **25.59%** |

- The blend beats the best backoff model by 1.94 percentage points (95% interval:
  1.49 to 2.51).
- More context does not help strict prediction. With three previous words, it has
  no suggestion at about three in four validation positions.
- Typed letters help a great deal. For words of at least four letters, the
  blend's Top-3 accuracy rises from 9.62% with no letters to 65.64% with three.

The blend's weights (0.1, 0.2, 0.3 and 0.4 for zero to three previous words) were
the best of ten hand-set combinations compared on the validation articles. See
the [full evaluation report](results/reports/phase5_evaluation_report.md) for
more.

### Limitations

- The models were trained and tested only on Wikipedia articles, so results may
  differ for messages or other informal writing.
- They cannot suggest a word that never appeared in the training text.
- They use at most three previous words and do not understand meaning or topic.
- `app.py` is a placeholder for a future graphical application. Use the terminal
  tool above.

## Notebooks

| Notebook | Contents |
|---|---|
| `01_data_exploration.ipynb` | A first look at the dataset |
| `02_preprocessing.ipynb` | Cleaning, sentence splitting and tokenization |
| `03_markov_training.ipynb` | Training and inspecting the models |
| `03b_prediction_engine.ipynb` | How suggestions are produced |
| `04_model_evaluation.ipynb` | Evaluation results and figures |

To open them in VS Code:

1. Open the project folder and install the **Python** and **Jupyter** extensions.
2. Press **Cmd+Shift+P** (**Ctrl+Shift+P** on Windows), choose **Python: Select
   Interpreter**, and pick the one in `.venv`.
3. In a notebook, use the kernel picker at the top right to select `.venv`.

`04_model_evaluation.ipynb` displays saved results, so it does not repeat the
experiments.

## Project structure

```
markov-chain-autocomplete/
├── configs/                 # registered protocol and frozen model choices
├── data/                    # dataset (built locally) and its metadata
├── models/                  # trained models (built locally) and metadata
├── notebooks/               # walkthroughs of each stage
├── results/
│   ├── figures/             # training figures
│   ├── metrics/             # saved evaluation results
│   └── reports/             # evaluation report
├── src/
│   ├── data_loader.py       # dataset download and verification
│   ├── preprocessing.py     # text cleaning and tokenization
│   ├── pipeline.py          # builds the processed dataset
│   ├── markov.py            # Markov chain training
│   ├── markov_pipeline.py   # training checks and saved models
│   ├── prediction.py        # strict and backoff prediction
│   ├── prediction_cli.py    # terminal tool
│   ├── interpolation.py     # the blend
│   ├── evaluation.py        # accuracy and other metrics
│   ├── experiments.py       # runs the evaluation
│   └── ...                  # reporting, statistics and plotting helpers
├── tests/                   # test suite
├── app.py                   # placeholder for a graphical application
└── requirements.txt
```

---

# Technical details

Run all commands from the project root with `.venv` active.

## Data

`python -m src.data_loader` downloads `Salesforce/wikitext`
(`wikitext-2-raw-v1`) and saves an unmodified copy in `data/raw/`. To check the
local copy against its recorded SHA-256 fingerprints without downloading it
again:

```bash
python -m src.data_loader --verify-offline
```

## Preprocessing

`python -m src.pipeline` builds `data/processed/wikitext-2-processed-v1/`, with
one record per sentence and the original train, validation and test splits.

- Empty rows and headings are skipped.
- Unicode, quotation marks and dashes are normalized, and WikiText markers are
  rejoined (`1 @,@ 000` becomes `1,000`).
- NLTK Punkt splits the text into sentences.
- Sentences are lowercased and tokenized. Punctuation is dropped, except for
  apostrophes inside words and separators inside numbers.
- No sentence-start or sentence-end markers are added.

## Training

`python -m src.markov` trains the models for zero to three previous words. It
fits them twice and checks that the counts and saved probabilities agree. The
models are saved in `models/wikitext-2-markov-v1/`, and the training statistics
in `results/metrics/markov_training_statistics.json`. Use `--output-dir PATH` to
save the output elsewhere.

`pipeline` and `data_loader` refuse to replace existing files unless told to.
Use `--overwrite` or `--if-exists overwrite`, as in the quick start.

## Prediction

`src/prediction.py` provides `predict_next(text)` and
`complete_word(context, prefix)`. Only the current sentence is used as context.
Each result records which context was used and which were tried first.

```bash
python -m src.prediction_checks
```

This runs the prediction checks and the test suite, then saves the outcome in
`results/metrics/phase4_prediction_checks.json`.

## Evaluation

Every word with at least three words before it in its sentence is one test
position. An empty suggestion list, or a word never seen in training, counts as a
miss. The metrics are Top-1, Top-3 and Top-5 accuracy, MRR@5, context and
suggestion coverage, the rate of unseen words, and perplexity.

The validation articles were used to choose the models. The choices were then
frozen in `configs/evaluation_config.json` before the test articles were
evaluated. The code refuses to read the test split without a verified frozen
configuration.

### Run a new evaluation

Complete the quick start first. Use a separate output folder so that the
published results stay unchanged:

```bash
python -m src.experiments --root results/logs/new-run --register-protocol
python -m src.experiments --root results/logs/new-run --split validation --experiment all
python -m src.experiments --root results/logs/new-run --freeze-config
python -m src.experiments --root results/logs/new-run --split test
python -m src.experiments --root results/logs/new-run --report
```

To run one validation experiment, replace `all` with `samples`, `strict`,
`backoff`, `interpolation`, `coverage`, `prefix`, `latency`, `error-analysis`,
`bootstrap` or `training-size`. Run `strict`, `backoff` and `interpolation`
before the analyses that depend on them. Experiments whose inputs have not
changed are skipped; add `--rerun` to force them.

## Tests

```bash
python -m unittest tests.test_markov
python -m unittest tests.test_prediction
python -m unittest tests.test_evaluation
```

Maintainers can also run these acceptance checks in the original workspace:

```bash
python -m tests.phase5_audit
python -m tests.phase5_mutations
```

## Data source

The text comes from
[WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) (Merity et al.,
2016), whose dataset card lists the CC BY-SA 3.0 and GFDL licenses.
