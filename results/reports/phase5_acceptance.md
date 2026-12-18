# Phase 5 acceptance record

The existing Stage B freeze and completed test evaluation were audited in the
original workspace. The six original model artifact hashes match both the Phase 4
record and the freeze. The current production test CSV reproduced from the
saved results. An earlier full rerun also recorded an identical test CSV and
results digest in the local test rerun log. No new model selection took place.

| Criteria | Status | Evidence |
|---|---|---|
| AC01–AC04 | PASS | Phase 4 gate passed. Validation has 155,804 eligible samples and 24,122 excluded positions. Test has 174,425 and 27,856. Gate fixture poisons the test loader before freeze. |
| AC05–AC10 | PASS | Report T1–T4 and T8. Common-denominator Top-1/3/5, MRR@5, context and suggestion coverage and OOV counts appear for every family. Hand-calculated tests cover misses and abstentions. |
| AC11–AC16 | PASS | T2–T5, T8–T10. Backoff used-order counts, validation-only selection, interpolation oracle, 25/64 and 17/48 fixture probabilities and perplexity status tests passed. |
| AC17–AC20 | PASS | All six nested budgets and the full eligible evaluation populations are present. T6–T8 cover learning curves, matched prefix targets and the four frozen test configurations. The config and validation digest verify. |
| AC21–AC23 | PASS | Error counts and examples, 2,000 timed queries per configuration and 1,000 paired article-bootstrap replications are recorded. T9–T12 give uncertainty, errors and cost. |
| AC24–AC27 | PASS | 15 distinct figures drawn through IPython. All 15 regenerated key-numbers tables matched the saved outputs, each followed by a significance cell. Figure-directory hashes were unchanged. The report was regenerated from the saved results. Discovery ran 98 tests with zero failures or errors and one isolation skip. |
| AC28–AC30 | PASS | T13 gives the validation-selected I3-moderate recommendation. Six original file hashes verified. No Phase 6 code was added. |
| AC31–AC34 | PASS | Notebook deterministic and latency digests passed. The token/text parity test passed. The four named tests below rejected their mutants. Decisions and improvements follow. |

The baseline and final suite both skipped only
`tests.test_preprocessing.ProcessedDatasetIntegrationTests.test_invariants_on_saved_data`.
It directly reads validation/test records outside the gate.

## Mutation evidence

Each case passed without mutation, then failed an assertion after a scoped
in-memory change. The production datasets were not used.

| In-memory change | Named test that caught it |
|---|---|
| Compute accuracy only on answered samples | FixtureMetricTests.test_empty_predictions_count_as_incorrect (1.0 versus 0.5) |
| Renormalize returned top-k mass | InterpolationTests.test_normalized_and_oracle (top-k differed from the dense distribution) |
| Replace a zero probability with epsilon | FixtureMetricTests.test_zero_probability_event (expected infinite status and one zero) |
| Read the test split during interpolation selection | GateTests.test_gate_and_freeze (poisoned test access caused validation interpolation to fail) |

## Decisions and improvements

- Selection followed the registered Top-3 hit, MRR@5 and simplicity rules. Strict and backoff evaluation use the Phase 4 token API so preprocessing and repeated text parsing do not alter samples. The interpolation grid was fixed before selection.
- Raw level-1 headings define approximate article clusters. Validation had 60 articles and test had 62. Paired resampling preserves comparisons across configurations within each article.
- All six token budgets used complete sentences from a single seeded permutation. Measured training plus configuration-scoring times were about 15, 29, 41, 84, 124 and 163 seconds respectively. These are retrospective estimates for a comparable run on this machine, excluding serialization and other overhead.
- The notebook retained twelve validation views and three frozen-test views. No additional stand-alone PNGs were needed. The number audit compared all 15 freshly computed tables with their saved outputs and reviewed the accompanying observations. The final-budget wording was narrowed to the displayed accuracy curves. The latency narrative now has a freshness check over the timing block as well as the deterministic score digest.
- Test reruns now compare every saved deterministic test section and the CSV before publishing. A fixture changes the sample-accounting section and confirms that the original summary and CSV survive intact. A matched completed rerun preserves the recorded timings.
- Tier A work covered guard reuse, clearer report wording and reproducibility instructions. Tier B work covered fixture mutations, rerun protection and notebook-output auditing. There were no dependency or protocol changes and no pending Tier C proposals.

See the [evaluation report](phase5_evaluation_report.md) for the generated
selection, test, uncertainty, training-size, completion and error tables.
See the [README](../../README.md) for commands and the fresh-clone workflow.
