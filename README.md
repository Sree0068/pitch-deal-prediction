# Shark Tank deal-prediction study

This repository predicts the televised deal/no-deal decisions made by the Shark
Tank judges, using only three pitch fields: `Original Ask Amount`,
`Original Offered Equity` and `Industry`.

Four methods are compared on the same frozen test pitches:

1. **AI panel** — the arithmetic mean of three zero-shot judge probabilities
   (growth, value, commercial fit).
2. **Neutral AI judge** — one zero-shot judge, scored on its own and never in
   the panel mean.
3. **Logistic regression** — fitted on training data only.
4. **Majority baseline** — the training-set majority class and deal rate.

The design is prediction and comparison only. It does not support causal claims.

**Optional extension:** The [Reusable AI Panel Workflow](./reusable_workflow/)
shows how the panel can be applied to another dataset. I tested it on six
synthetic crowdfunding campaigns using mocked Gemini responses.

## Status labels

Used throughout the documentation:

- **V** — independently checked by the project owner on the date named.
- **A** — agent-reported, not independently checked.
- **C** — calculated by a script in this repository.

Every reported number should come from a file in `results/`, with the script
that produced it named. Current headline numbers are **C**.

## Repository map

```text
my-analysis/
├── AGENTS.md                     standing rules for the agent
├── README.md                     this file
├── plan.md                       research question, design, freeze records, progress log
├── mistakes.md                   mistakes, how they were caught, rules added
├── pyproject.toml                declared Python dependencies
├── .opencode/
│   └── agents/                   four zero-shot judge role stubs (deny-all tools)
├── data/
│   ├── README.md                 data dictionary and access rules
│   ├── raw/                      supplied prediction input; never edited
│   └── derived/                  everything built from the raw input
│       ├── frozen/               pre-registered prompts, settings and freeze records
│       ├── map_s1_15.csv         eligible pitch -> season/split map
│       ├── export_s1_15_for_judges.csv
│       ├── predictions.csv       saved AI judge probabilities
│       ├── training_outcomes.csv
│       ├── baseline_logistic_test.csv
│       ├── baseline_majority_test.csv
│       ├── final_test_scoring.csv          joined frame, 3 Dec run
│       └── final_test_scoring_repeat.csv   joined frame, step-by-step repeat
├── src/                          numbered scripts, run in order
└── results/                      tables, verification checks, judge call logs
```

### Data source and preparation

The original data came from [Shark Tank US Dataset by Satya Thirumani, Kaggle](https://www.kaggle.com/datasets/thirumani/shark-tank-us-dataset).

The dataset is published under **CC0 1.0 Public Domain**. The source URL and
licence were checked against Kaggle's dataset metadata on 6 December 2026
(A — agent-checked against the source listing, not independently re-checked by
the project owner). Ask amounts are documented by the source as USD, with
values passed through unchanged.

I prepared a separate prediction-input CSV by selecting the season number,
original requested investment, original offered equity, and industry. I added
`pitch_id`, a row identifier shared with the working copy of the original
dataset. The three prediction inputs were requested investment, offered equity,
and industry. The season number was used to assign splits, and `pitch_id` was
used to link predictions back to outcomes after the predictions were saved.
The model received an opaque record key, which the local map links to `pitch_id`.

### Important external file

The 54-column outcome source is **outside this repository**:

```text
C:\Users\Sree\Desktop\AI Assignment\Shark_Tank_US_dataset_with_pitch_id.csv
```

It is the original 53-column dataset plus the generated `pitch_id`. Its SHA-256
is recorded in `data/derived/frozen/baselines.json`
(`1c9c65a8…a2a3`) and in `results/table_final_test_outcome_summary*.csv`.
Outcomes are joined by `pitch_id` only, after predictions are saved. The
repository cannot reproduce the outcome join without this file.

## Where to find each part

| Topic | File |
|---|---|
| Research question, theory, test design | `plan.md` |
| Standing agent rules and access separation | `AGENTS.md` |
| Column meanings, units and role restrictions | `data/README.md` |
| Frozen split and outcome freeze | `data/derived/frozen/baselines.json` |
| Frozen prompts and model settings | `data/derived/frozen/prompts.json`, `settings.json` |
| Prompt/settings/map hashes | `data/derived/frozen/freeze.json` |
| Progress log and confirmed decisions | `plan.md` (Progress log) |
| Error analysis | [error_analysis.md](error-analysis/error_analysis.md) |
| Mistake log | [mistakes.md](error-analysis/mistakes.md) |
| Final scores and calibration | `results/table_final_*` |
| Repeat scores and calibration | `results/table_final_*_repeat.csv` |
| Bootstrap (3 Dec and repeat) | `results/table_final_bootstrap*.csv` |
| Verification checks | `results/table_*verification.csv`, `table_*checks*.csv` |
| Raw judge responses | `results/judge_calls/gemini/{role}/` (not included in this repository) |

## Run order

Scripts are numbered in execution order.

| Script | Purpose |
|---|---|
| `01_build_judge_exports.py` | Build the sanitised judge export and the local `key -> pitch_id` map; record eligibility counts and exclusions. |
| `02_freeze_prompts.py` | Freeze prompts, settings and artefact hashes before any model call. |
| `03_run_judges.py` | Call the four zero-shot judge roles, log prompts/outputs, write `predictions.csv`. |
| `04_verify_predictions.py` | Verify row/ID coverage, probability ranges, panel mean and threshold rule. |
| `05_extract_training_outcomes.py` | Verify the frozen split and extract training-only outcomes. |
| `06_fit_baselines.py` | Fit the logistic regression and compute the majority baseline; freeze test predictions. |
| `07_verify_baselines.py` | Verify baseline hashes, coverage, probabilities and classifications. |
| `08_evaluate_final.py` | Join test outcomes and run the original four-method evaluation (3 Dec). |
| `09_verify_final.py` | Independently recompute the 3 Dec headline scores and bootstrap intervals. |
| `10_check_outcome_provenance.py` | Compare the original, working-copy and prediction-input files. |
| `11_join_test_outcomes_repeat.py` | Step-by-step repeat: one-to-one join of the 270 test pitches to outcomes. |
| `12_score_final_repeat.py` | Step-by-step repeat: four-method scores, confusion, calibration (no bootstrap). |
| `13_bootstrap_final_repeat.py` | Step-by-step repeat: paired episode-level bootstrap. |

## Reproducing scoring and the bootstrap without model calls

The repeat scores and the paired episode-level bootstrap can be rebuilt from
saved files alone. No Gemini call is made, no model is refitted and no outcome
is re-joined, so no API key is needed.

To generate fresh Gemini predictions, set GEMINI_API_KEY locally using your own Google AI Studio key.

Tested from a clean copy of this repository on 6 December 2026:

```powershell
python src/12_score_final_repeat.py
python src/13_bootstrap_final_repeat.py
```

Inputs used:

| Script | Reads |
|---|---|
| `12_score_final_repeat.py` | `data/derived/final_test_scoring_repeat.csv`, `predictions.csv`, `baseline_logistic_test.csv`, `baseline_majority_test.csv` |
| `13_bootstrap_final_repeat.py` | `data/derived/final_test_scoring_repeat.csv`, `results/table_final_method_scores_repeat.csv`, `results/table_final_bootstrap.csv` |

Order matters: `12` writes `results/table_final_method_scores_repeat.csv`, which
`13` then reads. Expected gates are 24/24 checks in `12` and 14/14 in `13`. The
tested rerun reproduced all 386 comparable cells of the saved repeat tables with
no difference.

The external 54-column outcome CSV is **not** required for this. It is needed
only by the prediction-side and join scripts (`05`, `06`, `08`–`11`). `12`
records that file's SHA-256; when the file is absent it takes the recorded value
from `data/derived/frozen/baselines.json`, so the provenance row is preserved.

## Data files

### `data/raw/`

- `Shark_Tank_prediction_inputs_with_season.csv` — 5 columns:
  `pitch_id`, `Season Number`, `Original Ask Amount`, `Original Offered Equity`,
  `Industry`. This prepared input is kept unchanged once supplied to the
  prediction workflow.

### `data/derived/`

- `map_s1_15.csv` — one row per eligible pitch with `key`, `pitch_id`, `season`,
  `split` (`train`, `validation`, `test`). Frozen split counts: 895 / 196 / 270.
- `export_s1_15_for_judges.csv` — sanitised prediction rows sent to the judges.
- `predictions.csv` — 1,361 rows with four judge probabilities, the panel mean,
  the panel/neutral classes and the model name.
- `training_outcomes.csv` — training-only `Got Deal` values.
- `baseline_logistic_test.csv` — 270 rows, `pitch_id`, `p_logistic`,
  `predicted_logistic`.
- `baseline_majority_test.csv` — 270 rows, `pitch_id`, `p_majority`,
  `predicted_majority`.
- `final_test_scoring.csv` — joined scoring frame from the 3 Dec run.
- `final_test_scoring_repeat.csv` — joined scoring frame from the repeat
  (270 rows, 17 columns, includes source `Season Number` and `Episode Number`).
- `frozen/baselines.json` — frozen baseline specification, hashes and test-ID
  SHA-256 `77ef9ffe…df0739`.
- `frozen/prompts.json` — prompt template, four roles and role-specific focus.
- `frozen/settings.json` — model, endpoint, batching, seed, threshold, units.
- `frozen/freeze.json` — hashes of the prompt, settings, source, export and map.

Not included in this repository: `training_outcomes.csv` and
`final_test_scoring.csv` (the 3 December frame). Neither is needed for the
scoring and bootstrap rerun above. Raw judge call logs
(`results/judge_calls/`) and the 54-column outcome CSV are also not included.

## Agents and prompts

`.opencode/agents/` contains four role stubs: `judge-growth.md`,
`judge-value.md`, `judge-commercial-fit.md` and `judge-neutral.md`. They deny
all tools and are intended to receive only sanitised records in the message.

The production judge run did **not** use the model named in those stubs. The
`.md` front matter records `github-copilot/gpt-5.4-nano` from an earlier provider
attempt that could not be called. The recorded production model is
`gemini-3.5-flash-lite` (`data/derived/frozen/settings.json`;
`predictions.csv` model column), called directly by `03_run_judges.py`.

The actual role wording is in `data/derived/frozen/prompts.json`: one shared
template plus four role focuses. Temperature, top-p and max output tokens were
left unset, so reruns are not guaranteed to reproduce identical probabilities.

## Design rules

- `pitch_id` is a matching key only; it is never a predictor.
- Season is used only for splitting, never as a predictor.
- Inputs are `Original Ask Amount`, `Original Offered Equity`, `Industry`.
- No outcome, post-decision, identifying or free-text field enters a model.
- Predictions are saved before outcomes are joined.
- Panel probability is the arithmetic mean of the growth, value and
  commercial-fit probabilities.
- Classification uses `p >= 0.50` for the panel, neutral judge and logistic
  regression. The majority baseline uses the training majority class and does
  not apply the threshold.
- Logistic regression uses training-only z-scoring and training-only one-hot
  encoding (reference category `Automotive`); unseen categories map to all-zero
  dummies.
- `Season Number` + `Episode Number` is the bootstrap cluster (68 test
  episodes); the paired bootstrap uses 2,000 resamples and seed `20261202`.

## Current status (C unless marked)

- Frozen split: 895 train / 196 validation / 270 test; test seasons 13–15.
- Test outcomes: 270 pitches, 185 deals, 85 no-deals, rate 0.685185.
- Repeat Brier scores: panel 0.278955, neutral 0.267476, logistic 0.217258,
  majority 0.230333.
- Panel minus comparator (95% paired episode bootstrap CI):
  logistic +0.061697 (0.042603 to 0.080662);
  neutral +0.011479 (0.004818 to 0.018479);
  majority +0.048622 (0.031327 to 0.066224). All intervals exclude zero and
  favour the comparator (a positive difference means a higher, worse panel
  Brier score).
- The step-by-step repeat reproduces the 3 Dec scores, confusion counts,
  calibration values, outcome counts and all three bootstrap comparisons.
  Remaining differences are documentation notes and one added provenance row.
- Ask amounts are documented by the source as USD, with values passed through
  unchanged; equity is read as percentage points per the confirmed decision.
- `pitch_id` uniqueness is row-level only and does not prove businesses do not
  repeat.

## Environment

The scripts use `numpy`, `pandas`, `statsmodels` and `matplotlib` (declared in
`pyproject.toml`). On this machine the verified runs used:

```powershell
C:\Users\Sree\anaconda3\python.exe src\13_bootstrap_final_repeat.py
```

The original 3 Dec run and the repeat were executed with the same saved inputs;
no script edits the raw data. `pyproject.toml` is the declared dependency file,
but the exact interpreter used for the 3 Dec run is not recorded.
