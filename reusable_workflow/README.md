# Reusable prediction workflow

This extension applies the study's frozen **growth**, **value** and
**commercial-fit** judge prompts to a new CSV of pitches. It returns the three
judge probabilities, their arithmetic mean, and a deal/no-deal decision at the
study's original **0.50** cutoff.

It is a prediction tool, not a causal model. It does not read the original
Shark Tank CSV, the split map, or any outcome file.

## Files

| File | Purpose |
|---|---|
| `predict_new_pitches.py` | The workflow: input validation, Gemini calls, parsing, output, and a mocked self-test. |
| `example_pitches.csv` | Six fictional pitches in the required format. |
| `README.md` | This document. |

## What it reuses

The extension runs inside the existing project and reuses:

- the frozen panel prompts in `data/derived/frozen/prompts.json`
  (`growth`, `value`, `commercial_fit`; the neutral judge is deliberately not
  used);
- the frozen model, batch size and decision threshold in
  `data/derived/frozen/settings.json`;
- the Gemini request, call and JSON response parser in
  `src/03_run_judges.py`;
- the prompt/settings hashes in `data/derived/frozen/freeze.json`, checked when
  that file is present.

It does **not** read:

- `data/raw/Shark_Tank_prediction_inputs_with_season.csv`;
- `data/derived/map_s1_15.csv`;
- `data/derived/predictions.csv`;
- any outcome file or the 54-column working copy.

The extension sets `sys.dont_write_bytecode = True` before importing the
runner, so it does not create or update `src/__pycache__`.

## Requirements

- Run from the project root, so the extension can find `src/` and
  `data/derived/frozen/`.
- Python 3.10 or newer. The project venv is fine.
- Standard library only; no extra packages.
- `GEMINI_API_KEY` in the process environment for a real run.

## Input format

The input is a UTF-8 CSV (a UTF-8 BOM is accepted). It must contain these three
columns, matched case-insensitively:

| Column | Required | Meaning | Validation |
|---|---|---|---|
| `ask` | yes | Money requested | Numeric, finite, greater than 0. Passed through unchanged. |
| `equity` | yes | Equity offered | Numeric, finite, greater than 0 and at most 100. |
| `industry` | yes | Industry category | Non-empty text. |

Extra columns are allowed. They are copied to the output unchanged and in their
original order, but they are **not** sent to the model. Only `ask`, `equity` and
`industry` are sent.

### Ask unit and scale

**Expected ask: a positive number in US dollars at absolute scale.**
`200000` means **$200,000** (two hundred thousand dollars), not a value in
thousands and not $200.

This matches the original prediction-input file, where `Original Ask Amount`
contains values such as `50000`, `460000` and `1200000`, and the values are
passed to the judges unchanged. The source documents the column as USD, but the
project has not independently verified the currency or scale (status A/U). The
extension performs **no conversion and no rescaling**. If your figure is in
thousands, multiply it yourself before running.

A warning is printed for asks below 1,000, because those are easy to
misinterpret.

### Equity: 10 means 10%

Equity is in **percentage points**, so:

- `10` means **10%**;
- `25` means 25%;
- `12.5` means 12.5%.

Do **not** write `0.10` for 10%. The accepted range is `(0, 100]`. A warning is
printed for values below 1, because those may be proportions.

### Industry

The original 16 categories are:

`Automotive`, `Business Services`, `Children/Education`, `Electronics`,
`Fashion/Beauty`, `Fitness/Sports/Outdoors`, `Food and Beverage`,
`Green/CleanTech`, `Health/Wellness`, `Lifestyle/Home`, `Liquor/Alcohol`,
`Media/Entertainment`, `Pet Products`, `Technology/Software`, `Travel`,
`Uncertain/Other`.

An unknown category is accepted with a warning; the judges may still reason
about it, but it is outside the frozen evaluation distribution.

### Row order

The output preserves the input row order. Internally, the script assigns
opaque keys `ROW-00001`, `ROW-00002`, ... in input order and matches model
responses back by key, so a model that returns records in a different order
cannot reorder the output.

## Output format

The output CSV contains:

1. every input column, in its original order;
2. `p_growth`;
3. `p_value`;
4. `p_commercial_fit`;
5. `p_deal` — the arithmetic mean of the three judge probabilities, rounded to
   four decimal places;
6. `predicted_deal` — `1` when `p_deal >= 0.50`, otherwise `0`;
7. `model` — the model id used for the call.

The 0.50 cutoff is the study's original rule. Rounding the mean to four decimal
places, the same precision as the study's saved `p_deal`, keeps the written
average and the written decision consistent. The neutral judge is not part of
the mean.

A sidecar log is written to `<output>.calls.jsonl`. It has one JSON line per
model call with the judge, batch, model, full prompt, raw response, parsed
probabilities and UTC timestamp. The log is overwritten at the start of each
run. It never contains the API key.

## Set the API key

The key is read **only** from the `GEMINI_API_KEY` environment variable. It is
not read from `.env`, not printed, and not written to the log.

PowerShell:

```powershell
$env:GEMINI_API_KEY = "your-key-here"
```

The script never sends anything if the key is missing.

## Run

The exact command:

```powershell
python extensions/reusable-prediction/predict_new_pitches.py --input extensions/reusable-prediction/example_pitches.csv --output new_predictions.csv
```

This makes live Gemini calls and needs a valid `GEMINI_API_KEY`. It writes
`new_predictions.csv` and `new_predictions.csv.calls.jsonl` in the current
directory.

The optional `--model` argument overrides the frozen model id. Use it only for
testing; the default is the frozen `gemini-3.5-flash-lite`.

## Test

### Self-test command

The self-test uses six synthetic pitches and a mocked Gemini function. It makes
no network call and needs no API key.

```powershell
python extensions/reusable-prediction/predict_new_pitches.py --self-test
```

### Self-test results

Run on 6 December 2026 with the project venv. Exact output:

```text
self-test: synthetic pitches with mocked Gemini responses
PASS frozen prompts: growth, value, commercial_fit; hashes verified
rows read: 6; rows sent to judges: 6; rows dropped: 0
growth 1/1
value 1/1
commercial_fit 1/1
wrote C:\Users\Sree\AppData\Local\Temp\tmpwuj9fp16\synthetic_predictions.csv: 6 rows, input order preserved, rows dropped: 0
p_deal = mean(p_growth, p_value, p_commercial_fit), rounded to 4 dp; predicted_deal = 1 if p_deal >= 0.50 else 0
model calls logged to C:\Users\Sree\AppData\Local\Temp\tmpwuj9fp16\synthetic_predictions.csv.calls.jsonl
PASS row order: output rows follow the input CSV order (mock replies were reversed)
PASS average: p_deal is the arithmetic mean of the three judge probabilities
PASS cutoff: 0.4999 -> 0; 0.50 -> 1; 0.5001 -> 1 (>= 0.50)
PASS output: p_growth, p_value, p_commercial_fit, p_deal, predicted_deal, model
PASS judges: only growth, value and commercial_fit were called; neutral was not used
PASS logging: prompt, raw response and model name saved for every call
PASS validation (missing_column): ERROR: input CSV is missing required column 'industry'. Required columns: ask, equity, industry. Found: ['ask', 'equity']
PASS validation (blank_ask): ERROR: line 2: required field 'ask' is blank
PASS validation (non_numeric_equity): ERROR: line 2: 'equity' is not numeric: 'ten'
PASS validation (zero_ask): ERROR: line 2: 'ask' must be greater than 0, got 0
PASS validation (equity_over_100): ERROR: line 2: 'equity' must be in (0, 100] percentage points; got 101
PASS validation (equity_zero): ERROR: line 2: 'equity' must be in (0, 100] percentage points; got 0
PASS validation (no_rows): ERROR: input CSV has no data rows
PASS validation (same_path): ERROR: --input and --output must be different files
PASS validation: missing columns, bad ask/equity values and a same input/output path stop before any model call
SELF-TEST PASSED
```

The temporary path is created and removed by the test.

### Example CSV with mocked responses

The actual `example_pitches.csv` was also run through the same mocked path. The
mock returned the records in reverse order, and the output still followed the
input order:

| `pitch_name` | `p_growth` | `p_value` | `p_commercial_fit` | `p_deal` | `predicted_deal` |
|---|---:|---:|---:|---:|---:|
| Example Snack Co | 0.4000 | 0.4500 | 0.6500 | 0.5000 | 1 |
| Example App Co | 0.6000 | 0.6000 | 0.6000 | 0.6000 | 1 |
| Example Wellness Co | 0.2000 | 0.3000 | 0.7000 | 0.4000 | 0 |
| Example Home Co | 0.4999 | 0.4999 | 0.4999 | 0.4999 | 0 |
| Example Fitness Co | 0.5001 | 0.5001 | 0.5001 | 0.5001 | 1 |
| Example Pet Co | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 1 |

This checks the arithmetic mean, the `>= 0.50` boundary, and row order on the
file used by the documented command.

### Missing-key guard

The documented command was also run without a key in the environment. It
stopped before any model call:

```text
rows read: 6; rows sent to judges: 6; rows dropped: 0
ERROR: GEMINI_API_KEY is not set in the environment. Set it before running, or use --self-test for the mocked test. Nothing was sent.
```

Exit code `1`; `new_predictions.csv` was not created. The live command was not
run with a real key in this session.

### Isolated-tree check

To confirm the extension does not depend on the original dataset, I copied only
these files into a temporary tree:

- `extensions/reusable-prediction/` (the extension and example CSV);
- `src/03_run_judges.py`;
- `data/derived/frozen/{prompts.json,settings.json,freeze.json}`.

The temporary tree had no `data/raw/`, no `map_s1_15.csv`, no
`predictions.csv`, and no outcome file. The self-test still exited `0` with
`SELF-TEST PASSED`. The check printed:

```text
raw_csv_present: False
split_map_present: False
predictions_present: False
exit_code: 0
SELF-TEST PASSED
```

This is the direct test of the requirement that the extension runs on a user
CSV without the original Shark Tank CSV, split map, or outcome file.

### Crowdfunding demo input

On 6 December 2026 I built `crowdfunding_demo_inputs.csv` from the first six
valid rows of
`C:\Users\Sree\Downloads\equity_crowdfunding_sintetico.csv` with
`instrument = Equity`. The source has 3,000 rows, 2,243 of them
`instrument = Equity`. "Valid" here means `target_amount_eur`,
`equity_offered_pct` and `sector` are nonblank; `target_amount_eur` is numeric
and greater than 0; and `equity_offered_pct` is numeric in `(0, 100]`.

The conversion rules were:

- `ask` = `target_amount_eur` × **1.10 USD per EUR**, an illustrative rate for
  this synthetic demo, rounded to two decimals with half-up rounding;
- `equity` = `equity_offered_pct` unchanged, in percentage points
  (`10` still means 10%);
- `industry` = `sector` unchanged;
- the output has only `ask`, `equity`, `industry`, in that order;
- the source `success` column was **not** used or copied.

| Source line | Campaign | `target_amount_eur` | `ask` (USD) | `equity` | `industry` |
|---:|---|---:|---:|---:|---|
| 2 | CF00001 | 668970.98 | 735868.08 | 10.67 | Impacto social |
| 3 | CF00002 | 270464.54 | 297510.99 | 6.9 | Fintech |
| 4 | CF00003 | 282683.1 | 310951.41 | 11.99 | Salud |
| 5 | CF00004 | 281787.75 | 309966.53 | 11.26 | Inmobiliario |
| 6 | CF00005 | 141972.53 | 156169.78 | 13.91 | Alimentación |
| 7 | CF00006 | 875706.11 | 963276.72 | 15.75 | Tecnología |

**Recorded conversion rate: 1 EUR = 1.10 USD** (illustrative, synthetic demo).
The source file was opened read-only; its SHA-256 is
`8fb72b8c7fb73116fede52cd817fe8beb5a67f47085871348a469e76e43b7562`.

The live command is:

```powershell
python extensions/reusable-prediction/predict_new_pitches.py --input extensions/reusable-prediction/crowdfunding_demo_inputs.csv --output extensions/reusable-prediction/crowdfunding_demo_predictions.csv
```

`GEMINI_API_KEY` was not set in this session, so the live command was not run
and `crowdfunding_demo_predictions.csv` was not created. A mocked run on the
same external CSV, with output written to a temporary directory, produced six
rows in input order; every `p_deal` equalled the mean of the three judge
probabilities to within `1e-4`, and the `0.50` cutoff behaved as documented.
The Spanish sector values were flagged as outside the original 16 categories
and were sent unchanged, as the workflow specifies.

## Verification status and limits

- The tests above are **C** (agent-run, calculated), not independently verified
  by the project owner.
- The ask unit is documented by the source as USD and passed through unchanged;
  it is **not independently verified** (A/U). The extension does not convert it.
- Equity is read as percentage points per the project's confirmed decision.
- The self-test checks arithmetic, validation, ordering and logging. It does
  not measure model accuracy.
- Live probabilities can vary between runs because temperature and top-p were
  left unset in the frozen settings, as in the original study.
- Only the three required fields are sent to the model. Extra input columns stay
  local.
- This is a prediction workflow. It does not support causal claims.

## Scope

Created entirely inside `extensions/reusable-prediction/`:

- `extensions/reusable-prediction/predict_new_pitches.py`
- `extensions/reusable-prediction/example_pitches.csv`
- `extensions/reusable-prediction/README.md`

No file in `src/`, the root `README.md`, `data/derived/frozen/`, `data/raw/`,
or `results/` was edited. A hash check over 341 protected files (`src/`,
`data/raw/`, `data/derived/`, `results/`, and the root documentation) produced
the same combined SHA-256 before and after the work:
`cf4f7ecb64260bb2e99c2731e17b5ef894bc6fb9a27408c16bf10f1c9f29e9db`.

The GitHub upload is left to the project owner.
