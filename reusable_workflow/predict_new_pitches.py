"""Predict deal probabilities for new pitches with the frozen AI panel.

This extension applies the study's frozen growth, value and commercial-fit
prompts to a user-supplied CSV. It reuses the project's existing Gemini call
and response parser in ``src/03_run_judges.py`` and the frozen prompts and
settings in ``data/derived/frozen/``. It does not read the original Shark Tank
CSV, the split map, or any outcome file.

Input CSV (required columns, matched case-insensitively):
    ask       positive number, absolute US dollars, passed through unchanged
              (200000 means $200,000; no thousands conversion)
    equity    percentage points, so 10 means 10% (not 0.10); accepted (0, 100]
    industry  non-empty category text

Output CSV:
    the input columns, in their original order, followed by
    p_growth, p_value, p_commercial_fit, p_deal, predicted_deal, model

``p_deal`` is the arithmetic mean of the three judge probabilities, rounded to
four decimal places. ``predicted_deal`` is 1 when ``p_deal >= 0.50`` and 0
otherwise, using the study's original cutoff.

Environment:
    GEMINI_API_KEY   required for a real run; read from the environment only

Usage:
    python extensions/reusable-prediction/predict_new_pitches.py \
        --input extensions/reusable-prediction/example_pitches.csv \
        --output new_predictions.csv

    python extensions/reusable-prediction/predict_new_pitches.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

# Do not write .pyc files into src/ when the existing runner is imported.
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
FROZEN_DIR = ROOT / "data" / "derived" / "frozen"
PROMPTS_PATH = FROZEN_DIR / "prompts.json"
SETTINGS_PATH = FROZEN_DIR / "settings.json"
FREEZE_PATH = FROZEN_DIR / "freeze.json"
RUNNER_PATH = ROOT / "src" / "03_run_judges.py"

JUDGES = ("growth", "value", "commercial_fit")
REQUIRED_COLUMNS = ("ask", "equity", "industry")
COMPUTED_COLUMNS = (
    "p_growth",
    "p_value",
    "p_commercial_fit",
    "p_deal",
    "predicted_deal",
    "model",
)
KNOWN_INDUSTRIES = frozenset(
    {
        "Automotive",
        "Business Services",
        "Children/Education",
        "Electronics",
        "Fashion/Beauty",
        "Fitness/Sports/Outdoors",
        "Food and Beverage",
        "Green/CleanTech",
        "Health/Wellness",
        "Lifestyle/Home",
        "Liquor/Alcohol",
        "Media/Entertainment",
        "Pet Products",
        "Technology/Software",
        "Travel",
        "Uncertain/Other",
    }
)
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_BATCH_SIZE = 20
DECISION_THRESHOLD = 0.50
PACE_SECONDS = 4.2


@dataclass(frozen=True)
class InputRow:
    line: int
    values: dict[str, str]
    ask: float
    equity: float
    industry: str


_RUNNER = None


def runner():
    """Load the existing judge runner once, without writing bytecode."""
    global _RUNNER
    if _RUNNER is None:
        if not RUNNER_PATH.exists():
            raise SystemExit(
                f"ERROR: existing runner not found at {RUNNER_PATH}. "
                "This extension reuses its Gemini call and response parser."
            )
        spec = importlib.util.spec_from_file_location(
            "reusable_prediction_frozen_runner", RUNNER_PATH
        )
        if spec is None or spec.loader is None:
            raise SystemExit(f"ERROR: could not load the runner at {RUNNER_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _RUNNER = module
    return _RUNNER


def generate(key: str, model: str, prompt: str):
    """Call the existing runner's Gemini function."""
    return runner().generate(key, model, prompt)


def parse_probs(text: str, expected_keys):
    """Parse the existing runner's JSON response format."""
    return runner().parse_probs(text, expected_keys)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_prompts() -> dict[str, str]:
    """Return the three frozen panel prompts, not the neutral prompt."""
    if not PROMPTS_PATH.exists():
        raise SystemExit(f"ERROR: frozen prompts not found at {PROMPTS_PATH}")
    data = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    rendered = data.get("rendered_role_prompt")
    if not isinstance(rendered, dict):
        raise SystemExit("ERROR: frozen prompts.json has no rendered_role_prompt object")
    missing = [judge for judge in JUDGES if not rendered.get(judge)]
    if missing:
        raise SystemExit(f"ERROR: frozen prompts.json is missing roles: {missing}")
    return {judge: rendered[judge] for judge in JUDGES}


def verify_frozen_hashes() -> None:
    """Verify prompts and settings against freeze.json when it is present.

    Only the two files this extension reads are checked. The source CSV,
    export and split-map hashes in freeze.json are deliberately ignored so the
    extension can run without those files.
    """
    if not FREEZE_PATH.exists():
        return
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    expected = freeze.get("hashes", {})
    for name, path in (
        ("prompts.json", PROMPTS_PATH),
        ("settings.json", SETTINGS_PATH),
    ):
        wanted = expected.get(name)
        if wanted and path.exists() and sha256(path) != wanted:
            raise SystemExit(
                f"ERROR: frozen {name} does not match freeze.json. "
                "The extension reuses the frozen prompts and settings; "
                "restore them before running."
            )


def load_settings() -> dict:
    if not SETTINGS_PATH.exists():
        return {}
    return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))


def _clean_header(name: str) -> str:
    return name.replace("\ufeff", "").strip()


def _parse_float(raw: str, field: str, line: int) -> float:
    text = raw.strip()
    if not text:
        raise SystemExit(f"ERROR: line {line}: required field '{field}' is blank")
    try:
        value = float(text)
    except ValueError:
        raise SystemExit(f"ERROR: line {line}: '{field}' is not numeric: {raw!r}")
    if not math.isfinite(value):
        raise SystemExit(f"ERROR: line {line}: '{field}' is not finite: {raw!r}")
    return value


def read_input(path: Path) -> tuple[list[str], list[InputRow]]:
    """Read and validate the input CSV, preserving file order."""
    if not path.exists():
        raise SystemExit(f"ERROR: input CSV not found: {path}")
    if path.is_dir():
        raise SystemExit(f"ERROR: input path is a directory, not a CSV: {path}")

    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            raw_header = next(reader)
        except StopIteration:
            raise SystemExit("ERROR: input CSV is empty")

        header = [_clean_header(name) for name in raw_header]
        if not header or any(not name for name in header):
            raise SystemExit(f"ERROR: input CSV has a blank column name: {raw_header}")
        if len(set(header)) != len(header):
            raise SystemExit(f"ERROR: input CSV has duplicate column names: {header}")

        lowered = [name.lower() for name in header]
        index: dict[str, int] = {}
        for required in REQUIRED_COLUMNS:
            matches = [i for i, name in enumerate(lowered) if name == required]
            if not matches:
                raise SystemExit(
                    f"ERROR: input CSV is missing required column '{required}'. "
                    f"Required columns: {', '.join(REQUIRED_COLUMNS)}. "
                    f"Found: {header}"
                )
            if len(matches) > 1:
                raise SystemExit(
                    f"ERROR: input CSV has more than one column matching '{required}'"
                )
            index[required] = matches[0]

        reserved = {name.lower() for name in COMPUTED_COLUMNS}
        collisions = [name for name in header if name.lower() in reserved]
        if collisions:
            raise SystemExit(
                f"ERROR: input CSV uses reserved output column name(s): {collisions}. "
                "Rename them before running."
            )

        rows: list[InputRow] = []
        for line_no, values in enumerate(reader, start=2):
            if not values or all(value.strip() == "" for value in values):
                raise SystemExit(f"ERROR: line {line_no} is blank")
            if len(values) != len(header):
                raise SystemExit(
                    f"ERROR: line {line_no} has {len(values)} fields; "
                    f"expected {len(header)}"
                )
            values_by_name = {
                header[i]: values[i].strip() for i in range(len(header))
            }
            ask = _parse_float(
                values_by_name[header[index["ask"]]], "ask", line_no
            )
            equity = _parse_float(
                values_by_name[header[index["equity"]]], "equity", line_no
            )
            industry = values_by_name[header[index["industry"]]]
            if not industry:
                raise SystemExit(
                    f"ERROR: line {line_no}: required field 'industry' is blank"
                )
            if ask <= 0:
                raise SystemExit(
                    f"ERROR: line {line_no}: 'ask' must be greater than 0, "
                    f"got {ask:g}"
                )
            if equity <= 0 or equity > 100:
                raise SystemExit(
                    f"ERROR: line {line_no}: 'equity' must be in (0, 100] "
                    f"percentage points; got {equity:g}"
                )
            rows.append(
                InputRow(
                    line=line_no,
                    values=values_by_name,
                    ask=ask,
                    equity=equity,
                    industry=industry,
                )
            )

    if not rows:
        raise SystemExit("ERROR: input CSV has no data rows")
    return header, rows


def warn_about_inputs(rows: list[InputRow]) -> None:
    """Warn about values that are valid but easy to misinterpret."""
    small_asks = [row for row in rows if row.ask < 1000]
    if small_asks:
        print(
            f"warning: {len(small_asks)} ask value(s) are below 1,000. "
            "ask is expected in absolute USD (200000 means $200,000); "
            "values are passed through unchanged, not multiplied."
        )
    small_equity = [row for row in rows if row.equity < 1]
    if small_equity:
        print(
            f"warning: {len(small_equity)} equity value(s) are below 1. "
            "equity is in percentage points (10 means 10%); a value below 1 "
            "may be a proportion."
        )
    unknown = sorted(
        {row.industry for row in rows if row.industry not in KNOWN_INDUSTRIES}
    )
    if unknown:
        print(
            f"warning: {len(unknown)} industry value(s) are not in the "
            f"original 16 categories: {unknown}. They are sent unchanged; "
            "the judges may still reason about them."
        )


def render(prompt: str, records: list[dict]) -> str:
    if "<RECORDS>" not in prompt:
        raise SystemExit("ERROR: frozen prompt has no <RECORDS> placeholder")
    return prompt.replace("<RECORDS>", json.dumps(records, ensure_ascii=False))


def call_with_retries(
    generate_fn: Callable[[str, str], tuple[str | None, tuple | None]],
    model: str,
    prompt: str,
    sleep_fn: Callable[[float], None],
):
    """Call the model, waiting out rate limits as the original runner does."""
    last_error = None
    for attempt in range(1, 10):
        text, err = generate_fn(model, prompt)
        if not err:
            return text, None
        last_error = err
        if err[0] == 429:
            match = re.search(r"retry in ([0-9.]+)s", err[1] or "")
            wait = (float(match.group(1)) + 2.0) if match else 20.0
            print(f"429 rate limit; waiting {wait:.0f}s")
            sleep_fn(min(wait, 120.0))
            continue
        sleep_fn(2 * attempt)
    return None, last_error


def append_log(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run(
    input_path: Path,
    output_path: Path,
    *,
    generate_fn: Callable[[str, str], tuple[str | None, tuple | None]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    model: str | None = None,
    api_key: str | None = None,
    log_path: Path | None = None,
) -> int:
    """Run the three frozen judges over one CSV and write the predictions."""
    if input_path.resolve() == output_path.resolve():
        raise SystemExit("ERROR: --input and --output must be different files")
    if output_path.exists() and output_path.is_dir():
        raise SystemExit(f"ERROR: --output is a directory, not a CSV: {output_path}")

    header, rows = read_input(input_path)
    warn_about_inputs(rows)
    print(
        f"rows read: {len(rows)}; rows sent to judges: {len(rows)}; "
        "rows dropped: 0"
    )

    prompts = load_prompts()
    verify_frozen_hashes()
    settings = load_settings()

    model = model or str(settings.get("model") or DEFAULT_MODEL)
    threshold = float(settings.get("decision_threshold", DECISION_THRESHOLD))
    if threshold != DECISION_THRESHOLD:
        raise SystemExit(
            f"ERROR: frozen decision_threshold is {threshold:g}; "
            "this extension uses the original 0.50 cutoff."
        )
    batch_size = int(settings.get("batch_size") or DEFAULT_BATCH_SIZE)
    if batch_size < 1:
        raise SystemExit(
            f"ERROR: batch_size must be at least 1, got {batch_size}"
        )

    if generate_fn is None:
        key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            raise SystemExit(
                "ERROR: GEMINI_API_KEY is not set in the environment. "
                "Set it before running, or use --self-test for the mocked "
                "test. Nothing was sent."
            )
        generate_fn = lambda m, p: generate(key, m, p)

    if log_path is None:
        log_path = output_path.with_name(output_path.name + ".calls.jsonl")
    if log_path.exists():
        log_path.unlink()

    keyed = [(f"ROW-{i:05d}", row) for i, row in enumerate(rows, start=1)]
    predictions: dict[str, dict[str, float]] = {judge: {} for judge in JUDGES}

    for judge in JUDGES:
        n_batches = math.ceil(len(keyed) / batch_size)
        for batch_no, start in enumerate(
            range(0, len(keyed), batch_size), start=1
        ):
            batch = keyed[start : start + batch_size]
            records = [
                {
                    "key": key,
                    "ask": row.ask,
                    "equity": row.equity,
                    "industry": row.industry,
                }
                for key, row in batch
            ]
            prompt = render(prompts[judge], records)
            text, err = call_with_retries(
                generate_fn, model, prompt, sleep_fn
            )
            if err:
                raise SystemExit(
                    f"ERROR: judge {judge} batch {batch_no}/{n_batches} "
                    f"failed: {err}"
                )
            if not isinstance(text, str):
                raise SystemExit(
                    f"ERROR: judge {judge} batch {batch_no}/{n_batches} "
                    "returned no text"
                )
            try:
                probs = parse_probs(text, [key for key, _ in batch])
            except (ValueError, KeyError, TypeError) as exc:
                raise SystemExit(
                    f"ERROR: judge {judge} batch {batch_no}/{n_batches}: "
                    f"could not parse response: {exc}. "
                    f"Raw response (first 500 chars): {(text or '')[:500]!r}"
                )
            predictions[judge].update(probs)
            append_log(
                log_path,
                {
                    "judge": judge,
                    "batch": batch_no,
                    "model": model,
                    "prompt": prompt,
                    "raw": text,
                    "parsed": probs,
                    "sent_at": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                },
            )
            print(f"{judge} {batch_no}/{n_batches}")
            if not (judge == JUDGES[-1] and batch_no == n_batches):
                sleep_fn(PACE_SECONDS)

    missing = [
        key
        for key, _ in keyed
        if any(key not in predictions[judge] for judge in JUDGES)
    ]
    if missing:
        raise SystemExit(
            f"ERROR: {len(missing)} row(s) are missing a judge probability, "
            f"e.g. {missing[:5]}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header + list(COMPUTED_COLUMNS))
        for key, row in keyed:
            growth = predictions["growth"][key]
            value = predictions["value"][key]
            commercial = predictions["commercial_fit"][key]
            p_deal = round((growth + value + commercial) / 3.0, 4)
            writer.writerow(
                [row.values[name] for name in header]
                + [
                    f"{growth:.4f}",
                    f"{value:.4f}",
                    f"{commercial:.4f}",
                    f"{p_deal:.4f}",
                    int(p_deal >= threshold),
                    model,
                ]
            )

    print(
        f"wrote {output_path}: {len(rows)} rows, input order preserved, "
        "rows dropped: 0"
    )
    print(
        "p_deal = mean(p_growth, p_value, p_commercial_fit), rounded to 4 dp; "
        f"predicted_deal = 1 if p_deal >= {threshold:.2f} else 0"
    )
    print(f"model calls logged to {log_path}")
    return 0


def self_test() -> int:
    """Run synthetic pitches through mocked Gemini responses."""
    print("self-test: synthetic pitches with mocked Gemini responses")
    prompts = load_prompts()
    if set(prompts) != set(JUDGES):
        raise SystemExit(
            "FAIL: frozen prompts do not contain exactly the three panel roles"
        )
    verify_frozen_hashes()
    print(f"PASS frozen prompts: {', '.join(JUDGES)}; hashes verified")

    synthetic = [
        {
            "ask": "200000",
            "equity": "10",
            "industry": "Food and Beverage",
            "note": "mean_0.50",
        },
        {
            "ask": "50000",
            "equity": "25",
            "industry": "Technology/Software",
            "note": "mean_0.60",
        },
        {
            "ask": "1200000",
            "equity": "5",
            "industry": "Lifestyle/Home",
            "note": "mean_0.40",
        },
        {
            "ask": "100000",
            "equity": "12.5",
            "industry": "Health/Wellness",
            "note": "below_0.50",
        },
        {
            "ask": "300000",
            "equity": "20",
            "industry": "Fitness/Sports/Outdoors",
            "note": "above_0.50",
        },
        {
            "ask": "75000",
            "equity": "30",
            "industry": "Pet Products",
            "note": "exactly_0.50",
        },
    ]
    mock_probs = {
        "growth": [0.40, 0.60, 0.20, 0.4999, 0.5001, 0.50],
        "value": [0.45, 0.60, 0.30, 0.4999, 0.5001, 0.50],
        "commercial_fit": [0.65, 0.60, 0.70, 0.4999, 0.5001, 0.50],
    }
    expected_p = ["0.5000", "0.6000", "0.4000", "0.4999", "0.5001", "0.5000"]
    expected_class = ["1", "1", "0", "0", "1", "1"]
    calls: list[tuple[str, str]] = []

    def judge_from_prompt(prompt: str) -> str:
        if "growth-oriented investor" in prompt:
            return "growth"
        if "value-oriented investor" in prompt:
            return "value"
        if "commercially focused investor" in prompt:
            return "commercial_fit"
        raise AssertionError("unexpected judge prompt")

    def fake_generate(model: str, prompt: str):
        calls.append((model, prompt))
        judge = judge_from_prompt(prompt)
        records_text = prompt.split("Records:\n", 1)[1].split(
            "\n\nReturn only", 1
        )[0]
        records = json.loads(records_text)
        # Reverse the response order to prove the writer uses input order.
        payload = [
            {
                "key": record["key"],
                "deal_probability": mock_probs[judge][
                    int(record["key"].split("-")[1]) - 1
                ],
            }
            for record in reversed(records)
        ]
        return json.dumps(payload), None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        input_path = tmp_path / "synthetic_pitches.csv"
        output_path = tmp_path / "synthetic_predictions.csv"
        with open(input_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["ask", "equity", "industry", "note"]
            )
            writer.writeheader()
            writer.writerows(synthetic)

        run(
            input_path,
            output_path,
            generate_fn=fake_generate,
            sleep_fn=lambda _seconds: None,
            model="mock-gemini",
        )

        with open(output_path, newline="", encoding="utf-8") as handle:
            output_rows = list(csv.DictReader(handle))

        if len(output_rows) != len(synthetic):
            raise AssertionError("wrong output row count")
        if [row["note"] for row in output_rows] != [
            row["note"] for row in synthetic
        ]:
            raise AssertionError("row order changed")
        print(
            "PASS row order: output rows follow the input CSV order "
            "(mock replies were reversed)"
        )

        for row, want_p, want_class in zip(
            output_rows, expected_p, expected_class
        ):
            growth, value, commercial = (
                float(row[name])
                for name in ("p_growth", "p_value", "p_commercial_fit")
            )
            mean = round((growth + value + commercial) / 3.0, 4)
            if row["p_deal"] != want_p:
                raise AssertionError(
                    f"p_deal {row['p_deal']} != {want_p}"
                )
            if abs(mean - float(row["p_deal"])) > 1e-4:
                raise AssertionError(
                    "p_deal is not the three-judge arithmetic mean"
                )
            if row["predicted_deal"] != want_class:
                raise AssertionError(
                    f"class {row['predicted_deal']} != {want_class}"
                )
            if row["predicted_deal"] != str(
                int(float(row["p_deal"]) >= 0.50)
            ):
                raise AssertionError(
                    "written class does not follow the written p_deal at 0.50"
                )
        print(
            "PASS average: p_deal is the arithmetic mean of the three "
            "judge probabilities"
        )
        print("PASS cutoff: 0.4999 -> 0; 0.50 -> 1; 0.5001 -> 1 (>= 0.50)")
        print(
            "PASS output: p_growth, p_value, p_commercial_fit, p_deal, "
            "predicted_deal, model"
        )

        if len(calls) != 3:
            raise AssertionError(f"expected 3 mocked calls, got {len(calls)}")
        if any("neutral" in prompt for _, prompt in calls):
            raise AssertionError("the neutral judge must not be called")
        print(
            "PASS judges: only growth, value and commercial_fit were called; "
            "neutral was not used"
        )

        log_path = output_path.with_name(output_path.name + ".calls.jsonl")
        if not log_path.exists():
            raise AssertionError("call log missing")
        log_records = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(log_records) != 3:
            raise AssertionError("wrong number of call-log records")
        if {record["model"] for record in log_records} != {"mock-gemini"}:
            raise AssertionError("call log does not record the model name")
        if not all(
            record["prompt"] and record["raw"] and record["parsed"]
            for record in log_records
        ):
            raise AssertionError("call log is missing prompt, raw or parsed")
        print(
            "PASS logging: prompt, raw response and model name saved for "
            "every call"
        )

        def expect_failure(text: str, needle: str, name: str) -> None:
            bad_path = tmp_path / f"bad_{name}.csv"
            bad_path.write_text(text, encoding="utf-8")
            try:
                run(
                    bad_path,
                    tmp_path / f"bad_{name}.out.csv",
                    generate_fn=fake_generate,
                    sleep_fn=lambda _seconds: None,
                )
            except SystemExit as exc:
                message = str(exc)
                if needle.lower() not in message.lower():
                    raise AssertionError(
                        f"{name}: expected {needle!r}, got {message!r}"
                    )
                print(f"PASS validation ({name}): {message}")
                return
            raise AssertionError(
                f"{name}: expected SystemExit, but the run succeeded"
            )

        expect_failure(
            "ask,equity\n200000,10\n",
            "missing required column 'industry'",
            "missing_column",
        )
        expect_failure(
            "ask,equity,industry\n,10,Food and Beverage\n",
            "ask' is blank",
            "blank_ask",
        )
        expect_failure(
            "ask,equity,industry\n200000,ten,Food and Beverage\n",
            "not numeric",
            "non_numeric_equity",
        )
        expect_failure(
            "ask,equity,industry\n0,10,Food and Beverage\n",
            "greater than 0",
            "zero_ask",
        )
        expect_failure(
            "ask,equity,industry\n200000,101,Food and Beverage\n",
            "(0, 100]",
            "equity_over_100",
        )
        expect_failure(
            "ask,equity,industry\n200000,0,Food and Beverage\n",
            "(0, 100]",
            "equity_zero",
        )
        expect_failure(
            "ask,equity,industry\n",
            "no data rows",
            "no_rows",
        )
        try:
            run(
                input_path,
                input_path,
                generate_fn=fake_generate,
                sleep_fn=lambda _seconds: None,
            )
        except SystemExit as exc:
            if "different files" not in str(exc):
                raise AssertionError(
                    f"same-path guard: unexpected message: {exc}"
                )
            print(f"PASS validation (same_path): {exc}")
        else:
            raise AssertionError(
                "same_path: expected SystemExit, but the run succeeded"
            )
        print(
            "PASS validation: missing columns, bad ask/equity values and a "
            "same input/output path stop before any model call"
        )

    print("SELF-TEST PASSED")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Predict deal probabilities for new pitches with the frozen "
            "growth, value and commercial-fit judges."
        ),
        epilog=(
            "Input columns: ask (positive, absolute USD; 200000 = $200,000), "
            "equity (percentage points; 10 = 10%), industry (text). "
            "The output adds p_growth, p_value, p_commercial_fit, p_deal, "
            "predicted_deal and model. The decision is 1 when the "
            "four-decimal mean is >= 0.50, otherwise 0. "
            "GEMINI_API_KEY must be set in the environment for a real run."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Input CSV with ask, equity and industry.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV path.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Optional model override. Defaults to the frozen model in "
            "data/derived/frozen/settings.json."
        ),
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help=(
            "Run synthetic pitches through mocked Gemini responses and exit. "
            "No API key or network call is used."
        ),
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless --self-test is used")
    return run(args.input, args.output, model=args.model)


if __name__ == "__main__":
    raise SystemExit(main())
