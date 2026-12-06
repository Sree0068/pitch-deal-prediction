"""Check where `Got Deal` came from, without modifying any data.

Compares:
  * the original 53-column dataset;
  * the 54-column working copy that the final evaluation read;
  * the 5-column prediction-input file.

The checks establish whether the working copy is simply the original dataset
with a `pitch_id` column added, and whether the prediction-input file contains
`Got Deal` at all.

Writes:
  results/table_outcome_provenance.csv
  results/table_outcome_provenance_files.csv
"""

import csv
import hashlib
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

ORIGINAL = Path.home() / "Desktop" / "AI Assignment" / "Shark Tank US dataset.csv"
WORKING = (
    Path.home()
    / "Desktop"
    / "AI Assignment"
    / "Shark_Tank_US_dataset_with_pitch_id.csv"
)
PREDICTION_INPUT = (
    ROOT / "data" / "raw" / "Shark_Tank_prediction_inputs_with_season.csv"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    original = pd.read_csv(ORIGINAL, encoding="utf-8-sig")
    working = pd.read_csv(WORKING, dtype={"pitch_id": str}, encoding="utf-8-sig")
    prediction_input = pd.read_csv(
        PREDICTION_INPUT, dtype={"pitch_id": str}, encoding="utf-8-sig"
    )

    checks = []

    def add(check, expected, observed, passed, note=""):
        checks.append((check, expected, observed, bool(passed), note))

    add("original_rows", 1485, len(original), len(original) == 1485)
    add("original_columns", 53, len(original.columns), len(original.columns) == 53)
    add("working_rows", 1485, len(working), len(working) == 1485)
    add("working_columns", 54, len(working.columns), len(working.columns) == 54)
    add("prediction_input_rows", 1485, len(prediction_input),
        len(prediction_input) == 1485)
    add("prediction_input_columns", 5, len(prediction_input.columns),
        len(prediction_input.columns) == 5)

    add("original_has_got_deal", True, "Got Deal" in original.columns,
        "Got Deal" in original.columns)
    add("working_has_got_deal", True, "Got Deal" in working.columns,
        "Got Deal" in working.columns)
    add("prediction_input_has_got_deal", False, "Got Deal" in prediction_input.columns,
        "Got Deal" not in prediction_input.columns)

    expected_columns = ["pitch_id"] + list(original.columns)
    add("working_is_original_plus_pitch_id_at_front", True,
        list(working.columns) == expected_columns,
        list(working.columns) == expected_columns,
        "working columns = pitch_id + the 53 original columns, in order")

    common_columns = list(original.columns)
    same_frame = original[common_columns].reset_index(drop=True).equals(
        working[common_columns].reset_index(drop=True)
    )
    add("all_53_common_columns_row_for_row_equal", True, same_frame, same_frame,
        "exact DataFrame equality, including dtype and row order")

    got_equal = original["Got Deal"].equals(working["Got Deal"])
    amount_equal = original["Total Deal Amount"].equals(working["Total Deal Amount"])
    add("got_deal_row_order_equal", True, got_equal, got_equal,
        "Series.equals; handles matching NaN values correctly")
    add("total_deal_amount_row_order_equal", True, amount_equal, amount_equal,
        "Series.equals; handles matching NaN values correctly")

    expected_ids = [f"P{i:05d}" for i in range(1, len(working) + 1)]
    sequential = working["pitch_id"].tolist() == expected_ids
    add("pitch_id_is_sequential_in_row_order", True, sequential, sequential,
        "P00001 ... P01485")
    add("pitch_id_unique", 1485, working["pitch_id"].nunique(),
        working["pitch_id"].nunique() == 1485 and working["pitch_id"].is_unique)

    results_path = RESULTS / "table_outcome_provenance.csv"
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["check", "expected", "observed", "passed", "note"])
        w.writerows(checks)

    files = [
        ("original_53_column_dataset", ORIGINAL, original),
        ("working_54_column_copy", WORKING, working),
        ("prediction_input_5_column_file", PREDICTION_INPUT, prediction_input),
    ]
    file_rows = []
    for role, path, frame in files:
        stat = path.stat()
        file_rows.append(
            (
                role,
                str(path),
                sha256(path),
                len(frame),
                len(frame.columns),
                datetime.fromtimestamp(stat.st_ctime).strftime("%Y-%m-%d %H:%M:%S"),
                datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            )
        )

    files_path = RESULTS / "table_outcome_provenance_files.csv"
    with open(files_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "role",
                "path",
                "sha256",
                "rows",
                "columns",
                "file_created",
                "file_modified",
            ]
        )
        w.writerows(file_rows)

    failed = [c for c in checks if not c[3]]
    print(results_path.read_text(encoding="utf-8"))
    print(files_path.read_text(encoding="utf-8"))
    print(f"checks passed: {len(checks) - len(failed)} / {len(checks)}")
    if failed:
        for c in failed:
            print("FAILED:", c)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
