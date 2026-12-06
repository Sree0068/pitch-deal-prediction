"""Verify the frozen split and extract training-only outcomes.

Reads:
  data/raw/Shark_Tank_prediction_inputs_with_season.csv   (features + seasons)
  data/derived/map_s1_15.csv                              (frozen key/split map)
  <Desktop>/AI Assignment/Shark_Tank_US_dataset_with_pitch_id.csv
                                                          (outcomes by pitch_id)

Writes:
  data/derived/training_outcomes.csv
  results/table_baseline_split_check.csv
  results/table_training_outcome_check.csv

The 54-column working copy is read only for `pitch_id`, `Season Number`,
`Original Ask Amount`, `Original Offered Equity`, `Industry`, `Got Deal` and
`Total Deal Amount`.  `Got Deal` is stored only for training pitch_ids; no
validation or test outcome is selected, joined, summarised or scored.
"""

import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Shark_Tank_prediction_inputs_with_season.csv"
MAP = ROOT / "data" / "derived" / "map_s1_15.csv"
WORK_COPY = (
    Path.home() / "Desktop" / "AI Assignment"
    / "Shark_Tank_US_dataset_with_pitch_id.csv"
)
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "results"

ASK = "Original Ask Amount"
EQUITY = "Original Offered Equity"
INDUSTRY = "Industry"
OUTCOME = "Got Deal"
DEAL_AMOUNT = "Total Deal Amount"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_for(season: int) -> str:
    if 1 <= season <= 10:
        return "train"
    if 11 <= season <= 12:
        return "validation"
    if 13 <= season <= 15:
        return "test"
    return "out_of_scope"


def to_float(text: str):
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def write_check_table(rows, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["check", "expected", "observed", "passed", "detail"])
        for row in rows:
            w.writerow(row)


def main() -> None:
    if not WORK_COPY.exists():
        raise SystemExit(
            f"outcome source not found: {WORK_COPY}\n"
            "Cannot fit a baseline without training outcomes."
        )

    # ---------------------------------------------------------------- features
    raw = pd.read_csv(RAW, dtype={"pitch_id": str}, encoding="utf-8-sig")
    expected_header = ["pitch_id", "Season Number", ASK, EQUITY, INDUSTRY]
    assert list(raw.columns) == expected_header, list(raw.columns)

    raw["season"] = pd.to_numeric(raw["Season Number"], errors="coerce")
    raw["ask_num"] = pd.to_numeric(raw[ASK], errors="coerce")
    raw["equity_num"] = pd.to_numeric(raw[EQUITY], errors="coerce")
    raw["industry_clean"] = raw[INDUSTRY].astype("string").str.strip()

    print(f"source rows: {len(raw)}  sha256: {sha256(RAW)}")

    # Filter 1: seasons 1-15 only.
    in_scope = raw[raw["season"].between(1, 15)].copy()
    out_scope = raw[~raw["season"].between(1, 15)].copy()
    print(
        f"drop seasons 16-17: -{len(out_scope)}  remaining: {len(in_scope)}"
        "  reason: seasons 16-17 are outside the study"
    )

    # Filter 2: the fixed eligibility rule used by 01.
    valid_inputs = (
        in_scope["ask_num"].notna()
        & in_scope["equity_num"].notna()
        & (in_scope["ask_num"] > 0)
        & (in_scope["equity_num"] > 0)
        & in_scope["industry_clean"].notna()
        & (in_scope["industry_clean"] != "")
    )
    eligible = in_scope[valid_inputs].copy()
    ineligible = in_scope[~valid_inputs].copy()
    print(
        f"drop ineligible inputs: -{len(ineligible)}  remaining: {len(eligible)}"
        "  reason: blank/non-numeric/non-positive ask or equity, or blank industry"
    )

    eligible["split"] = eligible["season"].map(split_for)
    expected_sets = {
        s: set(eligible.loc[eligible["split"] == s, "pitch_id"])
        for s in ("train", "validation", "test")
    }
    for s in ("train", "validation", "test"):
        print(f"{s} rows: {len(expected_sets[s])}")

    # ------------------------------------------------------------- frozen map
    mapping = pd.read_csv(MAP, dtype={"pitch_id": str}, encoding="utf-8-sig")
    assert list(mapping.columns) == ["key", "pitch_id", "season", "split"]
    observed_sets = {
        s: set(mapping.loc[mapping["split"] == s, "pitch_id"])
        for s in ("train", "validation", "test")
    }

    map_dupes = int(mapping["pitch_id"].duplicated().sum())
    # Compare like-for-like: the map covers the eligible seasons 1-15 rows only,
    # not the 124 out-of-scope rows in the source file.
    eligible_ids = set(eligible["pitch_id"])
    missing_any = set(mapping["pitch_id"]) - eligible_ids
    extra_any = eligible_ids - set(mapping["pitch_id"])

    # Season values in map must agree with the prediction-input file.
    season_check = mapping.merge(
        raw[["pitch_id", "season"]], on="pitch_id", how="left", suffixes=("_map", "_raw")
    )
    season_mismatches = int(
        (season_check["season_map"].astype(float) != season_check["season_raw"].astype(float)).sum()
    )

    test_seasons = mapping.loc[mapping["split"] == "test", "season"]
    test_season_min = int(test_seasons.min())
    test_season_max = int(test_seasons.max())

    split_rows = [
        ("prediction_input_rows", 1485, len(raw), len(raw) == 1485, "5-column input file"),
        ("eligible_s1_15_rows", 1361, len(eligible), len(eligible) == 1361,
         "seasons 1-15, valid inputs"),
        ("train_rows", 895, len(expected_sets["train"]), len(expected_sets["train"]) == 895,
         "seasons 1-10"),
        ("validation_rows", 196, len(expected_sets["validation"]),
         len(expected_sets["validation"]) == 196, "seasons 11-12"),
        ("test_rows", 270, len(expected_sets["test"]), len(expected_sets["test"]) == 270,
         "seasons 13-15"),
        ("map_rows", 1361, len(mapping), len(mapping) == 1361, "frozen map_s1_15.csv"),
        ("map_unique_pitch_ids", 1361, mapping["pitch_id"].nunique(),
         mapping["pitch_id"].nunique() == 1361 and map_dupes == 0,
         f"duplicate pitch_id rows: {map_dupes}"),
        ("map_pitch_ids_all_in_input", 1361, len(mapping) - len(missing_any),
         len(missing_any) == 0, f"missing: {len(missing_any)}"),
        ("input_pitch_ids_all_in_map", 1361, len(mapping) - len(extra_any),
         len(extra_any) == 0, f"extra: {len(extra_any)}"),
        ("map_season_values_match_input", len(mapping), len(mapping) - season_mismatches,
         season_mismatches == 0, f"mismatches: {season_mismatches}"),
        ("test_season_min", 13, test_season_min, test_season_min == 13, "seasons 13-15"),
        ("test_season_max", 15, test_season_max, test_season_max == 15, "seasons 13-15"),
    ]

    for s in ("train", "validation", "test"):
        missing = expected_sets[s] - observed_sets[s]
        extra = observed_sets[s] - expected_sets[s]
        split_rows.append(
            (
                f"{s}_pitch_ids_match_map",
                len(expected_sets[s]),
                len(expected_sets[s] & observed_sets[s]),
                expected_sets[s] == observed_sets[s],
                f"missing_from_map={len(missing)}; extra_in_map={len(extra)}",
            )
        )

    # ------------------------------------- confirm the working copy is the same records
    work_cols = ["pitch_id", "Season Number", ASK, EQUITY, INDUSTRY]
    work = pd.read_csv(WORK_COPY, dtype={"pitch_id": str}, usecols=work_cols,
                       encoding="utf-8-sig")
    work["season"] = pd.to_numeric(work["Season Number"], errors="coerce")
    work["ask_num"] = pd.to_numeric(work[ASK], errors="coerce")
    work["equity_num"] = pd.to_numeric(work[EQUITY], errors="coerce")
    work["industry_clean"] = work[INDUSTRY].astype("string").str.strip()

    feature_check = raw.merge(
        work[["pitch_id", "season", "ask_num", "equity_num", "industry_clean"]],
        on="pitch_id",
        how="outer",
        suffixes=("_raw", "_work"),
        indicator=True,
    )
    both = int((feature_check["_merge"] == "both").sum())
    season_diff = int(
        ((feature_check["season_raw"] - feature_check["season_work"]).abs() > 1e-9).sum()
    )
    ask_diff = int(
        ((feature_check["ask_num_raw"] - feature_check["ask_num_work"]).abs() > 1e-9).sum()
    )
    equity_diff = int(
        ((feature_check["equity_num_raw"] - feature_check["equity_num_work"]).abs() > 1e-9).sum()
    )
    industry_diff = int(
        (
            feature_check["industry_clean_raw"].astype("string").str.strip()
            != feature_check["industry_clean_work"].astype("string").str.strip()
        ).sum()
    )

    split_rows += [
        ("working_copy_pitch_id_set_matches_input", 1485, both, both == 1485,
         f"merge_both={both}; raw_only={int((feature_check['_merge']=='left_only').sum())}; "
         f"work_only={int((feature_check['_merge']=='right_only').sum())}"),
        ("working_copy_season_values_match_input", 1485, 1485 - season_diff,
         season_diff == 0, f"mismatches: {season_diff}"),
        ("working_copy_ask_values_match_input", 1485, 1485 - ask_diff,
         ask_diff == 0, f"mismatches: {ask_diff}"),
        ("working_copy_equity_values_match_input", 1485, 1485 - equity_diff,
         equity_diff == 0, f"mismatches: {equity_diff}"),
        ("working_copy_industry_values_match_input", 1485, 1485 - industry_diff,
         industry_diff == 0, f"mismatches: {industry_diff}"),
    ]

    RESULTS.mkdir(parents=True, exist_ok=True)
    split_path = RESULTS / "table_baseline_split_check.csv"
    write_check_table(split_rows, split_path)

    failed = [r for r in split_rows if not r[3]]
    if failed:
        for row in failed:
            print(f"SPLIT CHECK FAILED: {row}")
        raise SystemExit(
            "Test/split IDs cannot be verified against the frozen map; stopping before "
            "outcome extraction. See " + str(split_path)
        )
    print("split and test-ID checks: all passed")

    # ----------------------------------------- training outcomes, training rows only
    train_ids = expected_sets["train"]
    kept = {}
    duplicate_train_ids = []
    with open(WORK_COPY, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = (row.get("pitch_id") or "").strip()
            # Rows outside training are ignored: their outcome values are not stored.
            if pid not in train_ids:
                continue
            if pid in kept:
                duplicate_train_ids.append(pid)
            kept[pid] = (
                (row.get(OUTCOME) or "").strip(),
                (row.get(DEAL_AMOUNT) or "").strip(),
            )

    missing_outcomes = train_ids - set(kept)
    if missing_outcomes or duplicate_train_ids:
        raise SystemExit(
            "training outcome extraction failed: "
            f"missing={len(missing_outcomes)} duplicates={len(duplicate_train_ids)}"
        )
    print(
        f"training outcome rows kept: {len(kept)}"
        f"  (dropped non-training rows without storing their Got Deal)"
    )

    parsed = {}
    for pid, (got_text, amount_text) in kept.items():
        got = to_float(got_text)
        parsed[pid] = (got, amount_text != "")

    got_values = sorted({v[0] for v in parsed.values()})
    missing_got = sum(v[0] is None for v in parsed.values())
    if missing_got or not set(got_values).issubset({0.0, 1.0}):
        raise SystemExit(
            f"unexpected training Got Deal coding: values={got_values} missing={missing_got}"
        )

    deals = sum(1 for v in parsed.values() if v[0] == 1.0)
    no_deals = sum(1 for v in parsed.values() if v[0] == 0.0)
    amount_when_deal = sum(1 for got, has_amount in parsed.values() if got == 1.0 and has_amount)
    amount_when_no_deal = sum(
        1 for got, has_amount in parsed.values() if got == 0.0 and has_amount
    )
    coding_consistent = amount_when_deal == deals and amount_when_no_deal == 0

    print(
        f"training outcomes: n={len(parsed)}  deals={deals}  no_deals={no_deals}"
        f"  deal_rate={deals / len(parsed):.12f}"
    )
    print(
        "training coding check: "
        f"deal_amount_present_when_deal={amount_when_deal}/{deals}; "
        f"deal_amount_present_when_no_deal={amount_when_no_deal}/{no_deals}; "
        f"consistent={coding_consistent}"
    )

    outcomes_path = DERIVED / "training_outcomes.csv"
    with open(outcomes_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pitch_id", "got_deal"])
        for pid in sorted(parsed):
            w.writerow([pid, int(parsed[pid][0])])

    outcome_rows = [
        ("training_rows", 895, len(parsed), len(parsed) == 895, "seasons 1-10"),
        ("got_deal_0", "not fixed", no_deals, no_deals >= 0, "observed training count"),
        ("got_deal_1", "not fixed", deals, deals >= 0, "observed training count"),
        ("got_deal_missing", 0, missing_got, missing_got == 0, "training only"),
        ("got_deal_values", "0 and 1", ",".join(str(int(v)) for v in got_values),
         set(got_values).issubset({0.0, 1.0}), "observed training values"),
        ("deal_amount_present_when_got_deal_1", deals, amount_when_deal,
         amount_when_deal == deals, "training consistency check"),
        ("deal_amount_present_when_got_deal_0", 0, amount_when_no_deal,
         amount_when_no_deal == 0, "training consistency check"),
        ("outcome_source_sha256", "n/a", sha256(WORK_COPY), True, str(WORK_COPY)),
        ("outcome_extraction_scope", "training pitch_ids only", "training pitch_ids only", True,
         "script stores Got Deal only for training rows; no test outcome is selected, "
         "joined, summarised or scored"),
    ]
    outcome_path = RESULTS / "table_training_outcome_check.csv"
    write_check_table(outcome_rows, outcome_path)

    print(f"wrote {outcomes_path}  sha256: {sha256(outcomes_path)}")
    print(f"wrote {split_path}")
    print(f"wrote {outcome_path}")


if __name__ == "__main__":
    main()
