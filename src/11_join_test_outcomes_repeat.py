"""Join frozen test predictions to test outcomes by pitch_id (repeat run).

Read-only with respect to every input. Writes:
  results/table_outcome_join_checks_repeat.csv
  data/derived/final_test_scoring_repeat.csv   (only if all checks pass)

No scoring is computed in this script.
"""

import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\Sree\my-analysis")
MAP = ROOT / "data/derived/map_s1_15.csv"
PRED = ROOT / "data/derived/predictions.csv"
LOGISTIC = ROOT / "data/derived/baseline_logistic_test.csv"
MAJORITY = ROOT / "data/derived/baseline_majority_test.csv"
OUTCOME = Path(r"C:\Users\Sree\Desktop\AI Assignment\Shark_Tank_US_dataset_with_pitch_id.csv")
OLD_SCORING = ROOT / "data/derived/final_test_scoring.csv"
NEW_SCORING = ROOT / "data/derived/final_test_scoring_repeat.csv"
CHECKS_OUT = ROOT / "results/table_outcome_join_checks_repeat.csv"

EXPECTED_TEST_N = 270
EXPECTED_EPISODES = 68


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


checks = []


def add(name, expected, observed, passed, detail=""):
    checks.append({
        "check": name,
        "expected": expected,
        "observed": observed,
        "passed": bool(passed),
        "detail": detail,
    })
    print(f"{'PASS' if passed else 'FAIL'}  {name}: expected={expected!r} "
          f"observed={observed!r}  {detail}")


print("== stage counts ==")
old_scoring_hash_before = sha256_file(OLD_SCORING) if OLD_SCORING.exists() else None
print(f"existing 3 Dec scoring frame hash (before): {old_scoring_hash_before}")

mapping = pd.read_csv(MAP, dtype=str)
print(f"map rows: {len(mapping)}")
test_map = mapping[mapping["split"] == "test"].copy()
frozen_ids = set(test_map["pitch_id"])
print(f"map rows kept: {len(test_map)}  reason: split == test (frozen test split)")

pred = pd.read_csv(PRED, dtype={"pitch_id": str})
print(f"predictions rows: {len(pred)}")
test_pred = pred[pred["split"] == "test"].copy()
print(f"predictions rows kept: {len(test_pred)}  reason: split == test")

logistic = pd.read_csv(LOGISTIC, dtype={"pitch_id": str})
print(f"logistic rows: {len(logistic)}")
majority = pd.read_csv(MAJORITY, dtype={"pitch_id": str})
print(f"majority rows: {len(majority)}")

outcome = pd.read_csv(
    OUTCOME,
    usecols=["pitch_id", "Got Deal", "Season Number", "Episode Number"],
    dtype={"pitch_id": str},
)
print(f"outcome source rows: {len(outcome)}")
out_test = outcome[outcome["pitch_id"].isin(frozen_ids)].copy()
print(f"outcome rows kept: {len(out_test)}  reason: pitch_id in frozen 270 test IDs")
print(f"outcome rows dropped: {len(outcome) - len(out_test)}  "
      "reason: not in frozen test split (out of scope, train or validation)")

print()
print("== checks ==")
add("map_test_rows", EXPECTED_TEST_N, len(test_map), len(test_map) == EXPECTED_TEST_N,
    "map_s1_15.csv split=test")
add("map_test_unique_pitch_ids", EXPECTED_TEST_N, test_map["pitch_id"].nunique(),
    test_map["pitch_id"].nunique() == EXPECTED_TEST_N)
add("map_test_duplicate_rows", 0, len(test_map) - test_map["pitch_id"].nunique(),
    len(test_map) == test_map["pitch_id"].nunique())

add("predictions_test_rows", EXPECTED_TEST_N, len(test_pred),
    len(test_pred) == EXPECTED_TEST_N)
add("predictions_test_unique_pitch_ids", EXPECTED_TEST_N,
    test_pred["pitch_id"].nunique(), test_pred["pitch_id"].nunique() == EXPECTED_TEST_N)
add("predictions_test_duplicate_rows", 0,
    len(test_pred) - test_pred["pitch_id"].nunique(),
    len(test_pred) == test_pred["pitch_id"].nunique())
add("predictions_test_missing_frozen_ids", 0,
    len(frozen_ids - set(test_pred["pitch_id"])),
    set(test_pred["pitch_id"]) == frozen_ids)
add("predictions_test_extra_ids", 0, len(set(test_pred["pitch_id"]) - frozen_ids),
    set(test_pred["pitch_id"]) == frozen_ids)

add("logistic_rows", EXPECTED_TEST_N, len(logistic), len(logistic) == EXPECTED_TEST_N)
add("logistic_missing_frozen_ids", 0, len(frozen_ids - set(logistic["pitch_id"])),
    set(logistic["pitch_id"]) == frozen_ids)
add("logistic_duplicate_rows", 0, len(logistic) - logistic["pitch_id"].nunique(),
    len(logistic) == logistic["pitch_id"].nunique())
add("majority_rows", EXPECTED_TEST_N, len(majority), len(majority) == EXPECTED_TEST_N)
add("majority_missing_frozen_ids", 0, len(frozen_ids - set(majority["pitch_id"])),
    set(majority["pitch_id"]) == frozen_ids)
add("majority_duplicate_rows", 0, len(majority) - majority["pitch_id"].nunique(),
    len(majority) == majority["pitch_id"].nunique())

add("outcome_source_rows", 1485, len(outcome), len(outcome) == 1485,
    "54-column working copy")
add("outcome_source_unique_pitch_ids", 1485, outcome["pitch_id"].nunique(),
    outcome["pitch_id"].nunique() == 1485)
add("outcome_source_duplicate_rows", 0, len(outcome) - outcome["pitch_id"].nunique(),
    len(outcome) == outcome["pitch_id"].nunique())
add("outcome_test_matched_ids", EXPECTED_TEST_N, len(out_test),
    set(out_test["pitch_id"]) == frozen_ids)
add("outcome_test_missing_ids", 0, len(frozen_ids - set(out_test["pitch_id"])),
    set(out_test["pitch_id"]) == frozen_ids)
add("outcome_test_duplicate_rows", 0, len(out_test) - out_test["pitch_id"].nunique(),
    len(out_test) == out_test["pitch_id"].nunique())

# Numeric conversions, with missingness retained for checking.
out_test["Got Deal"] = pd.to_numeric(out_test["Got Deal"], errors="coerce")
out_test["Season Number"] = pd.to_numeric(out_test["Season Number"], errors="coerce")
out_test["Episode Number"] = pd.to_numeric(out_test["Episode Number"], errors="coerce")

print()
print("== join ==")
frame = test_pred.merge(
    out_test, on="pitch_id", how="left", validate="one_to_one", indicator=True
)
print(f"joined rows: {len(frame)}  reason: predictions (270) left-joined to outcomes by pitch_id")
add("join_rows", EXPECTED_TEST_N, len(frame), len(frame) == EXPECTED_TEST_N)
add("join_unique_pitch_ids", EXPECTED_TEST_N, frame["pitch_id"].nunique(),
    frame["pitch_id"].nunique() == EXPECTED_TEST_N)
add("join_row_multiplication", 0, len(frame) - len(test_pred),
    len(frame) == len(test_pred))
add("join_all_matched", EXPECTED_TEST_N, int((frame["_merge"] == "both").sum()),
    (frame["_merge"] == "both").all(),
    "indicator _merge == both for every row")
frame = frame.drop(columns=["_merge"])

frame = frame.merge(logistic, on="pitch_id", how="left", validate="one_to_one")
print(f"after logistic merge: {len(frame)} rows")
frame = frame.merge(majority, on="pitch_id", how="left", validate="one_to_one")
print(f"after majority merge: {len(frame)} rows")

add("got_deal_missing", 0, int(frame["Got Deal"].isna().sum()),
    frame["Got Deal"].notna().all(), "one outcome per pitch")
add("got_deal_binary", "only 0 and 1",
    sorted(frame["Got Deal"].dropna().unique().tolist()),
    set(frame["Got Deal"].dropna().unique()) <= {0, 1},
    "values must be a subset of {0, 1}")

season_check = test_map[["pitch_id", "season"]].merge(
    out_test[["pitch_id", "Season Number"]], on="pitch_id", how="inner",
    validate="one_to_one",
)
season_check["season"] = season_check["season"].astype(int)
season_mismatches = int((season_check["season"] != season_check["Season Number"]).sum())
add("season_mismatches_vs_frozen_split", 0, season_mismatches,
    season_mismatches == 0,
    "source Season Number compared per pitch with map_s1_15.csv season")
matched_seasons = sorted(season_check["Season Number"].dropna().astype(int).unique().tolist())
add("matched_seasons", [13, 14, 15], matched_seasons, matched_seasons == [13, 14, 15])

missing_episodes = int(frame["Episode Number"].isna().sum())
add("missing_episode_numbers", 0, missing_episodes, missing_episodes == 0)

episode_df = frame[["Season Number", "Episode Number"]].dropna().drop_duplicates()
episode_df["Season Number"] = episode_df["Season Number"].astype(int)
episode_df["Episode Number"] = episode_df["Episode Number"].astype(int)
n_episodes = len(episode_df)
season_counts = (
    frame.dropna(subset=["Episode Number"])
    .groupby("Season Number")["Episode Number"]
    .nunique()
    .astype(int)
    .to_dict()
)
add("distinct_test_episodes", EXPECTED_EPISODES, n_episodes, n_episodes == EXPECTED_EPISODES,
    f"episodes per season: {season_counts}")

old_scoring_hash_after = sha256_file(OLD_SCORING) if OLD_SCORING.exists() else None
add("old_scoring_frame_unchanged", old_scoring_hash_before, old_scoring_hash_after,
    old_scoring_hash_before == old_scoring_hash_after,
    "data/derived/final_test_scoring.csv hash before vs after")

print()
checks_df = pd.DataFrame(checks, columns=["check", "expected", "observed", "passed", "detail"])
CHECKS_OUT.parent.mkdir(parents=True, exist_ok=True)
checks_df.to_csv(CHECKS_OUT, index=False)
print(f"wrote {CHECKS_OUT}  ({len(checks_df)} checks, "
      f"{int(checks_df['passed'].sum())} passed, {int((~checks_df['passed']).sum())} failed)")

failed = checks_df[~checks_df["passed"]]
if len(failed):
    print()
    print("STOPPING: failed checks, scoring frame NOT written")
    print(failed.to_string(index=False))
    sys.exit(2)

ordered = [
    "pitch_id", "split",
    "p_growth", "p_value", "p_commercial_fit", "p_deal", "p_neutral",
    "predicted_deal", "neutral_deal", "model",
    "p_logistic", "predicted_logistic", "p_majority", "predicted_majority",
    "Got Deal", "Season Number", "Episode Number",
]
frame = frame[ordered].copy()
frame["Got Deal"] = frame["Got Deal"].astype(int)
frame["Season Number"] = frame["Season Number"].astype(int)
frame["Episode Number"] = frame["Episode Number"].astype(int)

frame.to_csv(NEW_SCORING, index=False)
print(f"wrote {NEW_SCORING}  rows={len(frame)}  columns={len(frame.columns)}")
print(f"scoring frame sha256: {sha256_file(NEW_SCORING)}")
