"""Verify the frozen baselines and their test-output coverage.

Checks, without reading test outcomes:
  * both output files have exactly the 270 frozen test pitch_ids;
  * the two output files cover exactly the same ID set;
  * the majority probability equals the training deal rate and every
    majority classification is the training majority class;
  * logistic probabilities recomputed from the frozen coefficients and
    training-fitted preprocessing match the saved file;
  * saved classifications follow the 0.50 rule;
  * output and source hashes match data/derived/frozen/baselines.json.

Writes:
  results/table_baseline_test_coverage.csv
  results/table_baseline_verification.csv
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Shark_Tank_prediction_inputs_with_season.csv"
MAP = ROOT / "data" / "derived" / "map_s1_15.csv"
TRAIN_OUTCOMES = ROOT / "data" / "derived" / "training_outcomes.csv"
FREEZE = ROOT / "data" / "derived" / "frozen" / "baselines.json"
LOGISTIC = ROOT / "data" / "derived" / "baseline_logistic_test.csv"
MAJORITY = ROOT / "data" / "derived" / "baseline_majority_test.csv"
RESULTS = ROOT / "results"

THRESHOLD = 0.50


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ids(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def main() -> None:
    mapping = pd.read_csv(MAP, dtype={"pitch_id": str}, encoding="utf-8-sig")
    test_ids = set(mapping.loc[mapping["split"] == "test", "pitch_id"])
    assert len(test_ids) == 270

    log = pd.read_csv(LOGISTIC, dtype={"pitch_id": str}, encoding="utf-8-sig")
    maj = pd.read_csv(MAJORITY, dtype={"pitch_id": str}, encoding="utf-8-sig")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))

    checks = []

    def add(check, expected, observed, passed, note=""):
        checks.append((check, expected, observed, bool(passed), note))

    # ---------------------------------------------------------- coverage checks
    add("logistic_rows", 270, len(log), len(log) == 270, "one row per test pitch")
    add("majority_rows", 270, len(maj), len(maj) == 270, "one row per test pitch")
    add("logistic_unique_pitch_ids", 270, log["pitch_id"].nunique(),
        log["pitch_id"].nunique() == 270 and log["pitch_id"].is_unique)
    add("majority_unique_pitch_ids", 270, maj["pitch_id"].nunique(),
        maj["pitch_id"].nunique() == 270 and maj["pitch_id"].is_unique)
    add("logistic_ids_match_frozen_test_set", 270, len(set(log["pitch_id"]) & test_ids),
        set(log["pitch_id"]) == test_ids, "compare with map_s1_15.csv split=test")
    add("majority_ids_match_frozen_test_set", 270, len(set(maj["pitch_id"]) & test_ids),
        set(maj["pitch_id"]) == test_ids, "compare with map_s1_15.csv split=test")
    add("outputs_cover_same_ids", 270, len(set(log["pitch_id"]) & set(maj["pitch_id"])),
        set(log["pitch_id"]) == set(maj["pitch_id"]), "logistic vs majority")
    add("test_ids_sha256_matches_freeze", freeze["split"]["test_ids_sha256"],
        sha256_ids(test_ids), sha256_ids(test_ids) == freeze["split"]["test_ids_sha256"],
        "sorted test pitch_id list")

    add("logistic_probabilities_in_range", "0 <= p <= 1",
        f"{log['p_logistic'].min():.12f} .. {log['p_logistic'].max():.12f}",
        bool(((log["p_logistic"] >= 0) & (log["p_logistic"] <= 1)).all()))
    add("logistic_classifications_binary", "0 or 1",
        sorted(log["predicted_logistic"].unique().tolist()),
        set(log["predicted_logistic"].unique()).issubset({0, 1}))
    add("majority_classifications_binary", "0 or 1",
        sorted(maj["predicted_majority"].unique().tolist()),
        set(maj["predicted_majority"].unique()).issubset({0, 1}))

    # ------------------------------------------------------ majority recomputation
    train = pd.read_csv(TRAIN_OUTCOMES, dtype={"pitch_id": str}, encoding="utf-8-sig")
    deal_rate = float(train["got_deal"].mean())
    majority_class = int(train["got_deal"].value_counts().idxmax())
    max_maj_diff = float(np.max(np.abs(maj["p_majority"].to_numpy(dtype=float) - deal_rate)))

    add("training_deal_rate", f"{deal_rate:.15f}", f"{deal_rate:.15f}", True,
        "recomputed from training_outcomes.csv")
    add("majority_probability_matches_training_deal_rate", f"{deal_rate:.15f}",
        f"{maj['p_majority'].min():.15f} .. {maj['p_majority'].max():.15f}",
        max_maj_diff < 1e-12, f"max_abs_diff={max_maj_diff:.3e}")
    add("majority_class_matches_training_majority", majority_class,
        sorted(maj["predicted_majority"].unique().tolist()),
        (maj["predicted_majority"] == majority_class).all(), "all test pitches")

    # ------------------------------------------------- logistic recomputation check
    features = pd.read_csv(RAW, dtype={"pitch_id": str}, encoding="utf-8-sig")
    features["ask_num"] = pd.to_numeric(features["Original Ask Amount"], errors="coerce")
    features["equity_num"] = pd.to_numeric(features["Original Offered Equity"], errors="coerce")
    features["industry_clean"] = features["Industry"].astype("string").str.strip()
    test = mapping[mapping["split"] == "test"].merge(
        features[["pitch_id", "ask_num", "equity_num", "industry_clean"]],
        on="pitch_id", how="left", validate="one_to_one",
    ).set_index("pitch_id")

    prep = freeze["preprocessing"]
    terms = freeze["coefficients"]["terms"]
    coefs = np.asarray(freeze["coefficients"]["values"], dtype=float)

    def build_design(frame: pd.DataFrame) -> pd.DataFrame:
        design = pd.DataFrame(index=frame.index)
        for term in terms:
            if term == "const":
                design[term] = 1.0
            elif term == "ask_z":
                design[term] = (frame["ask_num"] - prep["ask_mean"]) / prep["ask_sd"]
            elif term == "equity_z":
                design[term] = (frame["equity_num"] - prep["equity_mean"]) / prep["equity_sd"]
            elif term.startswith("ind_"):
                category = term[len("ind_"):]
                design[term] = (frame["industry_clean"] == category).astype(float)
            else:
                raise SystemExit(f"unknown coefficient term: {term}")
        return design

    X = build_design(test)
    eta = X[terms].to_numpy(dtype=float) @ coefs
    p_recomputed = 1.0 / (1.0 + np.exp(-eta))

    log_indexed = log.set_index("pitch_id")
    p_saved = log_indexed.loc[X.index, "p_logistic"].to_numpy(dtype=float)
    max_log_diff = float(np.max(np.abs(p_saved - p_recomputed)))

    add("logistic_probabilities_recompute_from_freeze", "max_abs_diff < 1e-12",
        f"{max_log_diff:.3e}", max_log_diff < 1e-12,
        "independent design matrix from frozen training statistics and coefficients")

    # Second estimation method: refit the same specification by binomial GLM/IRLS.
    train_frame = mapping[mapping["split"] == "train"].merge(
        features[["pitch_id", "ask_num", "equity_num", "industry_clean"]],
        on="pitch_id", how="left", validate="one_to_one",
    ).set_index("pitch_id")
    train_frame = train_frame.join(train.set_index("pitch_id")[["got_deal"]], how="left")
    assert train_frame["got_deal"].notna().all()
    X_train = build_design(train_frame)
    glm = sm.GLM(
        train_frame["got_deal"].astype(float), X_train, family=sm.families.Binomial()
    ).fit()
    p_glm = np.asarray(glm.predict(X), dtype=float)
    max_glm_diff = float(np.max(np.abs(p_glm - p_saved)))

    add("logistic_probabilities_match_independent_glm_refit", "max_abs_diff < 1e-10",
        f"{max_glm_diff:.3e}", max_glm_diff < 1e-10,
        "binomial GLM/IRLS refit on training data; compared with saved test probabilities")
    add("logistic_classifications_follow_0.50", "p >= 0.50 -> 1",
        int((log["predicted_logistic"] == (log["p_logistic"] >= THRESHOLD).astype(int)).sum()),
        bool((log["predicted_logistic"] == (log["p_logistic"] >= THRESHOLD).astype(int)).all()),
        "270 rows")

    # ------------------------------------------------------------- freeze hashes
    for name, meta in freeze["outputs"].items():
        current = sha256(Path(meta["path"]))
        add(f"freeze_output_hash_{name}", meta["sha256"], current,
            current == meta["sha256"], meta["path"])
    for name, meta in freeze["source_files"].items():
        current = sha256(Path(meta["path"]))
        add(f"freeze_source_hash_{name}", meta["sha256"], current,
            current == meta["sha256"], meta["path"])

    # ---------------------------------------------------------------- write files
    RESULTS.mkdir(parents=True, exist_ok=True)
    coverage_rows = []
    for baseline, path, p_col, pred_col, threshold_note in [
        ("logistic_regression", LOGISTIC, "p_logistic", "predicted_logistic",
         "0.50"),
        ("majority_class", MAJORITY, "p_majority", "predicted_majority",
         "not applied"),
    ]:
        df = pd.read_csv(path, dtype={"pitch_id": str}, encoding="utf-8-sig")
        coverage_rows.append(
            (
                baseline,
                len(df),
                df["pitch_id"].nunique(),
                set(df["pitch_id"]) == test_ids,
                set(df["pitch_id"]) == set(log["pitch_id"]) == set(maj["pitch_id"]),
                f"{df[p_col].min():.12f}",
                f"{df[p_col].max():.12f}",
                int(df[pred_col].sum()),
                f"{df[pred_col].mean():.12f}",
                threshold_note,
            )
        )

    coverage_path = RESULTS / "table_baseline_test_coverage.csv"
    with open(coverage_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "baseline",
                "n_rows",
                "n_unique_pitch_ids",
                "ids_match_frozen_test_set",
                "same_ids_as_other_baseline",
                "p_min",
                "p_max",
                "predicted_deal_count",
                "predicted_deal_rate",
                "threshold",
            ]
        )
        w.writerows(coverage_rows)

    verification_path = RESULTS / "table_baseline_verification.csv"
    with open(verification_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["check", "expected", "observed", "passed", "note"])
        w.writerows(checks)

    failed = [c for c in checks if not c[3]]
    print("coverage:")
    print(coverage_path.read_text(encoding="utf-8"))
    print("verification:")
    print(verification_path.read_text(encoding="utf-8"))
    print(f"checks passed: {len(checks) - len(failed)} / {len(checks)}")
    if failed:
        for c in failed:
            print("FAILED:", c)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
