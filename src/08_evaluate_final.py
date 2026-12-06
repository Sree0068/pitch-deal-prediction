"""Final four-method evaluation on the frozen 270 test pitches (seasons 13-15).

Reads saved predictions only; no model is refitted and no Gemini call is made.

Methods
  1. AI panel: arithmetic mean of the saved growth, value and commercial-fit
     probabilities, classified at p >= 0.50.
  2. Neutral AI judge: saved p_neutral, classified at p >= 0.50.
  3. Logistic regression: saved p_logistic and saved predicted_logistic.
  4. Majority baseline: saved p_majority and saved predicted_majority.

The actual `Got Deal` outcome is joined by `pitch_id` only, after every
prediction source has been checked against the frozen 270 test pitch_ids.

Writes
  data/derived/final_test_scoring.csv
  results/table_final_evaluation_checks.csv
  results/table_final_test_outcome_summary.csv
  results/table_final_method_scores.csv
  results/table_final_confusion_matrices.csv
  results/table_final_calibration.csv
  results/table_final_calibration_summary.csv
  results/table_final_bootstrap.csv
  results/table_final_brier_crosscheck.csv
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
FROZEN = DERIVED / "frozen"
RESULTS = ROOT / "results"

RAW = ROOT / "data" / "raw" / "Shark_Tank_prediction_inputs_with_season.csv"
MAP = DERIVED / "map_s1_15.csv"
EXPORT = DERIVED / "export_s1_15_for_judges.csv"
PREDICTIONS = DERIVED / "predictions.csv"
LOGISTIC = DERIVED / "baseline_logistic_test.csv"
MAJORITY = DERIVED / "baseline_majority_test.csv"
TRAIN_OUTCOMES = DERIVED / "training_outcomes.csv"
WORK_COPY = (
    Path.home()
    / "Desktop"
    / "AI Assignment"
    / "Shark_Tank_US_dataset_with_pitch_id.csv"
)
FREEZE = FROZEN / "freeze.json"
BASELINE_FREEZE = FROZEN / "baselines.json"

THRESHOLD = 0.50
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261202
N_BINS = 10


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ids(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def fmt(value, digits=12):
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def write_csv(path: Path, header, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def add_check(checks, check, expected, observed, passed, note=""):
    checks.append((check, expected, observed, bool(passed), note))


def gate(checks, stage) -> None:
    failed = [c for c in checks if not c[3]]
    if failed:
        write_csv(
            RESULTS / "table_final_evaluation_checks.csv",
            ["check", "expected", "observed", "passed", "note"],
            checks,
        )
        print(f"\nGATE FAILED at {stage}: {len(failed)} check(s)")
        for c in failed:
            print("  FAILED:", c)
        raise SystemExit(1)
    print(f"gate {stage}: {len(checks)} checks passed")


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def brier_loop(y: np.ndarray, p: np.ndarray) -> float:
    total = 0.0
    for yi, pi in zip(y, p):
        total += (float(pi) - float(yi)) ** 2
    return total / len(y)


def bin_index(p: np.ndarray) -> np.ndarray:
    idx = np.floor(np.asarray(p, dtype=float) * N_BINS).astype(int)
    return np.clip(idx, 0, N_BINS - 1)


def confusion_counts(y: np.ndarray, pred: np.ndarray):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, fp, tn, fn


def safe_div(num, den):
    return float(num) / float(den) if den else None


def classification_metrics(y: np.ndarray, pred: np.ndarray):
    tp, fp, tn, fn = confusion_counts(y, pred)
    n = len(y)
    accuracy = (tp + tn) / n if n else None
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    if recall is None or specificity is None:
        balanced_accuracy = None
    else:
        balanced_accuracy = (recall + specificity) / 2.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "predicted_deal_rate": (tp + fp) / n if n else None,
    }


def calibration_rows(y: np.ndarray, p: np.ndarray):
    idx = bin_index(p)
    rows = []
    for b in range(N_BINS):
        mask = idx == b
        n_k = int(mask.sum())
        low = b / N_BINS
        high = (b + 1) / N_BINS
        if n_k:
            rows.append((low, high, n_k, float(p[mask].mean()), float(y[mask].mean())))
        else:
            rows.append((low, high, 0, None, None))
    return rows


def brier_decomposition(y: np.ndarray, p: np.ndarray):
    n = len(y)
    base = float(y.mean())
    idx = bin_index(p)
    reliability = 0.0
    resolution = 0.0
    for b in range(N_BINS):
        mask = idx == b
        n_k = int(mask.sum())
        if not n_k:
            continue
        mean_p = float(p[mask].mean())
        obs = float(y[mask].mean())
        reliability += (n_k / n) * (mean_p - obs) ** 2
        resolution += (n_k / n) * (obs - base) ** 2
    uncertainty = base * (1.0 - base)
    return reliability, resolution, uncertainty, reliability - resolution + uncertainty


def calibration_slope(y: np.ndarray, p: np.ndarray):
    """Logistic recalibration: y ~ intercept + slope * logit(p)."""
    p = np.asarray(p, dtype=float)
    if float(np.ptp(p)) == 0.0:
        return None, None, "not estimable: constant probability"
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    x = np.log(p_clip / (1.0 - p_clip))
    try:
        X = sm.add_constant(x, has_constant="add")
        result = sm.Logit(y, X).fit(disp=0)
        if not np.isfinite(result.params).all():
            return None, None, "not estimable: non-finite parameters"
        return float(result.params[0]), float(result.params[1]), "logistic recalibration fit (not a prediction model)"
    except Exception as exc:  # singular / separation
        return None, None, f"not estimable: {type(exc).__name__}"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    checks = []

    # ------------------------------------------------------------ freeze records
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    baseline_freeze = json.loads(BASELINE_FREEZE.read_text(encoding="utf-8"))

    add_check(checks, "freeze_status", "frozen-before-predictions",
              freeze.get("status"), freeze.get("status") == "frozen-before-predictions")
    add_check(checks, "freeze_model", "gemini-3.5-flash-lite",
              freeze.get("model"), freeze.get("model") == "gemini-3.5-flash-lite")
    add_check(checks, "freeze_threshold", 0.50,
              freeze.get("decision_threshold"), float(freeze.get("decision_threshold")) == THRESHOLD)

    add_check(checks, "baseline_freeze_status", "frozen-before-test-scoring",
              baseline_freeze.get("status"),
              baseline_freeze.get("status") == "frozen-before-test-scoring")
    add_check(checks, "baseline_freeze_threshold", 0.50,
              baseline_freeze.get("threshold"),
              float(baseline_freeze.get("threshold")) == THRESHOLD)
    add_check(checks, "baseline_freeze_test_ids_count", 270,
              baseline_freeze["split"].get("test_ids_count"),
              baseline_freeze["split"].get("test_ids_count") == 270)

    frozen_hashes = {
        "prompts.json": FROZEN / "prompts.json",
        "settings.json": FROZEN / "settings.json",
        "source_csv": RAW,
        "export_csv": EXPORT,
        "map_csv": MAP,
    }
    for name, expected in freeze["hashes"].items():
        path = frozen_hashes[name]
        observed = sha256(path)
        add_check(checks, f"freeze_hash_{name}", expected, observed,
                  observed == expected, str(path))

    for name, meta in baseline_freeze["source_files"].items():
        path = Path(meta["path"])
        observed = sha256(path)
        add_check(checks, f"baseline_source_hash_{name}", meta["sha256"], observed,
                  observed == meta["sha256"], str(path))

    for name, meta in baseline_freeze["outputs"].items():
        path = Path(meta["path"])
        observed_hash = sha256(path)
        n_rows = sum(1 for _ in path.open("r", encoding="utf-8-sig")) - 1
        add_check(checks, f"baseline_output_hash_{name}", meta["sha256"],
                  observed_hash, observed_hash == meta["sha256"], str(path))
        add_check(checks, f"baseline_output_rows_{name}", meta["n_rows"], n_rows,
                  n_rows == meta["n_rows"], str(path))

    # --------------------------------------------------------------- frozen split
    mapping = pd.read_csv(MAP, dtype={"pitch_id": str}, encoding="utf-8-sig")
    test_ids = set(mapping.loc[mapping["split"] == "test", "pitch_id"])
    observed_test_sha = sha256_ids(test_ids)
    add_check(checks, "map_rows", 1361, len(mapping), len(mapping) == 1361)
    add_check(checks, "test_id_count", 270, len(test_ids), len(test_ids) == 270)
    add_check(checks, "test_ids_sha256", baseline_freeze["split"]["test_ids_sha256"],
              observed_test_sha, observed_test_sha == baseline_freeze["split"]["test_ids_sha256"],
              "sorted test pitch_id list")
    add_check(checks, "map_hash_matches_prompt_freeze",
              freeze["hashes"].get("map_csv"), sha256(MAP),
              sha256(MAP) == freeze["hashes"].get("map_csv"))

    # --------------------------------------------------------- prediction sources
    preds = pd.read_csv(PREDICTIONS, dtype={"pitch_id": str}, encoding="utf-8-sig")
    print(f"predictions.csv rows: {len(preds)}")
    test_preds = preds[preds["split"] == "test"].copy()
    print(f"drop non-test prediction rows: -{len(preds) - len(test_preds)}  remaining: {len(test_preds)}"
          "  reason: scoring split is seasons 13-15 (split=test)")

    add_check(checks, "predictions_total_rows", 1361, len(preds), len(preds) == 1361)
    add_check(checks, "predictions_test_rows", 270, len(test_preds), len(test_preds) == 270)
    add_check(checks, "predictions_test_unique_ids", 270, test_preds["pitch_id"].nunique(),
              test_preds["pitch_id"].nunique() == 270 and test_preds["pitch_id"].is_unique)
    add_check(checks, "predictions_test_ids_match_frozen", 270,
              len(set(test_preds["pitch_id"]) & test_ids),
              set(test_preds["pitch_id"]) == test_ids, "0 missing, 0 extra")

    split_check = test_preds.merge(
        mapping[["pitch_id", "split"]], on="pitch_id", how="left",
        suffixes=("_pred", "_map"), validate="one_to_one",
    )
    split_mismatches = int((split_check["split_pred"] != split_check["split_map"]).sum())
    add_check(checks, "predictions_split_matches_map", 0, split_mismatches,
              split_mismatches == 0, "test rows")

    logistic = pd.read_csv(LOGISTIC, dtype={"pitch_id": str}, encoding="utf-8-sig")
    majority = pd.read_csv(MAJORITY, dtype={"pitch_id": str}, encoding="utf-8-sig")
    print(f"baseline_logistic_test.csv rows: {len(logistic)}")
    print(f"baseline_majority_test.csv rows: {len(majority)}")

    for name, frame in [("logistic", logistic), ("majority", majority)]:
        add_check(checks, f"{name}_rows", 270, len(frame), len(frame) == 270)
        add_check(checks, f"{name}_unique_ids", 270, frame["pitch_id"].nunique(),
                  frame["pitch_id"].nunique() == 270 and frame["pitch_id"].is_unique)
        add_check(checks, f"{name}_ids_match_frozen", 270,
                  len(set(frame["pitch_id"]) & test_ids), set(frame["pitch_id"]) == test_ids,
                  "0 missing, 0 extra")

    add_check(checks, "all_prediction_sources_cover_same_ids", 270,
              len(set(test_preds["pitch_id"]) & set(logistic["pitch_id"]) & set(majority["pitch_id"])),
              set(test_preds["pitch_id"]) == set(logistic["pitch_id"]) == set(majority["pitch_id"]),
              "predictions vs logistic vs majority")

    # ----------------------------------------------------- prediction sanity checks
    pred_cols = ["p_growth", "p_value", "p_commercial_fit", "p_deal", "p_neutral"]
    in_range = bool(((test_preds[pred_cols] >= 0) & (test_preds[pred_cols] <= 1)).all().all())
    add_check(checks, "saved_probabilities_in_range", "0 <= p <= 1", in_range, in_range,
              "predictions.csv test rows")

    test_preds["p_panel"] = (
        test_preds["p_growth"] + test_preds["p_value"] + test_preds["p_commercial_fit"]
    ) / 3.0
    panel_diff = float(np.max(np.abs(test_preds["p_panel"] - test_preds["p_deal"])))
    add_check(checks, "panel_mean_matches_saved_p_deal", "max_abs_diff < 1e-4",
              f"{panel_diff:.3e}", panel_diff < 1e-4,
              "saved p_deal is rounded to 4 dp")

    test_preds["class_panel"] = (test_preds["p_panel"] >= THRESHOLD).astype(int)
    test_preds["class_neutral"] = (test_preds["p_neutral"] >= THRESHOLD).astype(int)
    panel_class_mismatch = int((test_preds["class_panel"] != test_preds["predicted_deal"]).sum())
    neutral_class_mismatch = int((test_preds["class_neutral"] != test_preds["neutral_deal"]).sum())
    add_check(checks, "panel_class_follows_0.50", 0, panel_class_mismatch,
              panel_class_mismatch == 0, "recomputed panel vs saved predicted_deal")
    add_check(checks, "neutral_class_follows_0.50", 0, neutral_class_mismatch,
              neutral_class_mismatch == 0, "saved p_neutral vs saved neutral_deal")

    logistic_class_mismatch = int(
        (logistic["predicted_logistic"] != (logistic["p_logistic"] >= THRESHOLD).astype(int)).sum()
    )
    add_check(checks, "logistic_saved_class_follows_0.50", 0, logistic_class_mismatch,
              logistic_class_mismatch == 0, "saved class and saved probability")
    add_check(checks, "majority_probability_constant", 1, majority["p_majority"].nunique(),
              majority["p_majority"].nunique() == 1, "saved p_majority")
    add_check(checks, "majority_class_all_1", [1],
              [int(v) for v in sorted(majority["predicted_majority"].unique())],
              set(majority["predicted_majority"].unique()).issubset({1}),
              "training-set majority class")

    # ------------------------------------------------------------- assemble frame
    df = test_preds[
        [
            "pitch_id", "p_growth", "p_value", "p_commercial_fit",
            "p_panel", "p_deal", "p_neutral", "predicted_deal",
            "neutral_deal", "class_panel", "class_neutral", "model",
        ]
    ].copy()
    df = df.merge(
        logistic[["pitch_id", "p_logistic", "predicted_logistic"]],
        on="pitch_id", how="inner", validate="one_to_one",
    )
    df = df.merge(
        majority[["pitch_id", "p_majority", "predicted_majority"]],
        on="pitch_id", how="inner", validate="one_to_one",
    )
    df = df.merge(
        mapping[["pitch_id", "season"]], on="pitch_id", how="left", validate="one_to_one"
    )
    print(f"rows after joining prediction sources: {len(df)}  "
          f"dropped: {270 - len(df)}  reason: inner join on pitch_id")
    add_check(checks, "joined_prediction_rows", 270, len(df), len(df) == 270)
    add_check(checks, "joined_prediction_unique_ids", 270, df["pitch_id"].nunique(),
              df["pitch_id"].nunique() == 270 and df["pitch_id"].is_unique)
    add_check(checks, "model_column_uniform", "gemini-3.5-flash-lite",
              sorted(df["model"].unique().tolist()),
              set(df["model"].unique()) == {"gemini-3.5-flash-lite"})

    # --------------------------------------------------------------- actual outcome
    outcome = pd.read_csv(
        WORK_COPY,
        dtype={"pitch_id": str},
        usecols=["pitch_id", "Season Number", "Episode Number", "Got Deal"],
        encoding="utf-8-sig",
    )
    print(f"outcome source rows: {len(outcome)}")
    out_test = outcome[outcome["pitch_id"].isin(test_ids)].copy()
    print(f"drop non-test outcome rows: -{len(outcome) - len(out_test)}  remaining: {len(out_test)}"
          "  reason: join only the frozen test pitch_ids")

    add_check(checks, "outcome_test_rows", 270, len(out_test), len(out_test) == 270)
    add_check(checks, "outcome_test_unique_ids", 270, out_test["pitch_id"].nunique(),
              out_test["pitch_id"].nunique() == 270 and out_test["pitch_id"].is_unique)
    add_check(checks, "outcome_test_ids_match_frozen", 270,
              len(set(out_test["pitch_id"]) & test_ids), set(out_test["pitch_id"]) == test_ids,
              "0 missing, 0 extra")

    out_test["actual_deal"] = pd.to_numeric(out_test["Got Deal"], errors="coerce")
    missing_outcome = int(out_test["actual_deal"].isna().sum())
    valid_values = set(out_test["actual_deal"].dropna().unique().tolist())
    add_check(checks, "outcome_missing_values", 0, missing_outcome, missing_outcome == 0,
              "Got Deal on test rows")
    add_check(checks, "outcome_binary_values", "0 and 1", sorted(valid_values),
              valid_values.issubset({0.0, 1.0}), "Got Deal on test rows")
    add_check(checks, "outcome_episode_missing", 0,
              int(out_test[["Season Number", "Episode Number"]].isna().any(axis=1).sum()),
              not out_test[["Season Number", "Episode Number"]].isna().any(axis=1).any(),
              "season and episode identify the bootstrap cluster")

    season_check = out_test.merge(
        mapping[["pitch_id", "season"]], on="pitch_id", how="left", validate="one_to_one"
    )
    season_mismatches = int(
        (season_check["Season Number"].astype(float) != season_check["season"].astype(float)).sum()
    )
    add_check(checks, "outcome_season_matches_map", 0, season_mismatches,
              season_mismatches == 0, "test rows")

    out_test["episode_id"] = (
        out_test["Season Number"].astype(int).astype(str)
        + "-"
        + out_test["Episode Number"].astype(int).astype(str)
    )
    n_episodes = int(out_test["episode_id"].nunique())
    add_check(checks, "episode_cluster_count", "observed", n_episodes, n_episodes > 1,
              "Season Number + Episode Number")

    df = df.merge(
        out_test[["pitch_id", "actual_deal", "episode_id"]],
        on="pitch_id", how="inner", validate="one_to_one",
    )
    print(f"rows after outcome join: {len(df)}  dropped: {270 - len(df)}  "
          "reason: inner join on pitch_id")
    add_check(checks, "final_scoring_rows", 270, len(df), len(df) == 270)
    add_check(checks, "final_scoring_unique_ids", 270, df["pitch_id"].nunique(),
              df["pitch_id"].nunique() == 270 and df["pitch_id"].is_unique)
    add_check(checks, "final_scoring_outcome_not_missing", 0,
              int(df["actual_deal"].isna().sum()), int(df["actual_deal"].isna().sum()) == 0,
              "one valid binary outcome per test pitch")

    gate(checks, "freeze, coverage and outcome checks")

    # ---------------------------------------------------------------- score frame
    df = df.sort_values("pitch_id").reset_index(drop=True)
    df["actual_deal"] = df["actual_deal"].astype(int)

    methods = [
        ("AI panel", "p_panel", "class_panel"),
        ("Neutral AI judge", "p_neutral", "class_neutral"),
        ("Logistic regression", "p_logistic", "predicted_logistic"),
        ("Majority baseline", "p_majority", "predicted_majority"),
    ]

    y = df["actual_deal"].to_numpy(dtype=float)
    actual_deal_rate = float(y.mean())

    # Save the joined scoring frame (derived, not raw).
    scoring_out = pd.DataFrame(
        {
            "pitch_id": df["pitch_id"],
            "season": df["season"],
            "episode": df["episode_id"],
            "actual_deal": df["actual_deal"],
            "p_panel": df["p_panel"],
            "p_panel_saved": df["p_deal"],
            "p_neutral": df["p_neutral"],
            "p_logistic": df["p_logistic"],
            "p_majority": df["p_majority"],
            "class_panel": df["class_panel"],
            "class_neutral": df["class_neutral"],
            "class_logistic": df["predicted_logistic"],
            "class_majority": df["predicted_majority"],
        }
    )
    scoring_out.to_csv(DERIVED / "final_test_scoring.csv", index=False, encoding="utf-8")
    print(f"wrote {DERIVED / 'final_test_scoring.csv'}")

    # ------------------------------------------------------------------- metrics
    score_rows = []
    confusion_rows = []
    calibration_long = []
    calibration_summary = []
    brier_by_method = {}

    for method, p_col, class_col in methods:
        p = df[p_col].to_numpy(dtype=float)
        pred = df[class_col].to_numpy(dtype=int)
        b = brier(y, p)
        brier_by_method[method] = b
        m = classification_metrics(y, pred)

        undefined = []
        for name in ("precision", "recall", "balanced_accuracy"):
            if m[name] is None:
                undefined.append(name)
        undefined_text = ";".join(undefined) if undefined else "none"

        score_rows.append(
            (
                method,
                len(y),
                fmt(b),
                fmt(m["accuracy"]),
                fmt(m["precision"]),
                fmt(m["recall"]),
                fmt(m["balanced_accuracy"]),
                fmt(m["specificity"]),
                fmt(m["predicted_deal_rate"]),
                m["tp"],
                m["fp"],
                m["tn"],
                m["fn"],
                undefined_text,
            )
        )

        for actual in (0, 1):
            for predicted in (0, 1):
                count = int(((y == actual) & (pred == predicted)).sum())
                confusion_rows.append((method, actual, predicted, count))

        cal_rows = calibration_rows(y, p)
        for low, high, n_k, mean_p, obs in cal_rows:
            calibration_long.append(
                (method, fmt(low, 1), fmt(high, 1), n_k, fmt(mean_p), fmt(obs))
            )

        rel, res, unc, decomp = brier_decomposition(y, p)
        intercept, slope, slope_note = calibration_slope(y, p)
        calibration_summary.append(
            (
                method,
                fmt(float(np.mean(p))),
                fmt(actual_deal_rate),
                fmt(float(np.mean(p)) - actual_deal_rate),
                fmt(intercept),
                fmt(slope),
                fmt(rel),
                fmt(res),
                fmt(unc),
                fmt(decomp),
                fmt(b),
                fmt(decomp - b),
                slope_note + "; reliability and decomposition use 10 equal-width bins; "
                "decomposition_minus_brier is the within-bin residual",
            )
        )

    # --------------------------------------------------------------- bootstrap
    episode_ids = df["episode_id"].to_numpy()
    unique_episodes = np.array(sorted(df["episode_id"].unique()))
    episode_indices = [np.where(episode_ids == ep)[0] for ep in unique_episodes]
    p_matrix = np.column_stack(
        [df[p_col].to_numpy(dtype=float) for _, p_col, _ in methods]
    )
    method_names = [name for name, _, _ in methods]

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot_brier = np.empty((BOOTSTRAP_RESAMPLES, len(methods)), dtype=float)
    for b in range(BOOTSTRAP_RESAMPLES):
        draw = rng.integers(0, len(unique_episodes), len(unique_episodes))
        idx = np.concatenate([episode_indices[j] for j in draw])
        y_b = y[idx]
        for k in range(len(methods)):
            boot_brier[b, k] = brier(y_b, p_matrix[idx, k])

    panel_idx = method_names.index("AI panel")
    observed_brier = {name: brier_by_method[name] for name in method_names}
    bootstrap_rows = []
    # Primary supplementary comparator first, then the other two.
    for comparator in ("Logistic regression", "Neutral AI judge", "Majority baseline"):
        comp_idx = method_names.index(comparator)
        differences = boot_brier[:, panel_idx] - boot_brier[:, comp_idx]
        ci_low, ci_high = np.percentile(differences, [2.5, 97.5])
        observed_diff = observed_brier["AI panel"] - observed_brier[comparator]
        includes_zero = bool(ci_low <= 0.0 <= ci_high)
        if includes_zero:
            interpretation = "inconclusive: 95% CI includes 0"
        elif ci_high < 0:
            interpretation = "favors panel"
        else:
            interpretation = "favors comparator"
        bootstrap_rows.append(
            (
                comparator,
                fmt(observed_brier["AI panel"]),
                fmt(observed_brier[comparator]),
                fmt(observed_diff),
                fmt(float(ci_low)),
                fmt(float(ci_high)),
                includes_zero,
                interpretation,
                fmt(float(np.mean(differences))),
                fmt(float(np.std(differences, ddof=1))),
                BOOTSTRAP_RESAMPLES,
                BOOTSTRAP_SEED,
                len(unique_episodes),
                len(df),
            )
        )

    # ------------------------------------------------------- Brier cross-checks
    out_y = out_test[["pitch_id", "actual_deal"]].copy()

    def source_brier(path: Path, p_col: str) -> float:
        src = pd.read_csv(path, dtype={"pitch_id": str}, encoding="utf-8-sig")
        merged = src.merge(out_y, on="pitch_id", how="inner", validate="one_to_one")
        return brier(
            merged["actual_deal"].to_numpy(dtype=float),
            merged[p_col].to_numpy(dtype=float),
        )

    crosscheck_rows = []
    for method, p_col, _ in methods:
        p = df[p_col].to_numpy(dtype=float)
        primary = brier(y, p)
        loop = brier_loop(y, p)

        if method == "AI panel":
            source = source_brier(PREDICTIONS, "p_deal")
            source_note = "source recompute uses saved p_deal (4 dp); primary uses mean of saved component probabilities"
        elif method == "Neutral AI judge":
            source = source_brier(PREDICTIONS, "p_neutral")
            source_note = "source recompute uses saved p_neutral"
        elif method == "Logistic regression":
            source = source_brier(LOGISTIC, "p_logistic")
            source_note = "source recompute uses saved p_logistic"
        else:
            source = source_brier(MAJORITY, "p_majority")
            source_note = "source recompute uses saved p_majority"

        max_diff = max(abs(primary - loop), abs(primary - source))
        crosscheck_rows.append(
            (method, fmt(primary), fmt(loop), fmt(source), f"{max_diff:.3e}", source_note)
        )

    # ------------------------------------------------------------ checks & tables
    add_check(checks, "actual_deal_rate_in_range", "0 < rate < 1",
              f"{actual_deal_rate:.12f}", 0.0 < actual_deal_rate < 1.0,
              "test outcome rate")
    add_check(checks, "bootstrap_ci_ordered", "ci_low <= ci_high", "see table",
              all(float(r[4]) <= float(r[5]) for r in bootstrap_rows),
              "panel-minus-comparator Brier difference")
    add_check(checks, "bootstrap_observed_diff_matches_table", 0,
              max(abs(float(r[3]) - (observed_brier["AI panel"] - observed_brier[r[0]]))
                  for r in bootstrap_rows),
              max(abs(float(r[3]) - (observed_brier["AI panel"] - observed_brier[r[0]]))
                  for r in bootstrap_rows) < 1e-12,
              "observed difference")
    row_loop_diffs = [abs(float(r[1]) - float(r[2])) for r in crosscheck_rows]
    source_diffs = [abs(float(r[1]) - float(r[3])) for r in crosscheck_rows]
    add_check(checks, "brier_crosscheck_row_loop_max_abs_diff", "< 1e-12",
              f"{max(row_loop_diffs):.3e}", max(row_loop_diffs) < 1e-12,
              "independent row-wise calculation vs primary")
    add_check(checks, "brier_crosscheck_source_max_abs_diff", "< 1e-4",
              f"{max(source_diffs):.3e}", max(source_diffs) < 1e-4,
              "source-file recompute; panel uses saved p_deal rounded to 4 dp")
    add_check(checks, "all_metrics_defined_except_flagged", "see method table",
              "; ".join(r[13] for r in score_rows), True,
              "undefined metrics are written explicitly")

    write_csv(
        RESULTS / "table_final_evaluation_checks.csv",
        ["check", "expected", "observed", "passed", "note"],
        checks,
    )
    write_csv(
        RESULTS / "table_final_test_outcome_summary.csv",
        ["metric", "value", "note"],
        [
            ("n_test_pitches", len(df), "frozen test split, seasons 13-15"),
            ("deals", int(y.sum()), "Got Deal = 1"),
            ("no_deals", int((1 - y).sum()), "Got Deal = 0"),
            ("actual_deal_rate", fmt(actual_deal_rate), "deals / n_test_pitches"),
            ("n_episodes", n_episodes, "Season Number + Episode Number"),
            ("season_13_pitches", int((df["season"] == 13).sum()), "season 13"),
            ("season_14_pitches", int((df["season"] == 14).sum()), "season 14"),
            ("season_15_pitches", int((df["season"] == 15).sum()), "season 15"),
            ("positive_class", "deal (1)", "precision, recall and balanced accuracy"),
            ("predictions_csv_sha256", sha256(PREDICTIONS), str(PREDICTIONS)),
            ("logistic_test_csv_sha256", sha256(LOGISTIC), str(LOGISTIC)),
            ("majority_test_csv_sha256", sha256(MAJORITY), str(MAJORITY)),
            ("test_ids_sha256", sha256_ids(test_ids), "sorted frozen test pitch_id list"),
            ("outcome_source_sha256", sha256(WORK_COPY), str(WORK_COPY)),
        ],
    )
    write_csv(
        RESULTS / "table_final_method_scores.csv",
        [
            "method", "n", "brier_score", "accuracy", "precision", "recall",
            "balanced_accuracy", "specificity", "predicted_deal_rate",
            "tp", "fp", "tn", "fn", "undefined_metrics",
        ],
        score_rows,
    )
    write_csv(
        RESULTS / "table_final_confusion_matrices.csv",
        ["method", "actual_class", "predicted_class", "count"],
        confusion_rows,
    )
    write_csv(
        RESULTS / "table_final_calibration.csv",
        ["method", "bin_low", "bin_high", "n", "mean_predicted", "observed_deal_rate"],
        calibration_long,
    )
    write_csv(
        RESULTS / "table_final_calibration_summary.csv",
        [
            "method", "mean_predicted", "observed_deal_rate",
            "calibration_in_the_large", "calibration_intercept", "calibration_slope",
            "brier_reliability", "brier_resolution", "brier_uncertainty",
            "brier_decomposition", "brier_score", "decomposition_minus_brier", "note",
        ],
        calibration_summary,
    )
    write_csv(
        RESULTS / "table_final_bootstrap.csv",
        [
            "comparator", "observed_brier_panel", "observed_brier_comparator",
            "observed_difference_panel_minus_comparator", "ci_low_95", "ci_high_95",
            "includes_zero", "interpretation", "bootstrap_mean_difference",
            "bootstrap_sd_difference", "n_resamples", "seed", "n_episodes", "n_pitches",
        ],
        bootstrap_rows,
    )
    write_csv(
        RESULTS / "table_final_brier_crosscheck.csv",
        [
            "method", "primary_brier", "row_loop_brier", "source_recompute_brier",
            "max_abs_difference", "note",
        ],
        crosscheck_rows,
    )

    # ------------------------------------------------------------------- report
    print("\nmethod scores:")
    print((RESULTS / "table_final_method_scores.csv").read_text(encoding="utf-8"))
    print("bootstrap:")
    print((RESULTS / "table_final_bootstrap.csv").read_text(encoding="utf-8"))
    print("calibration summary:")
    print((RESULTS / "table_final_calibration_summary.csv").read_text(encoding="utf-8"))
    print("brier cross-check:")
    print((RESULTS / "table_final_brier_crosscheck.csv").read_text(encoding="utf-8"))

    failed = [c for c in checks if not c[3]]
    print(f"\nchecks passed: {len(checks) - len(failed)} / {len(checks)}")
    if failed:
        for c in failed:
            print("FAILED:", c)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
