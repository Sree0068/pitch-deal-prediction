"""Repeat final four-method scoring on the 270 frozen test pitches.

Reads data/derived/final_test_scoring_repeat.csv (built in Step 2). No model is
refitted, no outcome is re-joined and no Gemini call is made. The external
outcome CSV is not read for scoring; if it is absent, its recorded SHA-256 is
taken from data/derived/frozen/baselines.json so the provenance row is kept.

Methods
  1. AI panel: mean of the saved growth, value and commercial-fit probabilities,
     classified at p >= 0.50.
  2. Neutral AI judge: saved p_neutral, classified at p >= 0.50.
  3. Logistic regression: saved p_logistic and saved predicted_logistic;
     the saved class is scored directly.
  4. Majority baseline: saved p_majority and saved predicted_majority;
     the saved class is scored directly; no threshold applied.

Writes (all new; the 3 Dec tables are not touched)
  results/table_final_evaluation_checks_repeat.csv
  results/table_final_test_outcome_summary_repeat.csv
  results/table_final_method_scores_repeat.csv
  results/table_final_confusion_matrices_repeat.csv
  results/table_final_calibration_repeat.csv
  results/table_final_calibration_summary_repeat.csv
  results/table_final_brier_crosscheck_repeat.csv

The paired episode-level bootstrap is deliberately deferred to Step 4; this
script does not resample and writes no bootstrap table.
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

FRAME = DERIVED / "final_test_scoring_repeat.csv"
PREDICTIONS = DERIVED / "predictions.csv"
LOGISTIC = DERIVED / "baseline_logistic_test.csv"
MAJORITY = DERIVED / "baseline_majority_test.csv"
WORK_COPY = (
    Path.home() / "Desktop" / "AI Assignment" / "Shark_Tank_US_dataset_with_pitch_id.csv"
)

THRESHOLD = 0.50
N_BINS = 10
EXPECTED_N = 270
EXPECTED_EPISODES = 68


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
    print(f"{'PASS' if passed else 'FAIL'}  {check}")


def gate(checks, stage) -> None:
    failed = [c for c in checks if not c[3]]
    if failed:
        write_csv(
            RESULTS / "table_final_evaluation_checks_repeat.csv",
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
    except Exception as exc:
        return None, None, f"not estimable: {type(exc).__name__}"


def max_abs_diff(a: pd.Series, b: pd.Series) -> float:
    return float(np.max(np.abs(a.to_numpy(dtype=float) - b.to_numpy(dtype=float))))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    checks = []

    # ------------------------------------------------------------- read frame
    df = pd.read_csv(FRAME, dtype={"pitch_id": str}, encoding="utf-8-sig")
    print(f"scoring frame rows: {len(df)}  path: {FRAME}")

    required = [
        "pitch_id", "p_growth", "p_value", "p_commercial_fit", "p_deal", "p_neutral",
        "predicted_deal", "neutral_deal", "p_logistic", "predicted_logistic",
        "p_majority", "predicted_majority", "Got Deal", "Season Number",
        "Episode Number",
    ]
    missing_cols = [c for c in required if c not in df.columns]
    add_check(checks, "required_columns_present", "none missing", missing_cols,
              not missing_cols, "columns needed for scoring")
    add_check(checks, "frame_rows", EXPECTED_N, len(df), len(df) == EXPECTED_N,
              "final_test_scoring_repeat.csv")
    add_check(checks, "frame_unique_pitch_ids", EXPECTED_N, df["pitch_id"].nunique(),
              df["pitch_id"].nunique() == EXPECTED_N and df["pitch_id"].is_unique)

    prob_cols = [
        "p_growth", "p_value", "p_commercial_fit", "p_deal", "p_neutral",
        "p_logistic", "p_majority",
    ]
    in_range = bool(((df[prob_cols] >= 0) & (df[prob_cols] <= 1)).all().all())
    add_check(checks, "probabilities_in_range", "0 <= p <= 1", in_range, in_range)

    df["actual_deal"] = pd.to_numeric(df["Got Deal"], errors="coerce")
    add_check(checks, "outcome_missing", 0, int(df["actual_deal"].isna().sum()),
              df["actual_deal"].notna().all(), "one outcome per pitch")
    outcome_values = sorted(df["actual_deal"].dropna().unique().tolist())
    add_check(checks, "outcome_binary", "0 and 1", outcome_values,
              set(outcome_values).issubset({0.0, 1.0}))

    missing_episodes = int(df[["Season Number", "Episode Number"]].isna().any(axis=1).sum())
    add_check(checks, "episode_missing", 0, missing_episodes, missing_episodes == 0,
              "bootstrap cluster identifier, checked here for Step 4")
    n_episodes = int(
        df[["Season Number", "Episode Number"]].drop_duplicates().shape[0]
    )
    add_check(checks, "episode_cluster_count", EXPECTED_EPISODES, n_episodes,
              n_episodes == EXPECTED_EPISODES,
              "Season Number + Episode Number; resampling deferred to Step 4")
    season_values = sorted(df["Season Number"].astype(int).unique().tolist())
    add_check(checks, "season_values", [13, 14, 15], season_values,
              season_values == [13, 14, 15])

    # ------------------------------------------- panel and neutral classification
    df["p_panel"] = (
        df["p_growth"] + df["p_value"] + df["p_commercial_fit"]
    ) / 3.0
    panel_diff = float(np.max(np.abs(df["p_panel"] - df["p_deal"])))
    add_check(checks, "panel_mean_matches_saved_p_deal", "< 1e-4",
              f"{panel_diff:.3e}", panel_diff < 1e-4,
              "saved p_deal is rounded to 4 dp")

    df["class_panel"] = (df["p_panel"] >= THRESHOLD).astype(int)
    df["class_neutral"] = (df["p_neutral"] >= THRESHOLD).astype(int)
    panel_mismatch = int((df["class_panel"] != df["predicted_deal"].astype(int)).sum())
    neutral_mismatch = int((df["class_neutral"] != df["neutral_deal"].astype(int)).sum())
    add_check(checks, "panel_class_follows_ge_0.50", 0, panel_mismatch,
              panel_mismatch == 0, "recomputed panel vs saved predicted_deal")
    add_check(checks, "neutral_class_follows_ge_0.50", 0, neutral_mismatch,
              neutral_mismatch == 0, "recomputed neutral vs saved neutral_deal")

    # Saved classes are the scored classes for the two baselines.
    df["class_logistic"] = df["predicted_logistic"].astype(int)
    df["class_majority"] = df["predicted_majority"].astype(int)
    logistic_consistency = int(
        (df["class_logistic"] != (df["p_logistic"] >= THRESHOLD).astype(int)).sum()
    )
    add_check(checks, "logistic_saved_class_matches_probability", 0,
              logistic_consistency, logistic_consistency == 0,
              "consistency only; scoring uses saved predicted_logistic")
    majority_values = sorted(df["class_majority"].unique().tolist())
    add_check(checks, "majority_saved_class_all_1", [1], majority_values,
              majority_values == [1], "consistency only; scoring uses saved class")

    # ------------------------------------------------- source probability match
    pred_src = pd.read_csv(PREDICTIONS, dtype={"pitch_id": str})
    pred_test = pred_src[pred_src["split"] == "test"]
    log_src = pd.read_csv(LOGISTIC, dtype={"pitch_id": str})
    maj_src = pd.read_csv(MAJORITY, dtype={"pitch_id": str})

    src = df[["pitch_id"]].merge(
        pred_test[["pitch_id", "p_growth", "p_value", "p_commercial_fit", "p_neutral", "p_deal"]],
        on="pitch_id", how="left", validate="one_to_one",
    ).merge(
        log_src[["pitch_id", "p_logistic"]], on="pitch_id", how="left",
        validate="one_to_one",
    ).merge(
        maj_src[["pitch_id", "p_majority"]], on="pitch_id", how="left",
        validate="one_to_one",
    )
    for col in ["p_growth", "p_value", "p_commercial_fit", "p_neutral", "p_deal",
                "p_logistic", "p_majority"]:
        diff = max_abs_diff(df[col], src[col])
        add_check(checks, f"source_probability_match_{col}", "< 1e-12",
                  f"{diff:.3e}", diff < 1e-12, "saved source file vs scoring frame")

    gate(checks, "scoring-frame validation")

    # ------------------------------------------------------------------- score
    df = df.sort_values("pitch_id").reset_index(drop=True)
    df["actual_deal"] = df["actual_deal"].astype(int)
    y = df["actual_deal"].to_numpy(dtype=float)
    actual_deal_rate = float(y.mean())

    methods = [
        ("AI panel", "p_panel", "class_panel"),
        ("Neutral AI judge", "p_neutral", "class_neutral"),
        ("Logistic regression", "p_logistic", "class_logistic"),
        ("Majority baseline", "p_majority", "class_majority"),
    ]

    score_rows = []
    confusion_rows = []
    calibration_long = []
    calibration_summary = []

    for method, p_col, class_col in methods:
        p = df[p_col].to_numpy(dtype=float)
        pred = df[class_col].to_numpy(dtype=int)
        b = brier(y, p)
        m = classification_metrics(y, pred)

        undefined = [name for name in ("precision", "recall", "balanced_accuracy")
                     if m[name] is None]
        score_rows.append((
            method, len(y), fmt(b), fmt(m["accuracy"]), fmt(m["precision"]),
            fmt(m["recall"]), fmt(m["balanced_accuracy"]), fmt(m["specificity"]),
            fmt(m["predicted_deal_rate"]), m["tp"], m["fp"], m["tn"], m["fn"],
            ";".join(undefined) if undefined else "none",
        ))

        for actual in (0, 1):
            for predicted in (0, 1):
                count = int(((y == actual) & (pred == predicted)).sum())
                confusion_rows.append((method, actual, predicted, count))

        for low, high, n_k, mean_p, obs in calibration_rows(y, p):
            calibration_long.append(
                (method, fmt(low, 1), fmt(high, 1), n_k, fmt(mean_p), fmt(obs))
            )

        rel, res, unc, decomp = brier_decomposition(y, p)
        intercept, slope, slope_note = calibration_slope(y, p)
        note = (slope_note + "; reliability and decomposition use 10 equal-width bins; "
                "decomposition_minus_brier is the within-bin residual")
        if method == "AI panel":
            note += ("; probability is the recomputed mean of p_growth, p_value and "
                     "p_commercial_fit, used for Brier and calibration")
        calibration_summary.append((
            method, fmt(float(np.mean(p))), fmt(actual_deal_rate),
            fmt(float(np.mean(p)) - actual_deal_rate), fmt(intercept), fmt(slope),
            fmt(rel), fmt(res), fmt(unc), fmt(decomp), fmt(b), fmt(decomp - b),
            note,
        ))

    # ------------------------------------------------------- Brier cross-checks
    out_y = df[["pitch_id", "actual_deal"]].copy()

    def source_brier(path: Path, p_col: str) -> float:
        src_file = pd.read_csv(path, dtype={"pitch_id": str}, encoding="utf-8-sig")
        merged = src_file.merge(out_y, on="pitch_id", how="inner", validate="one_to_one")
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
            source_note = ("source recompute uses saved p_deal (4 dp); primary uses "
                           "mean of saved component probabilities")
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

    # ------------------------------------------------------------ final checks
    add_check(checks, "actual_deal_rate_in_range", "0 < rate < 1",
              f"{actual_deal_rate:.12f}", 0.0 < actual_deal_rate < 1.0,
              "test outcome rate")
    row_loop_diffs = [abs(float(r[1]) - float(r[2])) for r in crosscheck_rows]
    source_diffs = [abs(float(r[1]) - float(r[3])) for r in crosscheck_rows]
    add_check(checks, "brier_crosscheck_row_loop_max_abs_diff", "< 1e-12",
              f"{max(row_loop_diffs):.3e}", max(row_loop_diffs) < 1e-12,
              "independent row-wise calculation vs primary")
    add_check(checks, "brier_crosscheck_source_max_abs_diff", "< 1e-4",
              f"{max(source_diffs):.3e}", max(source_diffs) < 1e-4,
              "source-file recompute; panel uses saved p_deal rounded to 4 dp")

    # ------------------------------------------------------------------- write
    write_csv(
        RESULTS / "table_final_evaluation_checks_repeat.csv",
        ["check", "expected", "observed", "passed", "note"], checks,
    )
    # Provenance only: the external outcome file is not needed to score.
    if WORK_COPY.exists():
        outcome_hash = sha256(WORK_COPY)
        outcome_note = str(WORK_COPY)
    else:
        baselines = json.loads((FROZEN / "baselines.json").read_text(encoding="utf-8"))
        outcome_hash = baselines["outcome"]["source_sha256"]
        outcome_note = ("recorded in data/derived/frozen/baselines.json; "
                        "external outcome file not present in this checkout")

    write_csv(
        RESULTS / "table_final_test_outcome_summary_repeat.csv",
        ["metric", "value", "note"],
        [
            ("n_test_pitches", len(df), "frozen test split, seasons 13-15"),
            ("deals", int(y.sum()), "Got Deal = 1"),
            ("no_deals", int((1 - y).sum()), "Got Deal = 0"),
            ("actual_deal_rate", fmt(actual_deal_rate), "deals / n_test_pitches"),
            ("n_episodes", n_episodes, "Season Number + Episode Number"),
            ("season_13_pitches", int((df["Season Number"] == 13).sum()), "season 13"),
            ("season_14_pitches", int((df["Season Number"] == 14).sum()), "season 14"),
            ("season_15_pitches", int((df["Season Number"] == 15).sum()), "season 15"),
            ("positive_class", "deal (1)", "precision, recall and balanced accuracy"),
            ("scoring_frame_sha256", sha256(FRAME), str(FRAME)),
            ("predictions_csv_sha256", sha256(PREDICTIONS), str(PREDICTIONS)),
            ("logistic_test_csv_sha256", sha256(LOGISTIC), str(LOGISTIC)),
            ("majority_test_csv_sha256", sha256(MAJORITY), str(MAJORITY)),
            ("test_ids_sha256", sha256_ids(df["pitch_id"]), "sorted test pitch_id list"),
            ("outcome_source_sha256", outcome_hash, outcome_note),
        ],
    )
    write_csv(
        RESULTS / "table_final_method_scores_repeat.csv",
        ["method", "n", "brier_score", "accuracy", "precision", "recall",
         "balanced_accuracy", "specificity", "predicted_deal_rate",
         "tp", "fp", "tn", "fn", "undefined_metrics"],
        score_rows,
    )
    write_csv(
        RESULTS / "table_final_confusion_matrices_repeat.csv",
        ["method", "actual_class", "predicted_class", "count"], confusion_rows,
    )
    write_csv(
        RESULTS / "table_final_calibration_repeat.csv",
        ["method", "bin_low", "bin_high", "n", "mean_predicted", "observed_deal_rate"],
        calibration_long,
    )
    write_csv(
        RESULTS / "table_final_calibration_summary_repeat.csv",
        ["method", "mean_predicted", "observed_deal_rate", "calibration_in_the_large",
         "calibration_intercept", "calibration_slope", "brier_reliability",
         "brier_resolution", "brier_uncertainty", "brier_decomposition", "brier_score",
         "decomposition_minus_brier", "note"],
        calibration_summary,
    )
    write_csv(
        RESULTS / "table_final_brier_crosscheck_repeat.csv",
        ["method", "primary_brier", "row_loop_brier", "source_recompute_brier",
         "max_abs_difference", "note"],
        crosscheck_rows,
    )

    # ------------------------------------------------------------------ report
    print("\nmethod scores:")
    print((RESULTS / "table_final_method_scores_repeat.csv").read_text(encoding="utf-8"))
    print("calibration summary:")
    print((RESULTS / "table_final_calibration_summary_repeat.csv").read_text(encoding="utf-8"))
    print("brier cross-check:")
    print((RESULTS / "table_final_brier_crosscheck_repeat.csv").read_text(encoding="utf-8"))

    failed = [c for c in checks if not c[3]]
    print(f"\nchecks passed: {len(checks) - len(failed)} / {len(checks)}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
