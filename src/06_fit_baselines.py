"""Fit and freeze the logistic-regression and majority-class baselines.

Training split: seasons 1-10 (895 eligible pitch_ids).
Validation split: seasons 11-12 (196) - not used, because the agreed
specification calls for a single standard logistic regression, not tuning.
Test split: seasons 13-15 (270) - predictions are written here.

Inputs: Original Ask Amount, Original Offered Equity, Industry only.
Outcome: Got Deal, training rows only.

Writes:
  data/derived/baseline_logistic_test.csv
  data/derived/baseline_majority_test.csv
  data/derived/frozen/baselines.json
  results/table_baseline_training_summary.csv
  results/table_baseline_preprocessing.csv
  results/table_baseline_model_settings.csv
  results/table_baseline_coefficients.csv

No test outcome is read, joined, inspected or scored.
"""

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Shark_Tank_prediction_inputs_with_season.csv"
MAP = ROOT / "data" / "derived" / "map_s1_15.csv"
TRAIN_OUTCOMES = ROOT / "data" / "derived" / "training_outcomes.csv"
WORK_COPY = (
    Path.home() / "Desktop" / "AI Assignment"
    / "Shark_Tank_US_dataset_with_pitch_id.csv"
)
DERIVED = ROOT / "data" / "derived"
FROZEN = DERIVED / "frozen"
RESULTS = ROOT / "results"

ASK = "Original Ask Amount"
EQUITY = "Original Offered Equity"
INDUSTRY = "Industry"
THRESHOLD = 0.50


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ids(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def write_csv(path: Path, header, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    # ------------------------------------------------------------------ inputs
    features = pd.read_csv(RAW, dtype={"pitch_id": str}, encoding="utf-8-sig")
    mapping = pd.read_csv(MAP, dtype={"pitch_id": str}, encoding="utf-8-sig")
    assert features["pitch_id"].nunique() == len(features) == 1485
    assert mapping["pitch_id"].nunique() == len(mapping) == 1361

    features["ask_num"] = pd.to_numeric(features[ASK], errors="coerce")
    features["equity_num"] = pd.to_numeric(features[EQUITY], errors="coerce")
    features["industry_clean"] = features[INDUSTRY].astype("string").str.strip()
    keep = ["pitch_id", "ask_num", "equity_num", "industry_clean"]
    data = mapping.merge(features[keep], on="pitch_id", how="left", validate="one_to_one")

    assert len(data) == 1361
    assert data[["ask_num", "equity_num", "industry_clean"]].notna().all().all()
    assert (data["ask_num"] > 0).all() and (data["equity_num"] > 0).all()

    train = data[data["split"] == "train"].copy()
    validation = data[data["split"] == "validation"].copy()
    test = data[data["split"] == "test"].copy()
    assert (len(train), len(validation), len(test)) == (895, 196, 270)

    outcomes = pd.read_csv(TRAIN_OUTCOMES, dtype={"pitch_id": str}, encoding="utf-8-sig")
    assert len(outcomes) == 895
    assert outcomes["pitch_id"].is_unique
    train = train.merge(outcomes, on="pitch_id", how="left", validate="one_to_one")
    assert len(train) == 895 and train["got_deal"].notna().all()
    assert set(train["got_deal"].unique()).issubset({0, 1})

    y = train["got_deal"].astype(float)
    n_train = len(train)
    n_deals = int(y.sum())
    n_no_deals = n_train - n_deals
    deal_rate = n_deals / n_train
    majority_class = int(y.value_counts().idxmax())
    assert majority_class == 1 and deal_rate > 0.5

    print(f"training rows: {n_train}  deals: {n_deals}  no_deals: {n_no_deals}")
    print(f"training deal rate: {deal_rate:.12f}  majority class: {majority_class}")

    # ------------------------------------------------ preprocessing (training only)
    ask_mean = float(train["ask_num"].mean())
    ask_sd = float(train["ask_num"].std(ddof=0))
    equity_mean = float(train["equity_num"].mean())
    equity_sd = float(train["equity_num"].std(ddof=0))
    assert ask_sd > 0 and equity_sd > 0

    categories = sorted(train["industry_clean"].unique().tolist())
    reference = categories[0]
    dummy_categories = categories[1:]

    unseen_validation = sorted(set(validation["industry_clean"]) - set(categories))
    unseen_test = sorted(set(test["industry_clean"]) - set(categories))
    print(f"industry reference: {reference}  categories: {len(categories)}")
    print(f"unseen industries: validation={unseen_validation} test={unseen_test}")

    def design_matrix(frame: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=frame.index)
        X["const"] = 1.0
        X["ask_z"] = (frame["ask_num"] - ask_mean) / ask_sd
        X["equity_z"] = (frame["equity_num"] - equity_mean) / equity_sd
        for category in dummy_categories:
            X[f"ind_{category}"] = (frame["industry_clean"] == category).astype(float)
        return X

    X_train = design_matrix(train)
    X_test = design_matrix(test)
    assert list(X_train.columns) == list(X_test.columns)

    # ------------------------------------------------ single standard logistic model
    logit = sm.Logit(y, X_train)
    result = logit.fit(method="newton", maxiter=200, tol=1e-8, disp=0)

    converged = bool(result.mle_retvals.get("converged", False))
    iterations = int(result.mle_retvals.get("iterations", -1))
    assert converged, result.mle_retvals
    assert np.isfinite(result.params).all()

    print(
        f"logit converged: {converged}  iterations: {iterations}"
        f"  log-likelihood: {result.llf:.12f}"
    )

    # ------------------------------------------------------------ test predictions
    p_logistic = np.asarray(result.predict(X_test), dtype=float)
    assert p_logistic.shape == (len(test),)
    assert np.isfinite(p_logistic).all()
    assert ((p_logistic >= 0.0) & (p_logistic <= 1.0)).all()
    predicted_logistic = (p_logistic >= THRESHOLD).astype(int)

    p_majority = np.full(len(test), deal_rate, dtype=float)
    predicted_majority = np.full(len(test), majority_class, dtype=int)

    logistic_out = pd.DataFrame(
        {
            "pitch_id": test["pitch_id"].to_numpy(),
            "p_logistic": p_logistic,
            "predicted_logistic": predicted_logistic,
        }
    ).sort_values("pitch_id").reset_index(drop=True)
    majority_out = pd.DataFrame(
        {
            "pitch_id": test["pitch_id"].to_numpy(),
            "p_majority": p_majority,
            "predicted_majority": predicted_majority,
        }
    ).sort_values("pitch_id").reset_index(drop=True)

    assert len(logistic_out) == len(majority_out) == 270
    assert logistic_out["pitch_id"].is_unique and majority_out["pitch_id"].is_unique
    assert set(logistic_out["pitch_id"]) == set(majority_out["pitch_id"]) == set(test["pitch_id"])

    DERIVED.mkdir(parents=True, exist_ok=True)
    FROZEN.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    logistic_path = DERIVED / "baseline_logistic_test.csv"
    majority_path = DERIVED / "baseline_majority_test.csv"
    logistic_out.to_csv(logistic_path, index=False, encoding="utf-8", float_format="%.15f")
    majority_out.to_csv(majority_path, index=False, encoding="utf-8", float_format="%.15f")

    # ---------------------------------------------------------------- result tables
    write_csv(
        RESULTS / "table_baseline_training_summary.csv",
        ["metric", "value", "note"],
        [
            ("n_training", n_train, "seasons 1-10, eligible pitch_ids"),
            ("deals", n_deals, "got_deal = 1"),
            ("no_deals", n_no_deals, "got_deal = 0"),
            ("deal_rate", f"{deal_rate:.12f}", "deals / n_training"),
            ("majority_class", majority_class, "most frequent training outcome"),
            ("majority_probability", f"{deal_rate:.12f}", "constant probability for every test pitch"),
            ("logistic_threshold", "0.50", "predicted deal when p >= 0.50"),
            ("majority_threshold", "not applied", "majority class used directly"),
        ],
    )

    write_csv(
        RESULTS / "table_baseline_preprocessing.csv",
        ["item", "value", "fitted_on", "note"],
        [
            ("ask_mean", f"{ask_mean:.12f}", "training only", "mean of Original Ask Amount"),
            ("ask_sd", f"{ask_sd:.12f}", "training only", "population SD (ddof=0)"),
            ("equity_mean", f"{equity_mean:.12f}", "training only", "mean of Original Offered Equity"),
            ("equity_sd", f"{equity_sd:.12f}", "training only", "population SD (ddof=0)"),
            ("numeric_transform", "z-score", "training only", "(x - training mean) / training SD"),
            ("industry_encoding", "one-hot, drop reference", "training only", "dummy for each non-reference category"),
            ("industry_reference", reference, "training only", "alphabetically first training category"),
            ("industry_categories", len(categories), "training only", "; ".join(categories)),
            ("unseen_industry_rule", "all dummies 0 (reference)", "predefined", "applies to unseen validation/test categories"),
            ("unseen_validation_count", len(unseen_validation), "validation", "; ".join(unseen_validation) or "none"),
            ("unseen_test_count", len(unseen_test), "test", "; ".join(unseen_test) or "none"),
        ],
    )

    write_csv(
        RESULTS / "table_baseline_model_settings.csv",
        ["setting", "value", "note"],
        [
            ("software", f"statsmodels {sm.__version__}", "Python logistic regression"),
            ("model", "Logit", "unpenalized maximum likelihood"),
            ("penalty", "none", "standard logistic regression"),
            ("intercept", "yes", "constant added"),
            ("method", "newton", "statsmodels optimizer"),
            ("maxiter", "200", "explicit"),
            ("tol", "1e-8", "explicit"),
            ("converged", str(converged), "from mle_retvals"),
            ("iterations", iterations, "from mle_retvals"),
            ("nobs", int(result.nobs), "training rows"),
            ("df_model", int(result.df_model), "parameters excluding intercept"),
            ("df_resid", int(result.df_resid), "residual degrees of freedom"),
            ("log_likelihood", f"{result.llf:.12f}", "training log-likelihood"),
            ("tuning", "none", "validation split not used; single specified model"),
            ("threshold", "0.50", "logistic classification rule"),
        ],
    )

    ci = result.conf_int()
    coefficient_rows = []
    for term in result.params.index:
        coefficient_rows.append(
            (
                term,
                f"{float(result.params[term]):.12f}",
                f"{float(result.bse[term]):.12f}",
                f"{float(result.tvalues[term]):.12f}",
                f"{float(result.pvalues[term]):.12f}",
                f"{float(ci.loc[term, 0]):.12f}",
                f"{float(ci.loc[term, 1]):.12f}",
            )
        )
    write_csv(
        RESULTS / "table_baseline_coefficients.csv",
        ["term", "coef", "std_err", "z", "p_value", "ci_low", "ci_high"],
        coefficient_rows,
    )

    # ------------------------------------------------------------------- freeze
    freeze = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "frozen-before-test-scoring",
        "split": {
            "definition": {
                "train": "seasons 1-10",
                "validation": "seasons 11-12",
                "test": "seasons 13-15",
                "out_of_scope": "seasons 16-17",
            },
            "counts": {"train": len(train), "validation": len(validation), "test": len(test)},
            "test_ids_count": len(test),
            "test_ids_sha256": sha256_ids(test["pitch_id"]),
            "split_check_table": "results/table_baseline_split_check.csv",
            "test_ids_verified_against": "data/derived/map_s1_15.csv",
            "test_ids_verified": True,
        },
        "inputs": [ASK, EQUITY, INDUSTRY],
        "excluded_from_inputs": [
            "Season Number (split only)",
            "pitch_id (matching only)",
            "Got Deal and all post-decision fields",
        ],
        "outcome": {
            "column": "Got Deal",
            "source": str(WORK_COPY),
            "source_sha256": sha256(WORK_COPY),
            "training_rows_only_csv": "data/derived/training_outcomes.csv",
            "training_rows_only_sha256": sha256(TRAIN_OUTCOMES),
            "coding_observed": "training values are 0 and 1 only; no missing",
            "coding_check_table": "results/table_training_outcome_check.csv",
        },
        "training_summary": {
            "n": n_train,
            "deals": n_deals,
            "no_deals": n_no_deals,
            "deal_rate": deal_rate,
            "majority_class": majority_class,
        },
        "preprocessing": {
            "ask_mean": ask_mean,
            "ask_sd": ask_sd,
            "equity_mean": equity_mean,
            "equity_sd": equity_sd,
            "numeric_transform": "(x - training mean) / training SD; SD uses ddof=0",
            "industry_categories": categories,
            "industry_reference": reference,
            "industry_dummy_categories": dummy_categories,
            "unseen_industry_rule": "all dummies 0 (reference category)",
            "unseen_validation": unseen_validation,
            "unseen_test": unseen_test,
        },
        "model": {
            "software": f"statsmodels {sm.__version__}",
            "model": "Logit",
            "penalty": "none",
            "intercept": True,
            "method": "newton",
            "maxiter": 200,
            "tol": 1e-8,
            "converged": converged,
            "iterations": iterations,
            "nobs": int(result.nobs),
            "df_model": int(result.df_model),
            "df_resid": int(result.df_resid),
            "log_likelihood": float(result.llf),
            "tuning": "none",
            "validation_used_for_tuning": False,
        },
        "threshold": THRESHOLD,
        "majority_rule": {
            "probability": deal_rate,
            "classification": majority_class,
            "threshold_applied": False,
        },
        "coefficients": {
            "terms": list(result.params.index),
            "values": [float(v) for v in result.params.to_numpy()],
        },
        "source_files": {
            "prediction_input": {"path": str(RAW), "sha256": sha256(RAW)},
            "frozen_split_map": {"path": str(MAP), "sha256": sha256(MAP)},
            "training_outcomes": {"path": str(TRAIN_OUTCOMES), "sha256": sha256(TRAIN_OUTCOMES)},
            "outcome_working_copy": {"path": str(WORK_COPY), "sha256": sha256(WORK_COPY)},
        },
        "outputs": {
            "logistic": {
                "path": str(logistic_path),
                "sha256": sha256(logistic_path),
                "n_rows": len(logistic_out),
            },
            "majority": {
                "path": str(majority_path),
                "sha256": sha256(majority_path),
                "n_rows": len(majority_out),
            },
        },
        "notes": [
            "Predictions were saved before any test outcome was joined.",
            "No test outcome was selected, joined, inspected, summarised or scored.",
            "Validation split was not used because no tuning was specified.",
            "Gemini judge calls were skipped.",
        ],
    }
    freeze_path = FROZEN / "baselines.json"
    freeze_path.write_text(json.dumps(freeze, indent=2), encoding="utf-8")

    print(f"test rows: {len(test)}  unique test ids: {test['pitch_id'].nunique()}")
    print(f"logistic p range: {p_logistic.min():.12f} .. {p_logistic.max():.12f}")
    print(f"logistic predicted deals: {int(predicted_logistic.sum())} / {len(test)}")
    print(f"majority predicted deals: {int(predicted_majority.sum())} / {len(test)}")
    print(f"wrote {logistic_path}  sha256: {sha256(logistic_path)}")
    print(f"wrote {majority_path}  sha256: {sha256(majority_path)}")
    print(f"wrote {freeze_path}  sha256: {sha256(freeze_path)}")
    print("wrote results/table_baseline_training_summary.csv")
    print("wrote results/table_baseline_preprocessing.csv")
    print("wrote results/table_baseline_model_settings.csv")
    print("wrote results/table_baseline_coefficients.csv")


if __name__ == "__main__":
    main()
