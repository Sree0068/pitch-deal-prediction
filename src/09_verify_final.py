"""Independent second-way verification of the final evaluation headline numbers.

Reads the saved scoring frame and result tables, then:
  * recomputes the actual test deal rate from the outcome source;
  * recomputes every Brier score from the saved probabilities and outcomes;
  * recomputes the paired episode-level bootstrap with a different sampling
    call and indexing path, using the same fixed seed and resample count;
  * compares each recomputation with the reported table value.

Writes:
  results/table_final_verification.csv
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "results"

MAP = DERIVED / "map_s1_15.csv"
WORK_COPY = (
    Path.home()
    / "Desktop"
    / "AI Assignment"
    / "Shark_Tank_US_dataset_with_pitch_id.csv"
)
SCORING = DERIVED / "final_test_scoring.csv"
SCORES = RESULTS / "table_final_method_scores.csv"
BOOTSTRAP = RESULTS / "table_final_bootstrap.csv"
OUTCOME_SUMMARY = RESULTS / "table_final_test_outcome_summary.csv"

SEED = 20261202
RESAMPLES = 2000

METHODS = [
    ("AI panel", "p_panel"),
    ("Neutral AI judge", "p_neutral"),
    ("Logistic regression", "p_logistic"),
    ("Majority baseline", "p_majority"),
]

checks = []


def add(check, reported, recomputed, passed, note=""):
    if isinstance(reported, float) and isinstance(recomputed, float):
        diff = f"{abs(reported - recomputed):.3e}"
    else:
        diff = ""
    checks.append((check, reported, recomputed, diff, bool(passed), note))


def main() -> None:
    scoring = pd.read_csv(SCORING, dtype={"pitch_id": str}, encoding="utf-8-sig")
    scores = pd.read_csv(SCORES, encoding="utf-8-sig")
    boot = pd.read_csv(BOOTSTRAP, encoding="utf-8-sig")
    outcome_summary = pd.read_csv(OUTCOME_SUMMARY, encoding="utf-8-sig")

    mapping = pd.read_csv(MAP, dtype={"pitch_id": str}, encoding="utf-8-sig")
    test_ids = set(mapping.loc[mapping["split"] == "test", "pitch_id"])

    outcome = pd.read_csv(
        WORK_COPY,
        dtype={"pitch_id": str},
        usecols=["pitch_id", "Got Deal"],
        encoding="utf-8-sig",
    )
    out_test = outcome[outcome["pitch_id"].isin(test_ids)].set_index("pitch_id")
    y = out_test.loc[scoring["pitch_id"], "Got Deal"].to_numpy(dtype=float)

    add("scoring_rows", 270, len(scoring), len(scoring) == 270, "final_test_scoring.csv")
    add("outcome_source_rows_for_test", 270, len(out_test), len(out_test) == 270,
        "outcome source filtered to frozen test IDs")
    add("scoring_outcome_matches_source", 0,
        float(np.max(np.abs(y - scoring["actual_deal"].to_numpy(dtype=float)))),
        np.allclose(y, scoring["actual_deal"].to_numpy(dtype=float)),
        "actual_deal in scoring file vs outcome source")

    reported_rate = float(
        outcome_summary.loc[outcome_summary["metric"] == "actual_deal_rate", "value"].iloc[0]
    )
    recomputed_rate = float(np.mean(y))
    add("actual_deal_rate", reported_rate, recomputed_rate,
        abs(reported_rate - recomputed_rate) < 1e-12,
        "deals / 270")

    for method, col in METHODS:
        p = scoring[col].to_numpy(dtype=float)
        recomputed = float(np.mean((p - y) ** 2))
        reported = float(scores.loc[scores["method"] == method, "brier_score"].iloc[0])
        add(f"brier_{method.replace(' ', '_').lower()}", reported, recomputed,
            abs(reported - recomputed) < 1e-12, col)

    episodes = sorted(scoring["episode"].unique())
    episode_indices = {
        ep: np.where(scoring["episode"].to_numpy() == ep)[0] for ep in episodes
    }
    p_matrix = np.column_stack([scoring[col].to_numpy(dtype=float) for _, col in METHODS])

    rng = np.random.default_rng(SEED)
    boot_brier = np.empty((RESAMPLES, len(METHODS)), dtype=float)
    for b in range(RESAMPLES):
        draw = rng.choice(episodes, size=len(episodes), replace=True)
        idx = np.concatenate([episode_indices[ep] for ep in draw])
        y_b = y[idx]
        for k in range(len(METHODS)):
            boot_brier[b, k] = np.mean((p_matrix[idx, k] - y_b) ** 2)

    panel_idx = 0
    for comparator in ("Logistic regression", "Neutral AI judge", "Majority baseline"):
        comp_idx = [m for m, _ in METHODS].index(comparator)
        differences = boot_brier[:, panel_idx] - boot_brier[:, comp_idx]
        ci_low, ci_high = np.percentile(differences, [2.5, 97.5])
        row = boot.loc[boot["comparator"] == comparator].iloc[0]
        reported_low = float(row["ci_low_95"])
        reported_high = float(row["ci_high_95"])
        add(f"bootstrap_ci_low_{comparator.replace(' ', '_').lower()}",
            reported_low, float(ci_low), abs(reported_low - float(ci_low)) < 1e-12,
            f"seed={SEED}, resamples={RESAMPLES}, episodes={len(episodes)}")
        add(f"bootstrap_ci_high_{comparator.replace(' ', '_').lower()}",
            reported_high, float(ci_high), abs(reported_high - float(ci_high)) < 1e-12,
            f"seed={SEED}, resamples={RESAMPLES}, episodes={len(episodes)}")

    path = RESULTS / "table_final_verification.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["check", "reported", "recomputed", "abs_difference", "passed", "note"])
        w.writerows(checks)

    failed = [c for c in checks if not c[4]]
    print(path.read_text(encoding="utf-8"))
    print(f"checks passed: {len(checks) - len(failed)} / {len(checks)}")
    if failed:
        for c in failed:
            print("FAILED:", c)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
