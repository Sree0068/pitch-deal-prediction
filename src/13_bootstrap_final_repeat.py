"""Step 4: paired episode-level bootstrap for the repeat evaluation.

Uses exactly the Step 3 probabilities from
data/derived/final_test_scoring_repeat.csv. No refit, no thresholding of the
baselines, no model calls.

Design
  - 68 distinct season-episode pairs (Season Number + Episode Number).
  - Each resample draws 68 pairs with replacement.
  - All pitches belonging to a drawn episode enter the resample.
  - The same draw is used for all four methods.
  - 2,000 resamples, seed 20261202.
  - Per resample: pitch-level mean Brier for each method; difference is
    panel Brier minus comparator Brier.

Writes
  results/table_final_bootstrap_repeat.csv
  results/table_final_bootstrap_reproducibility_repeat.csv  (non-blocking check)

The repeat table is new; results/table_final_bootstrap.csv from 3 Dec is not
touched. Input and resampling checks gate the run. The comparison with the
3 Dec table is a reproducibility check only: if the repeat passes its other
checks but differs from the original, the repeat table is still saved, both
values are reported side by side, and the mismatch is flagged for investigation.
Comparisons use the decimal precision saved in the tables.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "results"

FRAME = DERIVED / "final_test_scoring_repeat.csv"
METHOD_SCORES = RESULTS / "table_final_method_scores_repeat.csv"
ORIGINAL_BOOTSTRAP = RESULTS / "table_final_bootstrap.csv"
OUT = RESULTS / "table_final_bootstrap_repeat.csv"
REPRO_OUT = RESULTS / "table_final_bootstrap_reproducibility_repeat.csv"

N_RESAMPLES = 2000
SEED = 20261202
EXPECTED_N = 270
EXPECTED_EPISODES = 68


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def fmt(value, digits=12):
    return f"{value:.{digits}f}"


def decimals(text) -> int:
    text = str(text).strip()
    return len(text.split(".")[1]) if "." in text else 0


def matches_saved_precision(value: float, saved_text: str) -> bool:
    """Compare at the number of decimal places present in the saved table."""
    saved_text = str(saved_text).strip()
    return round(float(value), decimals(saved_text)) == float(saved_text)


def add_check(checks, name, expected, observed, passed, note=""):
    checks.append((name, expected, observed, bool(passed), note))
    print(f"{'PASS' if passed else 'FAIL'}  {name}")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    checks = []

    df = pd.read_csv(FRAME, dtype={"pitch_id": str}, encoding="utf-8-sig")
    df = df.sort_values("pitch_id").reset_index(drop=True)
    print(f"scoring frame rows: {len(df)}  path: {FRAME}")

    add_check(checks, "frame_rows", EXPECTED_N, len(df), len(df) == EXPECTED_N)
    add_check(checks, "frame_unique_pitch_ids", EXPECTED_N, df["pitch_id"].nunique(),
              df["pitch_id"].nunique() == EXPECTED_N and df["pitch_id"].is_unique)

    y = pd.to_numeric(df["Got Deal"], errors="coerce")
    add_check(checks, "outcome_missing", 0, int(y.isna().sum()), y.notna().all())
    values = sorted(y.dropna().unique().tolist())
    add_check(checks, "outcome_binary", "0 and 1", values,
              set(values).issubset({0.0, 1.0}))
    y = y.astype(int).to_numpy(dtype=float)

    missing_episode = int(df[["Season Number", "Episode Number"]].isna().any(axis=1).sum())
    add_check(checks, "episode_missing", 0, missing_episode, missing_episode == 0)

    df["episode_id"] = (
        df["Season Number"].astype(int).astype(str)
        + "-"
        + df["Episode Number"].astype(int).astype(str)
    )
    unique_episodes = np.array(sorted(df["episode_id"].unique()))
    n_episodes = len(unique_episodes)
    add_check(checks, "episode_count", EXPECTED_EPISODES, n_episodes,
              n_episodes == EXPECTED_EPISODES,
              "distinct Season Number + Episode Number pairs")

    # Step 3 probabilities, unchanged.
    p_panel = (
        df["p_growth"] + df["p_value"] + df["p_commercial_fit"]
    ).to_numpy(dtype=float) / 3.0
    probabilities = {
        "AI panel": p_panel,
        "Neutral AI judge": df["p_neutral"].to_numpy(dtype=float),
        "Logistic regression": df["p_logistic"].to_numpy(dtype=float),
        "Majority baseline": df["p_majority"].to_numpy(dtype=float),
    }

    observed = {name: brier(y, p) for name, p in probabilities.items()}

    # Confirm the observed Brier values equal the Step 3 score table at the
    # precision saved there (12 decimal places).
    scores = pd.read_csv(METHOD_SCORES, dtype=str)
    for method, value in observed.items():
        row = scores.loc[scores["method"] == method, "brier_score"]
        saved_text = str(row.iloc[0])
        add_check(checks, f"observed_brier_matches_step3_{method}",
                  f"equal at {decimals(saved_text)} dp",
                  f"{value:.15f} vs saved {saved_text}",
                  matches_saved_precision(value, saved_text),
                  "Step 3 method-score table")

    # Episode indices and paired resampling.
    episode_ids = df["episode_id"].to_numpy()
    episode_indices = [np.where(episode_ids == ep)[0] for ep in unique_episodes]
    method_names = list(probabilities)
    p_matrix = np.column_stack([probabilities[name] for name in method_names])

    rng = np.random.default_rng(SEED)
    boot_brier = np.empty((N_RESAMPLES, len(method_names)), dtype=float)
    draw_sizes = np.empty(N_RESAMPLES, dtype=int)
    for b in range(N_RESAMPLES):
        draw = rng.integers(0, n_episodes, n_episodes)
        draw_sizes[b] = len(draw)
        idx = np.concatenate([episode_indices[j] for j in draw])
        y_b = y[idx]
        for k, _ in enumerate(method_names):
            boot_brier[b, k] = brier(y_b, p_matrix[idx, k])

    add_check(checks, "episode_draws_per_resample", EXPECTED_EPISODES,
              sorted(set(draw_sizes.tolist())),
              bool((draw_sizes == EXPECTED_EPISODES).all()),
              "68 pairs drawn with replacement in every resample")

    panel_idx = method_names.index("AI panel")
    comparators = ["Logistic regression", "Neutral AI judge", "Majority baseline"]
    rows = []
    for comparator in comparators:
        comp_idx = method_names.index(comparator)
        differences = boot_brier[:, panel_idx] - boot_brier[:, comp_idx]
        ci_low, ci_high = np.percentile(differences, [2.5, 97.5])
        observed_diff = observed["AI panel"] - observed[comparator]
        includes_zero = bool(ci_low <= 0.0 <= ci_high)
        if includes_zero:
            interpretation = "inconclusive: 95% CI includes 0"
        elif ci_high < 0:
            interpretation = "favors panel"
        else:
            interpretation = "favors comparator"

        rows.append((
            comparator,
            fmt(observed["AI panel"]),
            fmt(observed[comparator]),
            fmt(observed_diff),
            fmt(float(ci_low)),
            fmt(float(ci_high)),
            includes_zero,
            interpretation,
            fmt(float(np.mean(differences))),
            fmt(float(np.std(differences, ddof=1))),
            N_RESAMPLES,
            SEED,
            n_episodes,
            len(df),
        ))

        add_check(checks, f"ci_ordered_{comparator}", "ci_low <= ci_high",
                  f"{ci_low:.12f} <= {ci_high:.12f}", ci_low <= ci_high)

    failed = [c for c in checks if not c[3]]
    if failed:
        print(f"\nGATE FAILED: {len(failed)} check(s); no table written")
        for c in failed:
            print("  FAILED:", c)
        raise SystemExit(1)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "comparator", "observed_brier_panel", "observed_brier_comparator",
            "observed_difference_panel_minus_comparator", "ci_low_95", "ci_high_95",
            "includes_zero", "interpretation", "bootstrap_mean_difference",
            "bootstrap_sd_difference", "n_resamples", "seed", "n_episodes", "n_pitches",
        ])
        w.writerows(rows)

    print(f"\nwrote {OUT}  rows={len(rows)}")
    print((OUT).read_text(encoding="utf-8"))
    print(f"blocking checks passed: {len(checks)} / {len(checks)}")

    # ------------------------------------- reproducibility vs 3 Dec (non-blocking)
    if ORIGINAL_BOOTSTRAP.exists():
        original = pd.read_csv(ORIGINAL_BOOTSTRAP, dtype=str)
        quantities = [
            ("observed_difference", 3, "observed_difference_panel_minus_comparator"),
            ("ci_low_95", 4, "ci_low_95"),
            ("ci_high_95", 5, "ci_high_95"),
        ]
        repro_rows = []
        mismatches = 0
        for row in rows:
            comparator = row[0]
            old = original.loc[original["comparator"] == comparator]
            if old.empty:
                repro_rows.append((comparator, "row_present", "yes", "no", 0, False))
                mismatches += 1
                continue
            old = old.iloc[0]
            for label, idx, col in quantities:
                repeat_text = str(row[idx])
                saved_text = str(old[col])
                ok = matches_saved_precision(float(repeat_text), saved_text)
                if not ok:
                    mismatches += 1
                repro_rows.append((comparator, label, repeat_text, saved_text,
                                   decimals(saved_text), ok))

        with open(REPRO_OUT, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["comparator", "quantity", "repeat_value",
                        "original_3dec_value", "saved_decimals", "match"])
            w.writerows(repro_rows)

        print("\nreproducibility check vs 3 Dec table")
        print("comparator,quantity,repeat,3 Dec,match")
        for r in repro_rows:
            print(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[5]}")
        print(f"wrote {REPRO_OUT}")
        if mismatches:
            print(f"\nREPRODUCIBILITY MISMATCH: {mismatches} of {len(repro_rows)} "
                  "values differ from the 3 Dec table; repeat table saved; "
                  "flag for investigation")
        else:
            print("\nreproducibility OK: all values match the 3 Dec table at "
                  "saved precision")
    else:
        print("\n3 Dec bootstrap table not found; reproducibility comparison skipped")


if __name__ == "__main__":
    main()
