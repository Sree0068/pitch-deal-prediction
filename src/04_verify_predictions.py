"""Verify predictions.csv against the map and the per-batch judge logs.

Checks: every eligible pitch once, four probabilities each, ranges, panel
mean recomputation, threshold rule, and agreement between the saved file and
the raw batch logs. Writes summary tables to results/.

No outcome file is opened.
"""

import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "results"
LOGS = RESULTS / "judge_calls" / "gemini"
JUDGES = ["growth", "value", "commercial_fit", "neutral"]
THRESHOLD = 0.50

errors = []

with open(DERIVED / "map_s1_15.csv", newline="", encoding="utf-8") as f:
    mapping = {m["pitch_id"]: m for m in csv.DictReader(f)}

with open(DERIVED / "predictions.csv", newline="", encoding="utf-8") as f:
    preds = list(csv.DictReader(f))

print(f"map rows: {len(mapping)}  prediction rows: {len(preds)}")
ids = [p["pitch_id"] for p in preds]
print(f"unique pitch_id in predictions: {len(set(ids))}")
if len(ids) != len(set(ids)):
    errors.append("duplicate pitch_id in predictions.csv")
if set(ids) != set(mapping):
    errors.append("pitch_id set differs from map")
if len(preds) != 1361:
    errors.append(f"expected 1361 rows, found {len(preds)}")

# Rebuild what the logs say, independently of predictions.csv.
from_logs = {}
for judge in JUDGES:
    acc = {}
    files = sorted((LOGS / judge).glob("*.jsonl"))
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            for key, value in rec["parsed"].items():
                if key in acc:
                    errors.append(f"duplicate key {key} in {judge} logs")
                acc[key] = value
    from_logs[judge] = acc
    print(f"{judge:16s} logged keys: {len(acc)}")

# Join logs to pitch_id and compare with the file.
key_to_pitch = {m["key"]: pid for pid, m in mapping.items()}
mismatches = 0
for p in preds:
    pid = p["pitch_id"]
    key = next(k for k, v in key_to_pitch.items() if v == pid)
    vals = [from_logs[j][key] for j in JUDGES]
    saved = [float(p[c]) for c in ("p_growth", "p_value", "p_commercial_fit", "p_neutral")]
    for a, b in zip(vals, saved):
        if abs(a - b) > 5e-5:
            mismatches += 1
            break
print(f"rows whose saved values differ from logs: {mismatches}")
if mismatches:
    errors.append(f"{mismatches} rows disagree with batch logs")

# Ranges, recomputation, threshold.
range_bad = 0
mean_bad = 0
class_bad = 0
for p in preds:
    g, v, c, n = (float(p[k]) for k in ("p_growth", "p_value", "p_commercial_fit", "p_neutral"))
    if not all(0.0 <= x <= 1.0 for x in (g, v, c, n)):
        range_bad += 1
    if abs((g + v + c) / 3 - float(p["p_deal"])) > 1e-4:
        mean_bad += 1
    if int(float(p["p_deal"]) >= THRESHOLD) != int(p["predicted_deal"]):
        class_bad += 1
print(f"out-of-range values: {range_bad}  panel-mean mismatches: {mean_bad}  class-rule mismatches: {class_bad}")
if range_bad or mean_bad or class_bad:
    errors.append("range/mean/class check failed")

print("model ids:", {p["model"] for p in preds})

# Summary tables.
RESULTS.mkdir(parents=True, exist_ok=True)
splits = ["train", "validation", "test"]
with open(RESULTS / "table_predictions_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["split", "n", "panel_mean_p", "panel_deal_rate", "neutral_mean_p", "neutral_deal_rate", "agreement_rate"])
    for split in splits:
        rows = [p for p in preds if p["split"] == split]
        panel = [float(p["p_deal"]) for p in rows]
        neutral = [float(p["p_neutral"]) for p in rows]
        agree = sum(int(p["predicted_deal"]) == int(p["neutral_deal"]) for p in rows) / len(rows)
        w.writerow([
            split, len(rows), f"{st.mean(panel):.4f}",
            f"{sum(int(p['predicted_deal']) for p in rows) / len(rows):.4f}",
            f"{st.mean(neutral):.4f}",
            f"{sum(int(p['neutral_deal']) for p in rows) / len(rows):.4f}",
            f"{agree:.4f}",
        ])

with open(RESULTS / "table_judge_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["judge", "n", "mean_p", "sd_p", "min_p", "max_p", "deal_rate_at_0.50"])
    for judge, col in zip(JUDGES, ("p_growth", "p_value", "p_commercial_fit", "p_neutral")):
        vals = [float(p[col]) for p in preds]
        w.writerow([judge, len(vals), f"{st.mean(vals):.4f}", f"{st.pstdev(vals):.4f}",
                    f"{min(vals):.4f}", f"{max(vals):.4f}",
                    f"{sum(v >= THRESHOLD for v in vals) / len(vals):.4f}"])

print("\nsplit summary:")
print((RESULTS / "table_predictions_summary.csv").read_text(encoding="utf-8"))
print("judge summary:")
print((RESULTS / "table_judge_summary.csv").read_text(encoding="utf-8"))

print("ERRORS:", errors if errors else "none")
