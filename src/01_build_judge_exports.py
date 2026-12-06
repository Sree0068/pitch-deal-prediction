"""Build the judge-facing export and the local key -> pitch_id map.

Reads only data/raw/Shark_Tank_prediction_inputs_with_season.csv.
Writes:
  data/derived/export_s1_15_for_judges.csv   key, ask, equity, industry
  data/derived/map_s1_15.csv                 key, pitch_id, season, split
  results/table_eligibility_counts.csv       row counts after each filter

No outcome column exists in the input file and none is read.
"""

import csv
import hashlib
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Shark_Tank_prediction_inputs_with_season.csv"
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "results"

SEED = 20261202
ASK, EQUITY, INDUSTRY = "Original Ask Amount", "Original Offered Equity", "Industry"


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


def numeric(text: str):
    try:
        value = float(text.strip())
    except (ValueError, AttributeError):
        return None
    return value


def main() -> None:
    with open(RAW, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    header = reader.fieldnames

    expected = ["pitch_id", "Season Number", ASK, EQUITY, INDUSTRY]
    assert header == expected, f"unexpected header: {header}"

    counts = [("source rows", len(rows), "file as supplied")]
    print(f"source rows: {len(rows)}  sha256: {sha256(RAW)}")

    # Filter 1: seasons outside 1-15.
    in_scope, out_of_scope = [], []
    for r in rows:
        target = in_scope if split_for(int(float(r["Season Number"]))) != "out_of_scope" else out_of_scope
        target.append(r)
    removed = len(out_of_scope)
    counts.append(("season 1-15 only", -removed, "seasons 16-17 are outside the study"))
    print(f"drop seasons 16-17: -{removed}  remaining: {len(in_scope)}")

    # Filter 2: one fixed eligibility rule - any input blank, non-numeric or <= 0.
    eligible, skipped = [], []
    for r in in_scope:
        ask, equity = numeric(r[ASK]), numeric(r[EQUITY])
        industry = (r[INDUSTRY] or "").strip()
        if ask is None or equity is None or ask <= 0 or equity <= 0 or industry == "":
            skipped.append(r)
        else:
            eligible.append(r)
    counts.append(("eligible inputs", -len(skipped), "blank/non-numeric/non-positive input"))
    print(f"drop ineligible inputs: -{len(skipped)}  remaining: {len(eligible)}")

    # Deterministic shuffle so position carries no season signal.
    rng = random.Random(SEED)
    order = list(eligible)
    rng.shuffle(order)

    export_rows, map_rows = [], []
    for i, r in enumerate(order, start=1):
        key = f"R-{i:05d}"
        export_rows.append(
            {
                "key": key,
                "ask": r[ASK].strip(),
                "equity": r[EQUITY].strip(),
                "industry": r[INDUSTRY].strip(),
            }
        )
        map_rows.append(
            {
                "key": key,
                "pitch_id": r["pitch_id"].strip(),
                "season": int(float(r["Season Number"])),
                "split": split_for(int(float(r["Season Number"]))),
            }
        )

    ids = [m["pitch_id"] for m in map_rows]
    assert len(ids) == len(set(ids)), "duplicate pitch_id in export"
    assert len(map_rows) == len(eligible)

    per_split = {}
    for m in map_rows:
        per_split[m["split"]] = per_split.get(m["split"], 0) + 1
    print(f"rows per split: {per_split}")
    assert per_split == {"train": 895, "validation": 196, "test": 270}, per_split

    DERIVED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    export_path = DERIVED / "export_s1_15_for_judges.csv"
    with open(export_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["key", "ask", "equity", "industry"])
        w.writeheader()
        w.writerows(export_rows)

    map_path = DERIVED / "map_s1_15.csv"
    with open(map_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["key", "pitch_id", "season", "split"])
        w.writeheader()
        w.writerows(map_rows)

    counts_path = RESULTS / "table_eligibility_counts.csv"
    with open(counts_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "change_in_rows", "reason"])
        for step, delta, reason in counts:
            w.writerow([step, delta, reason])
        w.writerow(["eligible rows", len(map_rows), "seasons 1-15, valid inputs"])
        for name in ("train", "validation", "test"):
            w.writerow([f"{name} rows", per_split[name], "split by season, plan.md"])

    if skipped:
        print("skipped pitch_ids:")
        for r in skipped:
            print(f"  {r['pitch_id']}  season {r['Season Number']}  blank ask+equity")

    # Every row left out of the judge export, with the reason.
    skipped_path = RESULTS / "table_skipped_pitches.csv"
    with open(skipped_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pitch_id", "season", "reason"])
        for r in out_of_scope:
            ask, equity = numeric(r[ASK]), numeric(r[EQUITY])
            reason = "season 16-17 outside study"
            if ask is None or equity is None:
                reason += "; ask and equity blank"
            w.writerow([r["pitch_id"].strip(), int(float(r["Season Number"])), reason])
    print(f"wrote {skipped_path}  ({len(out_of_scope)} excluded pitches)")
    print(f"wrote {export_path}  sha256: {sha256(export_path)}")
    print(f"wrote {map_path}  sha256: {sha256(map_path)}")
    print(f"wrote {counts_path}")


if __name__ == "__main__":
    main()
