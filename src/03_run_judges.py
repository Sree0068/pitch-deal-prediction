"""Run the four zero-shot judges through Google AI Studio (Gemini Flash-Lite).

The API key is read from a local .env file and is never printed, written to
logs, or embedded in a URL. Guards run in this order:
  1. frozen prompts/settings/export/map hashes must match freeze.json
  2. a key must be present in .env or the process environment
  3. the chosen model must appear in the account's model list

Usage:
    python src/03_run_judges.py --check     # hashes + key + model list, no data sent
    python src/03_run_judges.py --test      # one fictional pitch through all four roles
    python src/03_run_judges.py             # full run over the existing export
"""

import argparse
import csv
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
FROZEN = DERIVED / "frozen"
RESULTS = ROOT / "results"
LOGS = RESULTS / "judge_calls" / "gemini"
BASE = "https://generativelanguage.googleapis.com/v1beta"
ENV_FILE = ROOT / ".env"
KEY_NAMES = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_API_KEY", "GOOGLE_AI_STUDIO_API_KEY")

JUDGES = ["growth", "value", "commercial_fit", "neutral"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_key() -> tuple[str, str]:
    """Return (key, source). Never prints or returns anything else about it."""
    for name in KEY_NAMES:
        value = os.environ.get(name, "").strip()
        if value:
            return value, f"environment:{name}"
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            name = name.strip().lstrip("export ").strip()
            if name in KEY_NAMES:
                value = value.strip().strip('"').strip("'")
                if value:
                    return value, f".env:{name}"
    return "", ""


def request(url: str, key: str, payload=None, method="GET"):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8")), None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        # Strip anything that looks like a key before surfacing an error.
        body = re.sub(r"(AIza[0-9A-Za-z_\-]{10,})", "<redacted>", body)
        return None, (exc.code, body[:600])
    except urllib.error.URLError as exc:
        return None, (0, str(exc))


def list_models(key: str):
    body, err = request(f"{BASE}/models", key)
    if err:
        return None, err
    names = [m["name"].split("/")[-1] for m in body.get("models", [])]
    return names, None


def pick_model(names, preferred: str):
    if preferred in names:
        return preferred
    # Prefer a pinned version over the moving "-latest" alias.
    lite = [
        n for n in names
        if "flash-lite" in n and not any(tag in n for tag in ("preview", "image", "tts", "latest"))
    ]

    def version(name: str):
        m = re.search(r"gemini-(\d+)\.(\d+)", name)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)

    return max(lite, key=version) if lite else None


def generate(key, model, prompt):
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    body, err = request(f"{BASE}/models/{model}:generateContent", key, payload, "POST")
    if err:
        return None, err
    try:
        parts = body["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return text, None
    except (KeyError, IndexError, TypeError):
        return None, (0, "unexpected response shape")


def parse_probs(text, expected_keys):
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, list) or len(parsed) != len(expected_keys):
        raise ValueError(f"expected list of {len(expected_keys)}")
    probs = {}
    for item in parsed:
        p = float(item["deal_probability"])
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"out of range: {p}")
        probs[str(item["key"])] = p
    if set(probs) != set(expected_keys):
        raise ValueError("key set mismatch")
    return probs


def load_frozen():
    prompts = json.loads((FROZEN / "prompts.json").read_text(encoding="utf-8"))
    settings = json.loads((FROZEN / "settings.json").read_text(encoding="utf-8"))
    freeze = json.loads((FROZEN / "freeze.json").read_text(encoding="utf-8"))
    paths = {
        "prompts.json": FROZEN / "prompts.json",
        "settings.json": FROZEN / "settings.json",
        "source_csv": ROOT / "data" / "raw" / "Shark_Tank_prediction_inputs_with_season.csv",
        "export_csv": DERIVED / "export_s1_15_for_judges.csv",
        "map_csv": DERIVED / "map_s1_15.csv",
    }
    for name, path in paths.items():
        if sha256(path) != freeze["hashes"].get(name):
            raise SystemExit(f"FROZEN FILE CHANGED: {name} does not match freeze.json")
    return prompts, settings, freeze


def render(prompts, judge, records):
    base = prompts["rendered_role_prompt"][judge]
    return base.replace("<RECORDS>", json.dumps(records, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    prompts, settings, freeze = load_frozen()
    print(f"freeze verified; frozen model id: {freeze['model']}")

    key, source = load_key()
    if not key:
        raise SystemExit(
            "BLOCKER: no Google AI Studio key found. Looked for "
            f"{', '.join(KEY_NAMES)} in the environment and in {ENV_FILE}. "
            "Nothing was sent."
        )
    print(f"key loaded from {source} ({len(key)} characters, value not shown)")

    names, err = list_models(key)
    if err:
        print(f"model list failed: HTTP {err[0]}: {err[1]}")
        raise SystemExit("BLOCKER: cannot enumerate models; nothing was sent.")
    model = pick_model(names, settings.get("model", ""))
    if not model:
        raise SystemExit(f"BLOCKER: no flash-lite model in {len(names)} available models")
    print(f"model selected: {model}")
    print(f"available flash-lite models: {[n for n in names if 'flash-lite' in n]}")

    if args.check:
        print("check complete; no pitch data sent.")
        return

    synthetic = [{"key": "SYN-0001", "ask": 200000, "equity": 10, "industry": "Food and Beverage"}]
    if args.test:
        for judge in JUDGES:
            text, err = generate(key, model, render(prompts, judge, synthetic))
            if err:
                raise SystemExit(f"BLOCKER: test call failed for {judge}: {err}")
            probs = parse_probs(text, ["SYN-0001"])
            print(f"{judge:16s} {probs['SYN-0001']}")
        print("test complete; no real pitch sent.")
        return

    with open(DERIVED / "export_s1_15_for_judges.csv", newline="", encoding="utf-8") as f:
        export = list(csv.DictReader(f))
    size = int(settings.get("batch_size", 20))
    batches = [export[i : i + size] for i in range(0, len(export), size)]
    print(f"rows {len(export)}  batches/judge {len(batches)}  calls {len(batches) * len(JUDGES)}")

    predictions = {j: {} for j in JUDGES}
    for judge in JUDGES:
        d = LOGS / judge
        d.mkdir(parents=True, exist_ok=True)
        for n, batch in enumerate(batches, start=1):
            log_path = d / f"{n:03d}.jsonl"
            if log_path.exists():
                done = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
                last = next((x for x in reversed(done) if "parsed" in x), None)
                if last:
                    predictions[judge].update(last["parsed"])
                    continue
            records = [
                {"key": r["key"], "ask": float(r["ask"]), "equity": float(r["equity"]), "industry": r["industry"]}
                for r in batch
            ]
            prompt = render(prompts, judge, records)
            text, err = None, None
            for attempt in range(1, 10):
                text, err = generate(key, model, prompt)
                if not err:
                    break
                if err[0] == 429:
                    match = re.search(r"retry in ([0-9.]+)s", err[1] or "")
                    wait = (float(match.group(1)) + 2.0) if match else 20.0
                    print(f"429 {judge} {n}; waiting {wait:.0f}s")
                    time.sleep(min(wait, 120.0))
                    continue
                time.sleep(2 * attempt)
            if err:
                raise SystemExit(f"FAILED: judge {judge} batch {n}: {err}")
            time.sleep(4.2)  # stay under the 15 requests/minute free-tier cap
            try:
                probs = parse_probs(text, [r["key"] for r in records])
            except (ValueError, KeyError, TypeError) as exc:
                raise SystemExit(f"PARSE: judge {judge} batch {n}: {exc}; raw text saved")
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({
                    "judge": judge, "batch": n, "model": model, "prompt": prompt,
                    "raw": text, "parsed": probs,
                    "sent_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }, ensure_ascii=False) + "\n")
            predictions[judge].update(probs)
            print(f"{judge} {n}/{len(batches)}")

    with open(DERIVED / "map_s1_15.csv", newline="", encoding="utf-8") as f:
        mapping = list(csv.DictReader(f))
    missing = [m["key"] for m in mapping if any(m["key"] not in predictions[j] for j in JUDGES)]
    if missing:
        raise SystemExit(f"incomplete: {len(missing)} keys missing a judge, e.g. {missing[:5]}")

    out = DERIVED / "predictions.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "pitch_id", "split", "p_growth", "p_value", "p_commercial_fit",
            "p_deal", "p_neutral", "predicted_deal", "neutral_deal", "model",
        ])
        for m in mapping:
            g, v, c, nt = (predictions[j][m["key"]] for j in JUDGES)
            p_deal = (g + v + c) / 3.0
            w.writerow([
                m["pitch_id"], m["split"], f"{g:.4f}", f"{v:.4f}", f"{c:.4f}",
                f"{p_deal:.4f}", f"{nt:.4f}",
                int(p_deal >= settings["decision_threshold"]),
                int(nt >= settings["decision_threshold"]), model,
            ])

    ids = [m["pitch_id"] for m in mapping]
    assert len(ids) == len(set(ids)) == 1361
    print(f"wrote {out}: {len(ids)} rows; predictions saved before any outcome was loaded")


if __name__ == "__main__":
    main()
