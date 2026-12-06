"""Freeze prompts and settings before any prediction is generated.

Writes data/derived/frozen/{prompts.json, settings.json, freeze.json}.
freeze.json records the SHA-256 of every artefact a later step depends on.
Run this once; any later edit to a frozen file is detected by 03.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
FROZEN = DERIVED / "frozen"

TEMPLATE = """You are a {role} investor on a televised investment show. Estimate the
probability that the founders receive an offer - a deal - on the show.

Weight only what the record shows: the amount requested, the equity offered,
and the industry. Sales, traction, margins, team and all other company details
are unknown; do not assume them. Do not use outside knowledge about any
specific company or episode. Equity is recorded in percentage points.

A deal is neither guaranteed nor rare; return a calibrated probability, not a
verdict.

Records:
{records}

Return only a JSON array, one object per record, in the same order:
[{{"key": "<opaque key>", "deal_probability": <number between 0 and 1>}}]"""

ROLES = {
    "growth": "growth-oriented",
    "value": "value-oriented",
    "commercial_fit": "commercially focused",
    "neutral": "neutral",
}

ROLE_FOCUS = {
    "growth": (
        "Weigh growth potential: market size, repeat purchase, scalability and "
        "expansion headroom implied by the industry, against the size and terms "
        "of the request."
    ),
    "value": (
        "Weigh whether the request is attractive at the implied valuation (ask "
        "divided by equity), and whether the terms leave room for an investor."
    ),
    "commercial_fit": (
        "Weigh how well the category fits a televised investor panel: consumer "
        "appeal, demonstrability, and how easily the product can be explained "
        "and sold on air."
    ),
    "neutral": (
        "Weigh the request and category even-handedly. Do not favour any single "
        "perspective."
    ),
}

SETTINGS = {
    "model": "gemini-3.5-flash-lite",
    "provider": "google-ai-studio",
    "endpoint": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
    "model_access_verified": True,
    "judges": ["growth", "value", "commercial_fit", "neutral"],
    "temperature": "unset; provider defaults used",
    "top_p": "unset; provider defaults used",
    "max_output_tokens": "unset; provider defaults used",
    "response_format": "application/json via responseMimeType",
    "reproducibility_note": (
        "temperature and top_p are not sent, so a rerun is not guaranteed to "
        "reproduce the same probabilities"
    ),
    "few_shot_examples": 0,
    "tools": "not applicable; direct API call, the model has no tool access",
    "browsing": "not applicable; direct API call",
    "turns": "single",
    "batch_size": 20,
    "max_retries": 3,
    "decision_threshold": 0.50,
    "panel_probability": "arithmetic mean of growth, value, commercial_fit",
    "neutral_judge": "scored separately, never in the panel mean",
    "shuffle_seed": 20261202,
    "equity_unit": "percentage points",
    "equity_unit_evidence": (
        "1481 equity values; min 1, max 100, mode 10 (489 rows), 99.9% above 1, "
        "none below 1; consistent with percentage points, not proportions"
    ),
    "ask_unit": "unverified; passed through unchanged",
    "bootstrap": {"resamples": 2000, "seed": 20261202, "cluster": "pitch"},
    "primary_scoring_split": "test (seasons 13-15)",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    FROZEN.mkdir(parents=True, exist_ok=True)

    prompts = {
        "template": TEMPLATE,
        "roles": ROLES,
        "role_focus": ROLE_FOCUS,
        "rendered_role_prompt": {
            name: TEMPLATE.format(role=ROLES[name], records="<RECORDS>") + "\n\n" + ROLE_FOCUS[name]
            for name in ROLES
        },
    }

    prompts_path = FROZEN / "prompts.json"
    settings_path = FROZEN / "settings.json"
    prompts_path.write_text(json.dumps(prompts, indent=2, ensure_ascii=False), encoding="utf-8")
    settings_path.write_text(json.dumps(SETTINGS, indent=2, ensure_ascii=False), encoding="utf-8")

    artefacts = {
        "prompts.json": prompts_path,
        "settings.json": settings_path,
        "source_csv": ROOT / "data" / "raw" / "Shark_Tank_prediction_inputs_with_season.csv",
        "export_csv": DERIVED / "export_s1_15_for_judges.csv",
        "map_csv": DERIVED / "map_s1_15.csv",
    }

    freeze = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "frozen-before-predictions",
        "hashes": {name: sha256(path) for name, path in artefacts.items()},
        "model": SETTINGS["model"],
        "model_access_verified": SETTINGS["model_access_verified"],
        "decision_threshold": SETTINGS["decision_threshold"],
        "shuffle_seed": SETTINGS["shuffle_seed"],
    }

    freeze_path = FROZEN / "freeze.json"
    freeze_path.write_text(json.dumps(freeze, indent=2), encoding="utf-8")

    for name, digest in freeze["hashes"].items():
        print(f"{digest}  {name}")
    print(f"wrote {prompts_path}")
    print(f"wrote {settings_path}")
    print(f"wrote {freeze_path}")


if __name__ == "__main__":
    main()
