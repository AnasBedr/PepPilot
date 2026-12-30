#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from peppilot.design.edit_inputs import (
    EDIT_TYPES,
    RANK_MODES,
    SCAN_MODES,
    enumerate_edits,
    rank_edits,
)
from peppilot.design.generators import MonomerOptimizationEngine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(
            json.dumps(
                {
                    "skill": "pareto-lead-optimization",
                    "modes": ["enumerate", "pareto_gp_batch"],
                    "scan_modes": SCAN_MODES,
                    "feature_modes": RANK_MODES,
                    "edit_types": EDIT_TYPES,
                    "single_edit_limits": {"enumeration": 120, "ranking": 240},
                }
            )
        )
        return
    payload = (
        json.loads(Path(args.input).read_text())
        if args.input
        else json.loads(sys.stdin.read() or "{}")
    )
    if not isinstance(payload, dict):
        ap.error("Expected a JSON object")
    eng = MonomerOptimizationEngine()
    if payload.get("objectives"):
        res = rank_edits(eng, payload, default_batch=6)
    else:
        # This script uses an empty objectives list to request enumeration.
        payload.pop("objectives", None)
        if payload.get("history_records") == []:
            payload.pop("history_records")
        res = enumerate_edits(eng, payload, default_limit=40)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
