#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from peppilot.ecosystem import build_pepinvent_chuckles_query, search_pypept_monomers

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({"skill": "pepinvent-chuckles-bridge", "version": "1.0.0", "inputs": ["action", "query", "notation", "mask_positions", "cyclization", "num_samples"]}))
        return
    payload = json.loads(Path(args.input).read_text()) if args.input else json.loads(sys.stdin.read() or "{}")
    if payload.get("action") == "search_monomers":
        out = search_pypept_monomers(str(payload.get("query", "")), limit=int(payload.get("limit", 25)))
    else:
        out = build_pepinvent_chuckles_query(
            payload["notation"],
            mask_positions=list(payload.get("mask_positions", [])),
            cyclization=str(payload.get("cyclization", "head_to_tail")),
            num_samples=int(payload.get("num_samples", 200)),
        )
    print(json.dumps(out, ensure_ascii=False))

if __name__ == "__main__":
    main()
