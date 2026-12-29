#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from peppilot.chemistry.notation import parse_notation
from peppilot.design.generators import score_macrocycle_developability

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({"skill": "biln-helm-compiler", "version": "1.0.0", "inputs": ["notation", "pH", "developability"]}))
        return
    payload = json.loads(Path(args.input).read_text()) if args.input else json.loads(sys.stdin.read() or "{}")
    comp = parse_notation(payload["notation"], pH=float(payload.get("pH", 7.4)), verify_rdkit=bool(payload.get("verify_rdkit", True)))
    out = comp.to_dict()
    if payload.get("developability", True):
        out["developability"] = score_macrocycle_developability(comp)
    print(json.dumps(out, ensure_ascii=False))

if __name__ == "__main__":
    main()
