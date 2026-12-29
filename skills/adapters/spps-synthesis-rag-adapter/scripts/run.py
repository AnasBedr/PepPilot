#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from peppilot.ecosystem import recommend_synthesis_and_assembly_conditions

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({"skill": "peptide-synthesis-rag", "version": "1.0.0", "inputs": ["notation", "target_morphology", "top_k_literature"]}))
        return
    payload = json.loads(Path(args.input).read_text()) if args.input else json.loads(sys.stdin.read() or "{}")
    out = recommend_synthesis_and_assembly_conditions(
        payload["notation"],
        target_morphology=str(payload.get("target_morphology", "solution_monomer")),
        top_k_literature=int(payload.get("top_k_literature", 5)),
    )
    print(json.dumps(out, ensure_ascii=False))

if __name__ == "__main__":
    main()
