#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from peppilot.ecosystem import reverse_decompose_cyclic_smiles

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({"skill": "cyclicpeptide-graph-analyzer", "version": "1.0.0", "inputs": ["smiles"]}))
        return
    payload = json.loads(Path(args.input).read_text()) if args.input else json.loads(sys.stdin.read() or "{}")
    print(json.dumps(reverse_decompose_cyclic_smiles(payload["smiles"]), ensure_ascii=False))

if __name__ == "__main__":
    main()
