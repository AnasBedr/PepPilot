#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from peppilot.ecosystem import run_mcts_macrocycle_optimization

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({"skill": "mcts-macrocycle-optimizer", "version": "1.0.0", "inputs": ["notation", "max_depth", "iterations", "top_k"]}))
        return
    payload = json.loads(Path(args.input).read_text()) if args.input else json.loads(sys.stdin.read() or "{}")
    out = run_mcts_macrocycle_optimization(
        payload["notation"],
        max_depth=int(payload.get("max_depth", 3)),
        iterations=int(payload.get("iterations", 45)),
        top_k=int(payload.get("top_k", 5)),
    )
    print(json.dumps(out, ensure_ascii=False))

if __name__ == "__main__":
    main()
