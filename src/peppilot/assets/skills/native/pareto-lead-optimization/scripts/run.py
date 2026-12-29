#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from peppilot.design.generators import MonomerOptimizationEngine

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({"skill": "pareto-lead-optimization", "modes": ["enumerate", "pareto_gp_batch"]}))
        return
    payload = json.loads(Path(args.input).read_text()) if args.input else json.loads(sys.stdin.read() or "{}")
    eng = MonomerOptimizationEngine()
    if payload.get("objectives"):
        res = eng.propose_surrogate_pareto_batch(
            parent_notation=payload["parent_notation"],
            history_records=list(payload.get("history_records") or []),
            objectives=list(payload["objectives"]),
            batch_size=int(payload.get("batch_size", 6)),
            pH=float(payload.get("pH", 7.4)),
        )
    else:
        res = eng.enumerate_medicinal_modifications(payload["parent_notation"], max_candidates=int(payload.get("max_candidates", 40)))
    print(json.dumps(res, ensure_ascii=False))

if __name__ == "__main__":
    main()
