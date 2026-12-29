#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from peppilot.design.generators import TargetConditionedGenerator

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({"skill": "de-novo-macrocycle-design", "modalities": ["cyclic", "disulfide_cyclic", "tbmb_bicyclic", "linear"]}))
        return
    payload = json.loads(Path(args.input).read_text()) if args.input else json.loads(sys.stdin.read() or "{}")
    gen = TargetConditionedGenerator()
    out = {}
    if payload.get("target_structure_path"):
        out["boltzgen_spec"] = gen.build_boltzgen_spec(
            target_structure_path=payload["target_structure_path"],
            target_chains=payload["target_chains"],
            hotspot_residues=payload["hotspot_residues"],
            modality=payload.get("modality", "cyclic"),
            output_dir=payload["output_dir"],
        )
    if payload.get("raw_sequences"):
        out["projected_candidates"] = gen.project_raw_sequences_to_verified_biln(
            payload["raw_sequences"], modality=payload.get("modality", "cyclic")
        )
    print(json.dumps(out, ensure_ascii=False))

if __name__ == "__main__":
    main()
