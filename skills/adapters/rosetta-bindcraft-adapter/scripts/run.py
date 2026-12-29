#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from peppilot.ecosystem import build_rosetta_kic_and_bindcraft_protocols

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({"skill": "rosetta-bindcraft-protocols", "version": "1.0.0", "inputs": ["mode", "target_pdb_path", "peptide_chain", "receptor_chain", "hotspot_residues", "peptide_length_range", "cyclic_closure"]}))
        return
    payload = json.loads(Path(args.input).read_text()) if args.input else json.loads(sys.stdin.read() or "{}")
    lr = payload.get("peptide_length_range", [8, 16])
    out = build_rosetta_kic_and_bindcraft_protocols(
        mode=str(payload.get("mode", "rosetta_kic")),
        target_pdb_path=payload.get("target_pdb_path"),
        peptide_chain=str(payload.get("peptide_chain", "B")),
        receptor_chain=str(payload.get("receptor_chain", "A")),
        hotspot_residues=payload.get("hotspot_residues"),
        peptide_length_range=(int(lr[0]), int(lr[1])),
        cyclic_closure=bool(payload.get("cyclic_closure", True)),
    )
    print(json.dumps(out, ensure_ascii=False))

if __name__ == "__main__":
    main()
