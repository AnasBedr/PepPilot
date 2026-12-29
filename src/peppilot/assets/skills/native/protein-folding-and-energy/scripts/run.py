#!/usr/bin/env python3
"""Executable Heavy-CLI entrypoint for target/peptide folding, MSA, AMBER relaxation & energy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))



def main() -> None:
    ap = argparse.ArgumentParser(description="PepPilot Protein & Peptide Folding / Relaxation / Energy Skill")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({
            "skill": "protein-folding-and-energy",
            "version": "1.0.0",
            "actions": ["alphafold2", "esmfold", "omegafold", "mmseqs2", "amber_relax", "amber_energy", "evoef2"],
        }))
        return
    from peppilot.protein import (
        compute_structure_energy,
        evoef2_calculate_energy,
        mmseqs2_generate_msa,
        omegafold_predict_structure,
        predict_structure_esmfold,
        relax_structure_amber,
        run_local_alphafold2,
    )
    payload = json.loads(Path(args.input).read_text(encoding="utf-8")) if args.input else json.loads(sys.stdin.read() or "{}")
    act = str(payload.get("action", "amber_energy")).lower()
    if act == "alphafold2":
        out = run_local_alphafold2(payload["sequence"], msa_mode=payload.get("msa_mode", "mmseqs2_uniref_env"))
    elif act == "esmfold":
        out = predict_structure_esmfold(payload["sequence"], output_pdb_path=payload.get("output_pdb_path"))
    elif act == "omegafold":
        out = omegafold_predict_structure(payload["sequence"], number_cycles=int(payload.get("number_cycles", 10)))
    elif act == "mmseqs2":
        out = mmseqs2_generate_msa(payload["sequence"], mode=payload.get("mode", "unpaired"))
    elif act == "amber_relax":
        out = relax_structure_amber(payload["pdb_content"], max_iterations=int(payload.get("max_iterations", 200)))
    elif act == "amber_energy":
        out = compute_structure_energy(payload["pdb_content"])
    elif act == "evoef2":
        out = evoef2_calculate_energy(payload["structure_pdb_url"], mode=payload.get("mode", "Stability"), binding_chain_groups=payload.get("binding_chain_groups", ""))
    else:
        raise ValueError(f"Unsupported action: {act}")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
