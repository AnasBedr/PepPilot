#!/usr/bin/env python3
"""Executable Heavy-CLI entrypoint for peptidomimetic/linker/warhead RDKit cheminformatics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))



def main() -> None:
    ap = argparse.ArgumentParser(description="PepPilot Peptidomimetic & Linker Cheminformatics Skill")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({
            "skill": "peptidomimetic-cheminformatics",
            "version": "1.0.0",
            "actions": ["properties", "similarity", "substructure", "conformer_3d", "admet_screen", "interactions"],
        }))
        return
    from peppilot.chemistry.small_molecule import (
        analyze_protein_ligand_interactions,
        compute_molecular_properties,
        compute_molecular_similarity,
        generate_3d_conformation,
        predict_admet_properties,
        search_substructure,
    )
    payload = json.loads(Path(args.input).read_text(encoding="utf-8")) if args.input else json.loads(sys.stdin.read() or "{}")
    act = str(payload.get("action", "properties")).lower()
    if act == "properties":
        out = compute_molecular_properties(payload["smiles"])
    elif act == "similarity":
        out = compute_molecular_similarity(payload["query_smiles"], payload["candidate_smiles"], fingerprint=payload.get("fingerprint", "morgan"), threshold=float(payload.get("threshold", 0.0)))
    elif act == "substructure":
        out = search_substructure(payload["smiles_list"], payload["smarts_pattern"])
    elif act == "conformer_3d":
        out = generate_3d_conformation(payload["smiles"], output_format=payload.get("output_format", "sdf"), seed=int(payload.get("seed", 42)))
    elif act == "admet_screen":
        out = predict_admet_properties(payload["smiles_list"], filters=payload.get("filters", "bro5,pains"))
    elif act == "interactions":
        out = analyze_protein_ligand_interactions(payload["pdb_content"], ligand_resname=payload.get("ligand_resname"), cutoff_angstrom=float(payload.get("cutoff_angstrom", 4.0)))
    else:
        raise ValueError(f"Unsupported action: {act}")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
