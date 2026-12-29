#!/usr/bin/env python3
"""Executable Heavy-CLI entrypoint for PDB/UniProt retrieval, chain parsing & binding-site geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))



def main() -> None:
    ap = argparse.ArgumentParser(description="PepPilot Target PDB & Binding-Site Analyzer Skill")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({
            "skill": "pdb-binding-site-analyzer",
            "version": "1.0.0",
            "actions": ["fetch_pdb", "fetch_uniprot", "extract_fasta", "parse_chains", "identify_binding_sites", "find_nearby_residues"],
        }))
        return
    from peppilot.protein import (
        extract_sequence_from_fasta,
        fetch_pdb_structure,
        fetch_sequence_by_uniprot_id,
        find_binding_site_residues,
        identify_binding_sites,
        parse_pdb_chains,
    )
    payload = json.loads(Path(args.input).read_text(encoding="utf-8")) if args.input else json.loads(sys.stdin.read() or "{}")
    act = str(payload.get("action", "parse_chains")).lower()
    if act == "fetch_pdb":
        out = fetch_pdb_structure(payload["pdb_id"], include_content=bool(payload.get("include_content", False)))
    elif act == "fetch_uniprot":
        out = fetch_sequence_by_uniprot_id(payload["uniprot_id"])
    elif act == "extract_fasta":
        out = extract_sequence_from_fasta(payload["fasta_content"])
    elif act == "parse_chains":
        out = parse_pdb_chains(payload["pdb_content"], chain_id=payload.get("chain_id"))
    elif act == "identify_binding_sites":
        out = identify_binding_sites(payload["pdb_content"], radius_angstrom=float(payload.get("radius_angstrom", 5.0)), ligand_resname=payload.get("ligand_resname"))
    elif act == "find_nearby_residues":
        out = find_binding_site_residues(payload["pdb_content"], chain_id=payload["chain_id"], center_residue_id=int(payload["center_residue_id"]), radius_angstrom=float(payload.get("radius_angstrom", 5.0)))
    else:
        raise ValueError(f"Unsupported action: {act}")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
