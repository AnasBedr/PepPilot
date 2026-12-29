#!/usr/bin/env python3
"""Executable Heavy-CLI entrypoint for crosslinked & bicyclic 3D conformer ensemble construction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

from peppilot.chemistry.notation import parse_notation
from peppilot.jobs.contracts import artifact_reference
from peppilot.validators.suite import conformer_geometry_validator, graph_validator


def describe() -> dict:
    return {
        "skill_id": "crosslinked-peptide-structure",
        "tier": "native-engine",
        "engine_modules": [
            "peppilot.engines.crosslinked_peptide_structure",
            "peppilot.engines._crosslinked_impl.peptide_structure",
            "peppilot.engines._crosslinked_impl.boltz_structure",
            "peppilot.engines._crosslinked_impl.small_molecule",
        ],
        "registered_engine_stages": [
            "build_crosslinked_peptide_topology",
            "generate_rdkit_conformer_ensemble",
            "generate_boltz_conformer_ensemble",
            "optimize_conformer_ensemble_with_xtb",
            "validate_cluster_select_conformers",
            "export_structure_ensemble",
        ],
        "inputs": {
            "notation": "BILN or HELM v2 crosslinked/bicyclic peptide (e.g. ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8))",
            "num_conformers": "Number of 3D RDKit ETKDGv3 conformers to embed & validate (default 4)",
            "pH": "Physiological pH for microstate charge assignment (default 7.4)",
            "output_sdf": "Optional path to export validated 3D conformer ensemble SDF",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Crosslinked & bicyclic peptide 3D topology and conformer engine")
    ap.add_argument("--describe", action="store_true")
    args = ap.parse_args()
    if args.describe:
        print(json.dumps(describe(), indent=2))
        return 0

    payload = json.loads(sys.stdin.read() or "{}")
    notation = str(payload.get("notation") or "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)")
    num_confs = max(1, min(16, int(payload.get("num_conformers", 4))))
    ph = float(payload.get("pH", 7.4))

    spec = parse_notation(notation, pH=ph)
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(spec.isomeric_smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params))

    with tempfile.TemporaryDirectory() as tmp:
        troot = Path(tmp)
        sdf_rel = "ensemble.sdf"
        sdf_tmp = troot / sdf_rel
        w = Chem.SDWriter(str(sdf_tmp))
        for cid in cids:
            w.write(mol, confId=int(cid))
        w.close()

        identity = {"chemical_hash": spec.chemical_hash}
        ref = artifact_reference(troot, sdf_rel, job_id="skill-crosslinked", identity=identity)

        g_fn = graph_validator(
            {
                "candidates": {
                    "c1": {
                        "artifact": sdf_rel,
                        "smiles": spec.isomeric_smiles,
                        "charge": spec.total_charge,
                    }
                }
            }
        )
        g_check = g_fn(troot, [ref], identity)

        geom_fn = conformer_geometry_validator({"candidates": {"c1": {"artifact": sdf_rel}}, "max_nonproline_cis_bonds": 12})
        geom_check = geom_fn(troot, [ref], identity) if cids else {"passed_candidates": []}

        out_sdf = payload.get("output_sdf")
        if out_sdf and cids:
            out_p = Path(out_sdf)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(sdf_tmp.read_bytes())

    passed = "c1" in g_check.get("passed_candidates", []) and bool(cids)
    print(
        json.dumps(
            {
                "status": "ok" if passed else "failed",
                "canonical_biln": spec.canonical_biln,
                "canonical_helm": spec.canonical_helm,
                "chemical_hash": spec.chemical_hash,
                "total_charge": spec.total_charge,
                "embedded_conformers": len(cids),
                "graph_validation": g_check,
                "conformer_geometry_validation": geom_check,
                "output_sdf": str(out_sdf) if out_sdf else None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
