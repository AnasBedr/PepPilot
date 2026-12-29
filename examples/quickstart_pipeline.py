#!/usr/bin/env python3
"""30-second zero-API-key quickstart: TBMB Bicycle Compilation -> Censored Tobit-EI GP -> 3D Lariat Macrocycle Validation."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

from rdkit import Chem

from peppilot import (
    MonomerOptimizationEngine,
    build_thioether_macrocycle_mol,
    parse_notation,
    score_macrocycle_developability,
)
from peppilot.jobs.contracts import artifact_reference
from peppilot.validators.suite import conformer_geometry_validator


def main() -> None:
    # 1. Compile a 3-arm TBMB crosslinked bicyclic peptide (BILN <-> HELM v2 + RDKit verification)
    bicycle_biln = "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"
    spec = parse_notation(bicycle_biln, pH=7.4, verify_rdkit=True)
    dev = score_macrocycle_developability(spec)

    # 2. Anchor-locked SAR enumeration + censoring-aware Tobit-EI GP batch selection (`<` / `>` assay bounds preserved!)
    opt = MonomerOptimizationEngine()
    sar_pool = opt.enumerate_medicinal_modifications(bicycle_biln, max_candidates=16)
    mock_wetlab_history = [
        {"notation": sar_pool["candidates"][0]["canonical_biln"], "metrics": {"pKd": 7.4}},
        {"notation": sar_pool["candidates"][1]["canonical_biln"], "metrics": {"pKd": 8.2}, "censoring": {"pKd": "right"}},
        {"notation": sar_pool["candidates"][2]["canonical_biln"], "metrics": {"pKd": 5.0}, "censoring": {"pKd": "left"}},
        {"notation": sar_pool["candidates"][3]["canonical_biln"], "metrics": {"pKd": 7.9}},
    ]
    pareto_batch = opt.propose_surrogate_pareto_batch(
        parent_notation=bicycle_biln,
        history_records=mock_wetlab_history,
        objectives=[{"metric": "pKd", "direction": "maximize", "weight": 1.0}],
        batch_size=3,
    )

    # 3. Build a 3D internal-Cys7 lariat thioether macrocycle with D-amino acid & N-methylation and run geometry gate
    lariat_mol, norm_biln, cys_pos = build_thioether_macrocycle_mol("W-dF-E-Q-meY-D-C-T-S")
    with tempfile.TemporaryDirectory() as tmp:
        troot = Path(tmp)
        w = Chem.SDWriter(str(troot / "lariat.sdf"))
        w.write(lariat_mol)
        w.close()
        ref = artifact_reference(troot, "lariat.sdf", job_id="quickstart", identity={"biln": norm_biln})
        geom_fn = conformer_geometry_validator({"candidates": {"lariat_1": {"artifact": "lariat.sdf"}}, "max_nonproline_cis_bonds": 8})
        geom_verdict = geom_fn(troot, [ref], {"biln": norm_biln})

    summary = {
        "step1_tbmb_bicycle": {
            "biln": spec.canonical_biln,
            "helm": spec.canonical_helm,
            "locked_anchors": sar_pool["locked_positions"],
            "net_charge_pH7_4": spec.total_charge,
            "macrocycle_permeability_index": dev["macrocycle_permeability_index"],
        },
        "step2_tobit_gp_pareto_top3": [c["canonical_biln"] for c in pareto_batch["proposed_candidates"]],
        "step3_3d_lariat_macrocycle": {
            "normalized_biln": norm_biln,
            "internal_closure_cys_pos": cys_pos,
            "heavy_atoms": Chem.RemoveHs(lariat_mol).GetNumAtoms(),
            "conformer_geometry_passed": "lariat_1" in geom_verdict["passed_candidates"],
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
