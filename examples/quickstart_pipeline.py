#!/usr/bin/env python3
"""30-second zero-API-key quickstart: TBMB Bicycle Compilation -> Censored GP -> 3D Lariat Conformer Validation (+ Negative Gate)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

from rdkit import Chem
from rdkit.Chem import AllChem

from peppilot import (
    MonomerOptimizationEngine,
    build_thioether_macrocycle_mol,
    parse_notation,
    score_macrocycle_developability,
)
from peppilot.jobs.contracts import artifact_reference
from peppilot.validators.suite import conformer_geometry_validator


def _embed_3d_macrocycle(mol_topology: Chem.Mol, *, seed: int = 42) -> Chem.Mol:
    """Fast (~1s) 3D macrocycle conformer embedding (`ETKDGv3` random-coords macrocycle solver + `MMFF94s` relaxation)."""
    m_3d = Chem.Mol(mol_topology)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useMacrocycleTorsions = True
    params.useRandomCoords = True
    params.maxIterations = 250
    cids = list(AllChem.EmbedMultipleConfs(m_3d, numConfs=2, params=params))
    if not cids:
        raise RuntimeError("ETKDGv3 3D macrocycle conformer embedding failed")

    best_cid = cids[0]
    best_energy = float("inf")
    props = AllChem.MMFFGetMoleculeProperties(m_3d, mmffVariant="MMFF94s")
    for cid in cids:
        try:
            if props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(m_3d, props, confId=cid)
                if ff is not None:
                    ff.Minimize(maxIts=250)
                    e_val = float(ff.CalcEnergy())
                    if e_val < best_energy:
                        best_energy = e_val
                        best_cid = cid
                    continue
            AllChem.UFFOptimizeMolecule(m_3d, confId=cid, maxIters=250)
        except Exception:
            pass

    out = Chem.Mol(m_3d)
    pos = m_3d.GetConformer(best_cid).GetPositions()
    out.RemoveAllConformers()
    conf = Chem.Conformer(out.GetNumAtoms())
    conf.Set3D(True)
    for idx in range(out.GetNumAtoms()):
        conf.SetAtomPosition(idx, (float(pos[idx, 0]), float(pos[idx, 1]), float(pos[idx, 2])))
    out.AddConformer(conf, assignId=True)
    return out


def main() -> None:
    # 1. Compile a 3-arm TBMB crosslinked bicyclic peptide (BILN <-> HELM v2 + RDKit verification)
    bicycle_biln = "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"
    spec = parse_notation(bicycle_biln, pH=7.4, verify_rdkit=True)
    dev = score_macrocycle_developability(spec)

    # 2. Anchor-locked SAR enumeration + censoring-aware GP batch selection (`<` / `>` assay bounds preserved!)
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

    # 3. Build a 3D internal-Cys7 lariat thioether macrocycle (ETKDGv3 + MMFF94s) AND verify both:
    #    - `lariat_3d_embedded`: genuine 3D conformer -> MUST PASS Stage-2 geometry gate
    #    - `unembedded_2d_control`: raw unembedded topology -> MUST BE REJECTED (`missing_3d_coordinates`)
    raw_mol, norm_biln, cys_pos = build_thioether_macrocycle_mol("W-dF-E-Q-meY-D-C-T-S")
    lariat_3d = _embed_3d_macrocycle(raw_mol, seed=42)

    with tempfile.TemporaryDirectory() as tmp:
        troot = Path(tmp)
        for fname, mol_obj in [("lariat_3d.sdf", lariat_3d), ("unembedded_control.sdf", raw_mol)]:
            w = Chem.SDWriter(str(troot / fname))
            w.write(mol_obj)
            w.close()
        refs = [
            artifact_reference(troot, "lariat_3d.sdf", job_id="quickstart", identity={"biln": norm_biln}),
            artifact_reference(troot, "unembedded_control.sdf", job_id="quickstart", identity={"biln": norm_biln}),
        ]
        geom_fn = conformer_geometry_validator(
            {
                "candidates": {
                    "lariat_3d_embedded": {"artifact": "lariat_3d.sdf"},
                    "unembedded_2d_control": {"artifact": "unembedded_control.sdf"},
                },
                "max_nonproline_cis_bonds": 8,
            }
        )
        geom_verdict = geom_fn(troot, refs, {"biln": norm_biln})

    passed_3d = "lariat_3d_embedded" in geom_verdict["passed_candidates"]
    rejected_2d = next(
        (f["reason"] for f in geom_verdict["failed_candidates"] if f["candidate_id"] == "unembedded_2d_control"),
        None,
    )
    assert passed_3d is True, f"Expected 3D-embedded lariat macrocycle to pass geometry gate, got: {geom_verdict}"
    assert rejected_2d == "missing_3d_coordinates", f"Expected unembedded 2D control rejection, got: {geom_verdict}"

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
            "heavy_atoms": Chem.RemoveHs(lariat_3d).GetNumAtoms(),
            "conformer_geometry_passed": passed_3d,
            "metrics_3d": geom_verdict["metrics"]["lariat_3d_embedded"],
            "negative_control_2d_rejected_as": rejected_2d,
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
