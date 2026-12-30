"""Bounty #2 verification suite: Physics-Rollout MCTS Macrocycle & Bicycle Optimizer."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from peppilot.design.mcts_physics import (
    SUPPORTED_ROLLOUT_MODES,
    SUPPORTED_SELECTION_POLICIES,
    benchmark_mcts_vs_baselines,
    run_physics_mcts_macrocycle_optimization,
)
from peppilot.ecosystem import run_mcts_macrocycle_optimization
from peppilot.engines.errors import ToolError
from peppilot.mcp.server import PepPilotMCPServer

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_synthetic_pocket_pdb(pdb_path: Path) -> Path:
    """Create a minimal chemically valid multi-residue PDB pocket surrounding origin (0,0,0)."""
    # Place 4 pocket residues ~11 A away from (0,0,0) forming a clean open cavity
    lines = [
        "ATOM      1  N   ASP A  10      11.000   0.000   0.000  1.00 20.00           N",
        "ATOM      2  CA  ASP A  10      12.400   0.000   0.000  1.00 20.00           C",
        "ATOM      3  C   ASP A  10      13.100   1.350   0.000  1.00 20.00           C",
        "ATOM      4  O   ASP A  10      12.500   2.420   0.000  1.00 20.00           O",
        "ATOM      5  CB  ASP A  10      12.900  -0.800   1.200  1.00 20.00           C",
        "ATOM      6  CG  ASP A  10      11.800  -1.400   2.000  1.00 20.00           C",
        "ATOM      7  OD1 ASP A  10      10.650  -1.000   1.750  1.00 20.00           O",
        "ATOM      8  OD2 ASP A  10      12.050  -2.250   2.880  1.00 20.00           O",
        "TER",
        "ATOM      9  N   PHE A  20     -11.000   0.000   0.000  1.00 20.00           N",
        "ATOM     10  CA  PHE A  20     -12.400   0.000   0.000  1.00 20.00           C",
        "ATOM     11  C   PHE A  20     -13.100   1.350   0.000  1.00 20.00           C",
        "ATOM     12  O   PHE A  20     -12.500   2.420   0.000  1.00 20.00           O",
        "ATOM     13  CB  PHE A  20     -12.900  -0.800  -1.200  1.00 20.00           C",
        "TER",
        "ATOM     14  N   LEU A  30       0.000  11.500   0.000  1.00 20.00           N",
        "ATOM     15  CA  LEU A  30       0.000  12.900   0.000  1.00 20.00           C",
        "ATOM     16  C   LEU A  30       1.350  13.500   0.000  1.00 20.00           C",
        "ATOM     17  O   LEU A  30       2.420  12.900   0.000  1.00 20.00           O",
        "TER",
        "END",
    ]
    pdb_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pdb_path


def test_bounty2_backward_compatible_heuristic_mode_and_anchor_lock():
    """Default heuristic rollout preserves full backward compatibility & crosslink anchor locks."""
    parent = "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"
    res = run_mcts_macrocycle_optimization(parent, max_depth=2, iterations=12, top_k=4, seed=7)
    assert res["rollout_mode"] == "heuristic"
    assert res["selection_policy"] == "ucb1"
    assert res["locked_anchors"] == [2, 5, 8]
    assert res["unique_valid_states_explored"] >= 1
    assert len(res["top_combinatorial_candidates"]) >= 1
    for cand in res["top_combinatorial_candidates"]:
        assert "TBMB" in cand["canonical_biln"]
        assert "mcts_reward" in cand
        assert "delta_reward_vs_parent" in cand
        assert "rdkit_descriptors" in cand


def test_bounty2_rdkit_3d_puct_and_ucb1_with_imhb_and_clash_metrics():
    """RDKit 3D rollout embeds ETKDGv3+MMFF94s conformers and scores IMHB, strain, clash & cis-amides."""
    parent = "cyclo(A-F-R-L-G-V)"
    for policy in SUPPORTED_SELECTION_POLICIES:
        res = run_physics_mcts_macrocycle_optimization(
            parent,
            max_depth=2,
            iterations=10,
            top_k=4,
            seed=42,
            rollout_mode="rdkit_3d",
            selection_policy=policy,
            num_conformers=2,
            max_mw=900.0,
            max_abs_charge=2,
        )
        assert res["rollout_mode"] == "rdkit_3d"
        assert res["selection_policy"] == policy
        assert res["active_evaluators"] == ["rdkit_3d_etkdg_mmff94s"]
        assert res["parent_physics_metrics"]["geometry_valid"] is True
        assert res["parent_physics_metrics"]["min_nonbonded_heavy_angstrom"] >= 1.85
        assert res["unique_valid_states_explored"] >= 1
        top = res["top_combinatorial_candidates"][0]
        pm = top["physics_metrics"]
        assert pm["forcefield"] in {"MMFF94s", "UFF"}
        assert isinstance(pm["imhb_count"], int) and pm["imhb_count"] >= 0
        assert 0.0 <= pm["imhb_shielding_ratio"] <= 1.0
        assert isinstance(pm["nonproline_cis_amides"], int)
        assert pm["radius_of_gyration_angstrom"] > 0.0


def test_bounty2_batched_parallel_workers_match_serial_deterministically():
    """Batched evaluation with virtual loss must be bit-for-bit identical between max_workers=1 and max_workers=4."""
    parent = "cyclo(G-F-L-A-V-K)"
    common = {
        "max_depth": 2,
        "iterations": 12,
        "top_k": 5,
        "seed": 19,
        "rollout_mode": "rdkit_3d",
        "selection_policy": "puct",
        "batch_size": 3,
        "num_conformers": 2,
    }
    serial = run_physics_mcts_macrocycle_optimization(parent, max_workers=1, **common)
    parallel = run_physics_mcts_macrocycle_optimization(parent, max_workers=4, **common)

    assert serial["parent_reward"] == parallel["parent_reward"]
    assert serial["total_evaluations"] == parallel["total_evaluations"]
    assert serial["cache_hits"] == parallel["cache_hits"]
    assert serial["pruned_invalid_count"] == parallel["pruned_invalid_count"]
    assert [c["chemical_hash"] for c in serial["top_combinatorial_candidates"]] == [
        c["chemical_hash"] for c in parallel["top_combinatorial_candidates"]
    ]
    assert [c["mcts_reward"] for c in serial["top_combinatorial_candidates"]] == [
        c["mcts_reward"] for c in parallel["top_combinatorial_candidates"]
    ]


def test_bounty2_tobit_ei_gp_surrogate_censoring_and_uncertainty():
    """Tobit-EI GP rollout handles < / > censored assays, filters QC-failed rows, and injects uncertainty."""
    parent = "cyclo(A-F-K-L-G-V)"
    history = [
        {"notation": "cyclo(A-F-K-L-G-V)", "metrics": {"pampa_log_papp": -6.8, "kd_nm": 120.0}},
        {"notation": "cyclo(meA-F-K-L-G-V)", "metrics": {"pampa_log_papp": ">-5.1", "kd_nm": 45.0}},
        {"notation": "cyclo(meA-dF-K-L-meG-V)", "metrics": {"pampa_log_papp": -4.8, "kd_nm": "<10.0"}},
        {
            "notation": "cyclo(A-F-Orn-L-Aib-V)",
            "metrics": {"pampa_log_papp": -5.5, "kd_nm": 28.0},
            "censoring": {"kd_nm": "left"},
        },
        # QC-failed row must be excluded cleanly
        {"notation": "cyclo(A-A-A-A-A-A)", "metrics": {"pampa_log_papp": -1.0, "kd_nm": 0.1}, "qc_status": "failed"},
    ]
    objectives = [
        {"metric": "pampa_log_papp", "direction": "maximize", "weight": 0.6},
        {"metric": "kd_nm", "direction": "minimize", "weight": 0.4},
    ]
    res = run_physics_mcts_macrocycle_optimization(
        parent,
        max_depth=2,
        iterations=12,
        top_k=4,
        seed=11,
        rollout_mode="gp_surrogate",
        selection_policy="puct",
        history_records=history,
        objectives=objectives,
        gp_uncertainty_weight=0.25,
    )
    assert res["rollout_mode"] == "gp_surrogate"
    assert res["active_evaluators"] == ["tobit_ei_gp"]
    assert res["unique_valid_states_explored"] >= 1
    top = res["top_combinatorial_candidates"][0]
    pm = top["physics_metrics"]
    assert "gp_uncertainty_norm" in pm and pm["gp_uncertainty_norm"] >= 0.0
    assert "pampa_log_papp" in pm["per_objective"]
    assert "kd_nm" in pm["per_objective"]
    assert pm["per_objective"]["pampa_log_papp"]["posterior_std"] > 0.0


def test_bounty2_pocket_docking_rollout_on_synthetic_receptor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Pocket-docking rollout executes build_and_dock_pocket_macrocycle inside MCTS leaf evaluation."""
    import importlib.util

    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from peppilot.design import pocket_docking as pd_mod

    pdb_path = _write_synthetic_pocket_pdb(tmp_path / "pocket.pdb")
    targets_path = tmp_path / "targets.json"
    targets_path.write_text(json.dumps({"interactions": [["A", 10, "ASP", "Anionic"]]}), encoding="utf-8")

    parent = "clac-W-F-R-A-L-C@thioether(1,6)"

    # If optional `prolif` is not installed, verify fail-closed error before testing full RDKit docking hook
    if importlib.util.find_spec("prolif") is None:
        with pytest.raises(RuntimeError, match="requires optional dependency `prolif`"):
            run_physics_mcts_macrocycle_optimization(
                parent,
                max_depth=1,
                iterations=5,
                rollout_mode="pocket_docking",
                receptor_path=pdb_path,
            )

        # Plug a real RDKit 3D thioether + receptor VdW clash + Maestro .mae/.sdf dock adapter into build_and_dock_pocket_macrocycle
        rec_raw = Chem.MolFromPDBFile(str(pdb_path), sanitize=False, removeHs=False, proximityBonding=False)
        pt = Chem.GetPeriodicTable()
        conf = rec_raw.GetConformer()
        rec_xyz = np.asarray(
            [[conf.GetAtomPosition(a.GetIdx()).x, conf.GetAtomPosition(a.GetIdx()).y, conf.GetAtomPosition(a.GetIdx()).z] for a in rec_raw.GetAtoms() if a.GetAtomicNum() > 1],
            dtype=np.float64,
        )
        rec_vdw = np.asarray([pt.GetRvdw(a.GetAtomicNum()) for a in rec_raw.GetAtoms() if a.GetAtomicNum() > 1], dtype=np.float64)

        def _rdkit_pocket_dock_without_prolif(
            *,
            notation_or_sequence: str,
            receptor_path: str | Path,
            output_dir: str | Path,
            target_interactions_json: str | Path | None = None,
            candidate_name: str = "candidate",
            optimize_pose: bool = True,
            seed: int = 42,
        ) -> dict:
            mol_base, norm_biln, closure_pos = pd_mod.build_thioether_macrocycle_mol(notation_or_sequence)
            params = AllChem.ETKDGv3()
            params.randomSeed = int(seed)
            params.useMacrocycleTorsions = True
            params.useRandomCoords = True
            cid = AllChem.EmbedMolecule(mol_base, params)
            assert cid >= 0
            AllChem.MMFFOptimizeMolecule(mol_base, mmffVariant="MMFF94s", maxIters=150)
            placed = pd_mod._transform_mol(mol_base, np.eye(3), np.zeros(3))
            clash = pd_mod.receptor_clash_diagnostics(placed, rec_xyz, rec_vdw)
            cis_n = pd_mod.count_nonproline_cis_amides(placed)
            geom_ok = pd_mod.check_intramolecular_geometry_ok(placed)
            out_d = Path(output_dir)
            out_d.mkdir(parents=True, exist_ok=True)
            mae_p = pd_mod.write_maestro_mae(placed, out_d / f"{candidate_name}.mae", sequence=norm_biln, title=candidate_name)
            sdf_p = out_d / f"{candidate_name}.sdf"
            w = Chem.SDWriter(str(sdf_p))
            w.write(placed)
            w.close()
            charged_clashes = max(0, clash["vdw_075_pairs"] - 1)
            return {
                "normalized_biln": norm_biln,
                "closure_cys_position": closure_pos,
                "intramolecular_geometry_ok": geom_ok,
                "cis_amides": cis_n,
                "vdw_clashing_pairs_charged": charged_clashes,
                "prolif_interaction_recall": 0.75,
                "estimated_local_static_score_max40": max(0.0, 30.0 - 10.0 * charged_clashes - 3.0 * cis_n),
                "mae_path": str(mae_p),
                "sdf_path": str(sdf_p),
            }

        monkeypatch.setattr(pd_mod, "build_and_dock_pocket_macrocycle", _rdkit_pocket_dock_without_prolif)

    res = run_physics_mcts_macrocycle_optimization(
        parent,
        max_depth=1,
        iterations=6,
        top_k=3,
        seed=42,
        rollout_mode="pocket_docking",
        selection_policy="puct",
        batch_size=2,
        max_workers=2,
        receptor_path=pdb_path,
        target_interactions_json=targets_path,
        pocket_docking_optimize_pose=False,
        pocket_docking_output_dir=tmp_path / "mcts_dock",
    )
    assert res["rollout_mode"] == "pocket_docking"
    assert res["active_evaluators"] == ["pocket_docking"]
    assert 1 in res["locked_anchors"] and 6 in res["locked_anchors"]
    assert res["unique_valid_states_explored"] >= 1
    top = res["top_combinatorial_candidates"][0]
    pm = top["physics_metrics"]
    assert "estimated_local_static_score_max40" in pm
    assert "vdw_clashing_pairs_charged" in pm
    assert Path(pm["mae_path"]).is_file()
    assert Path(pm["sdf_path"]).is_file()


def test_bounty2_cpmp_rollout_custom_evaluator_and_fail_closed(monkeypatch: pytest.MonkeyPatch):
    """CPMP rollout works with a callable evaluator and fails closed when local CPMP is unconfigured."""
    parent = "cyclo(A-F-L-G-V-W)"

    # 1. Fail-closed when PEPPILOT_CPMP_ROOT is unset and no evaluator callback provided
    monkeypatch.delenv("PEPPILOT_CPMP_ROOT", raising=False)
    with pytest.raises(ToolError, match="CPMP is not configured"):
        run_physics_mcts_macrocycle_optimization(parent, max_depth=1, iterations=5, rollout_mode="cpmp")

    # 2. Custom evaluator callable returns realistic PAMPA log P_app
    def _mock_cpmp(smiles: str) -> dict[str, float]:
        # Mild physical proxy: fewer free N-H characters -> higher passive permeability
        return {"PAMPA": -6.2 + 0.08 * smiles.count("N(C)")}

    res = run_physics_mcts_macrocycle_optimization(
        parent,
        max_depth=2,
        iterations=10,
        top_k=4,
        seed=5,
        rollout_mode="cpmp",
        selection_policy="puct",
        cpmp_evaluator=_mock_cpmp,
    )
    assert res["rollout_mode"] == "cpmp"
    top = res["top_combinatorial_candidates"][0]
    assert -8.0 <= top["physics_metrics"]["predicted_log_papp"] <= -3.5
    assert 0.0 <= top["physics_metrics"]["cpmp_permeability_norm"] <= 1.0


def test_bounty2_hybrid_rollout_combines_rdkit3d_cpmp_and_gp():
    parent = "cyclo(A-F-K-L-G-V)"
    history = [
        {"notation": "cyclo(A-F-K-L-G-V)", "metrics": {"pampa": -6.5}},
        {"notation": "cyclo(meA-dF-K-L-G-V)", "metrics": {"pampa": -5.0}},
    ]
    res = run_physics_mcts_macrocycle_optimization(
        parent,
        max_depth=2,
        iterations=8,
        top_k=3,
        seed=42,
        rollout_mode="hybrid",
        selection_policy="puct",
        num_conformers=2,
        cpmp_evaluator=lambda smi: {"PAMPA": -5.8 + 0.05 * smi.count("N(C)")},
        history_records=history,
        objectives=[{"metric": "pampa", "direction": "maximize", "weight": 1.0}],
    )
    assert res["active_evaluators"] == ["rdkit_3d_etkdg_mmff94s", "cpmp_permeability", "tobit_ei_gp"]
    top_pm = res["top_combinatorial_candidates"][0]["physics_metrics"]
    assert {"rdkit_3d", "cpmp", "gp_surrogate"} <= set(top_pm)


def test_bounty2_fail_closed_invalid_arguments():
    parent = "cyclo(A-F-L-G-V-W)"
    with pytest.raises(ValueError, match="Unsupported rollout_mode"):
        run_physics_mcts_macrocycle_optimization(parent, rollout_mode="magic_oracle")
    with pytest.raises(ValueError, match="Unsupported selection_policy"):
        run_physics_mcts_macrocycle_optimization(parent, selection_policy="random_walk")
    with pytest.raises(ValueError, match="requires receptor_path"):
        run_physics_mcts_macrocycle_optimization(parent, rollout_mode="pocket_docking")
    with pytest.raises(ValueError, match="non-empty history_records"):
        run_physics_mcts_macrocycle_optimization(parent, rollout_mode="gp_surrogate")
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        run_physics_mcts_macrocycle_optimization(parent, batch_size=0)
    with pytest.raises(ValueError, match="max_workers must be >= 1"):
        run_physics_mcts_macrocycle_optimization(parent, max_workers=0)
    with pytest.raises(ValueError, match="No mutable non-anchor positions"):
        run_physics_mcts_macrocycle_optimization("cyclo(A-F-L-G)", fixed_positions=[1, 2, 3, 4])


def test_bounty2_matched_budget_benchmark_runs_cleanly():
    bench = benchmark_mcts_vs_baselines(
        "cyclo(A-F-R-L-G-V)",
        eval_budget=8,
        max_depth=2,
        seed=42,
        num_conformers=1,
        batch_size=2,
        max_workers=2,
    )
    assert bench["matched_candidate_eval_budget"] >= 1
    assert set(bench["methods"]) == {"physics_mcts_puct", "random_search", "greedy_hill_climb"}
    for m_stats in bench["methods"].values():
        assert m_stats["unique_evaluated"] >= 1
        assert 0.0 <= m_stats["best_reward"] <= 1.0
        assert 0.0 <= m_stats["valid_3d_pass_rate"] <= 1.0


def test_bounty2_skill_cli_and_mcp_server_integration(tmp_path: Path):
    """Upgraded mcts-heuristic-explorer CLI & peppilot_mcts_optimize MCP tool expose physics rollouts."""
    script = REPO_ROOT / "skills" / "adapters" / "mcts-heuristic-explorer" / "scripts" / "run.py"
    desc = subprocess.run([sys.executable, str(script), "--describe"], capture_output=True, text=True, check=True, timeout=20)
    meta = json.loads(desc.stdout)
    assert meta["version"] == "2.0.0"
    assert set(meta["rollout_modes"]) == set(SUPPORTED_ROLLOUT_MODES)

    payload = {
        "notation": "cyclo(A-F-L-G-V-K)",
        "rollout_mode": "rdkit_3d",
        "selection_policy": "puct",
        "max_depth": 2,
        "iterations": 8,
        "batch_size": 2,
        "max_workers": 2,
        "num_conformers": 2,
        "top_k": 3,
    }
    proc = subprocess.run(
        [sys.executable, str(script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    out = json.loads(proc.stdout)
    assert out["rollout_mode"] == "rdkit_3d"
    assert out["selection_policy"] == "puct"
    assert len(out["top_combinatorial_candidates"]) >= 1

    # Verify MCP tool call & strict 29-tool count invariant
    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "mcp_ws")
    tools_resp = srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert len(tools_resp["result"]["tools"]) == 29

    call_resp = srv.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "peppilot_mcts_optimize",
                "arguments": {
                    "parent_notation": "cyclo(A-F-L-G-V-K)",
                    "rollout_mode": "rdkit_3d",
                    "selection_policy": "puct",
                    "max_depth": 2,
                    "iterations": 8,
                    "batch_size": 2,
                    "max_workers": 2,
                    "num_conformers": 2,
                    "top_k": 3,
                },
            },
        }
    )
    assert call_resp["result"]["isError"] is False
    mcp_payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert mcp_payload["rollout_mode"] == "rdkit_3d"
    assert mcp_payload["batch_size"] == 2
    assert len(mcp_payload["top_combinatorial_candidates"]) >= 1


def test_bounty2_bounty3_cross_pr_synergy_stapled_and_peptoid():
    """Verify Physics-Rollout MCTS locks RCM staple anchors and avoids proposing N-Me on peptoids."""
    rcm_res = run_physics_mcts_macrocycle_optimization(
        "ac-A-S5-A-A-A-S5-A-nh2@RCM(2,6)",
        max_depth=1,
        iterations=6,
        top_k=3,
        seed=42,
        rollout_mode="rdkit_3d",
        selection_policy="puct",
        num_conformers=1,
    )
    assert rcm_res["locked_anchors"] == [2, 6]
    assert rcm_res["unique_valid_states_explored"] >= 1
    assert all("S5(1,3)" in c["canonical_biln"] for c in rcm_res["top_combinatorial_candidates"])

    pep_res = run_physics_mcts_macrocycle_optimization(
        "cyclo(Nphe-Nleu-Sar-A-V-F)",
        max_depth=1,
        iterations=6,
        top_k=3,
        seed=42,
        rollout_mode="heuristic",
        selection_policy="puct",
    )
    assert pep_res["pruned_invalid_count"] == 0
    assert pep_res["unique_valid_states_explored"] >= 1
