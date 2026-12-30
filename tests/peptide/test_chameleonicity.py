"""Offline unit tests for Issue #9 / Track #6: macrocycle chameleonicity & dual-solvent 3D-PSA engine."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from peppilot.chemistry.chameleonicity import (
    benchmark_pampa_correlation,
    compute_chameleonicity,
    compute_macrocycle_chameleonicity,
    load_pampa_dataset,
    score_chameleonicity_physics,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

CYCLO_HEXAPEPTIDE = "C[C@@H]1NC(=O)[C@H](C)NC(=O)[C@H](C)NC(=O)[C@H](C)NC(=O)[C@H](C)NC(=O)[C@H](C)NC1=O"
CYCLO_NME_HEXAPEPTIDE = (
    "C[C@@H]1N(C)C(=O)[C@H](C)N(C)C(=O)[C@H](C)N(C)C(=O)[C@H](C)N(C)C(=O)[C@H](C)N(C)C(=O)[C@H](C)N(C)C1=O"
)


def test_dual_solvent_baseline_is_deterministic_and_cached():
    out1 = compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, num_conformers=4)
    out2 = compute_chameleonicity(CYCLO_HEXAPEPTIDE, num_conformers=4)
    assert out1 == out2  # exact bit-for-bit determinism (canonical SMILES + fixed seed)

    assert out1["status"] == "ok"
    assert out1["tool"] == "compute_macrocycle_chameleonicity"
    assert out1["backend"] == "rdkit-mmff94-dielectric"
    assert out1["apolar_solvent"] == "chcl3"
    assert out1["is_macrocycle"] is True
    assert out1["largest_ring_size"] == 18
    assert out1["3d_psa_open_A2"] > 0.0
    assert out1["3d_psa_closed_A2"] > 0.0
    assert math.isclose(out1["delta_3d_psa_A2"], out1["3d_psa_open_A2"] - out1["3d_psa_closed_A2"], abs_tol=0.011)
    assert 0 <= out1["imhb_switch_count"] <= out1["ensemble"]["num_scored_open"]
    assert 0.0 <= out1["imhb_switch_ratio"] <= 1.0
    assert out1["imhb_count_open_mean"] >= 0.0
    assert out1["imhb_count_closed_mean"] >= 0.0
    assert out1["radius_of_gyration_open_A"] > 2.0
    assert out1["radius_of_gyration_closed_A"] > 2.0
    assert out1["hexane_3d_psa_A2"] is None

    score = out1["physics_score"]
    assert 0.0 <= score["chameleonicity_proxy_score"] <= 1.0
    assert 0.0 <= score["f_delta_3d_psa"] <= 1.0
    assert 0.0 <= score["f_closed_psa_shielding"] <= 1.0
    assert 0.85 <= score["f_imhb"] <= 1.0
    assert out1["evidence_id"].startswith("calculation:sha256:")


def test_hexane_phase_and_nme_chemotype():
    plain = compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, num_conformers=4, include_hexane=True)
    assert plain["hexane_3d_psa_A2"] is not None
    assert math.isclose(
        plain["delta_3d_psa_water_minus_hexane_A2"],
        plain["3d_psa_open_A2"] - plain["hexane_3d_psa_A2"],
        abs_tol=0.011,
    )
    assert plain["closed_state_boltzmann"]["imhb_max"] >= 0

    nme = compute_macrocycle_chameleonicity(CYCLO_NME_HEXAPEPTIDE, num_conformers=4, apolar_solvent="hexane")
    assert nme["apolar_solvent"] == "hexane"
    assert nme["is_macrocycle"] is True
    assert nme["3d_psa_closed_A2"] > 0.0
    # N-methylated scaffold has no amide NH donors; IMHB switch count must stay 0
    assert nme["imhb_switch_count"] == 0
    assert nme["imhb_count_closed_mean"] == 0.0


def test_invalid_chemistry_and_arguments_fail_closed():
    for bad in ["", "   ", "not_a_smiles", "CCO.CCO", None, 123]:
        with pytest.raises(ValueError):
            compute_macrocycle_chameleonicity(bad)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, num_conformers=0)
    with pytest.raises(ValueError):
        compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, num_conformers=10_000)
    with pytest.raises(ValueError):
        compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, energy_window_kcal=float("nan"))
    with pytest.raises(ValueError):
        compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, backend="magic_quantum")
    with pytest.raises(ValueError):
        compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, apolar_solvent="toluene")
    with pytest.raises(ValueError):
        compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, random_seed=0)


def test_optional_xtb_backend_and_fail_closed_when_missing(monkeypatch):
    if shutil.which("xtb") is None:
        with pytest.raises(RuntimeError, match="xtb"):
            compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, num_conformers=2, backend="xtb_gfn2_alpb")
        return

    # Explicit xtb backend runs GFN2-xTB ALPB on the shared conformer pool
    out = compute_macrocycle_chameleonicity(
        CYCLO_HEXAPEPTIDE,
        num_conformers=2,
        backend="xtb_gfn2_alpb",
        include_hexane=True,
    )
    assert out["backend"] == "xtb-gfn2-alpb"
    assert out["ensemble"]["num_scored_open"] >= 1
    assert out["ensemble"]["num_scored_closed"] >= 1
    assert 0 <= out["imhb_switch_count"] <= out["ensemble"]["num_scored_open"]
    assert out["3d_psa_open_A2"] > 0.0
    assert out["hexane_3d_psa_A2"] is not None

    # "auto" prefers xtb when present
    auto_out = compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, num_conformers=2, backend="auto")
    assert auto_out["backend"] == "xtb-gfn2-alpb"

    # If xtb is hidden from PATH, explicit xtb backend must fail closed; auto falls back cleanly
    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None if name == "xtb" else real_which(name, *a, **k))
    with pytest.raises(RuntimeError, match="xtb"):
        compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, num_conformers=2, backend="xtb_gfn2_alpb")
    fallback = compute_macrocycle_chameleonicity(CYCLO_HEXAPEPTIDE, num_conformers=2, backend="auto", random_seed=7)
    assert fallback["backend"] == "rdkit-mmff94-dielectric"


def test_physics_proxy_score_monotone_and_capped():
    base = {
        "delta_3d_psa_A2": 20.0,
        "3d_psa_closed_A2": 110.0,
        "imhb_max_closed": 3,
    }
    good = score_chameleonicity_physics(base)
    worse_delta = score_chameleonicity_physics({**base, "delta_3d_psa_A2": 5.0})
    worse_shield = score_chameleonicity_physics({**base, "3d_psa_closed_A2": 200.0})
    assert 0.0 <= worse_delta["chameleonicity_proxy_score"] < good["chameleonicity_proxy_score"] <= 1.0
    assert 0.0 <= worse_shield["chameleonicity_proxy_score"] < good["chameleonicity_proxy_score"] <= 1.0


def test_pampa_loader_and_benchmark_correlation(tmp_path: Path):
    csv_path = tmp_path / "pampa.csv"
    csv_path.write_text(
        "smiles,y\n"
        f"{CYCLO_HEXAPEPTIDE},-6.0\n"
        f"{CYCLO_NME_HEXAPEPTIDE},-5.0\n",
        encoding="utf-8",
    )
    recs = load_pampa_dataset(csv_path)
    assert len(recs) == 2
    assert recs[0]["pampa_log_papp"] == -6.0

    # Also exercise the CycPeptMPDB assay header schema
    assay = tmp_path / "assay.csv"
    assay.write_text(
        "CycPeptMPDB_ID,SMILES,PAMPA\n"
        f"1,{CYCLO_HEXAPEPTIDE},-6.6\n"
        "2,bad_smiles,-5.0\n",
        encoding="utf-8",
    )
    recs2 = load_pampa_dataset(assay)
    assert len(recs2) == 2 and recs2[0]["id"] == "1"

    res = benchmark_pampa_correlation(recs, num_conformers=2, metric="3d_psa_closed_A2")
    assert res["n_records"] == 2
    assert res["n_scored"] >= 1
    assert res["n_failed"] == len(recs) - res["n_scored"]

    # Invalid SMILES rows are counted as failed, never crashing the benchmark
    res_bad = benchmark_pampa_correlation(
        [{"smiles": "not_a_smiles", "pampa_log_papp": -6.0}], num_conformers=2
    )
    assert res_bad["n_scored"] == 0
    assert res_bad["n_failed"] == 1
    assert res_bad["spearman_rho"] is None


def test_chameleonicity_skill_cli_contract():
    for base in (
        REPO_ROOT / "skills" / "native" / "macrocycle-chameleonicity" / "scripts" / "run.py",
        REPO_ROOT / "src" / "peppilot" / "assets" / "skills" / "native" / "macrocycle-chameleonicity" / "scripts" / "run.py",
    ):
        desc = subprocess.run([sys.executable, str(base), "--describe"], capture_output=True, text=True, timeout=30)
        assert desc.returncode == 0, desc.stderr
        meta = json.loads(desc.stdout)
        assert meta["skill"] == "macrocycle-chameleonicity"
        assert "chameleonicity" in meta["actions"]

    run = subprocess.run(
        [sys.executable, str(REPO_ROOT / "skills" / "native" / "macrocycle-chameleonicity" / "scripts" / "run.py")],
        input=json.dumps({"smiles": CYCLO_HEXAPEPTIDE, "num_conformers": 2}),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    assert out["status"] == "ok"
    assert out["3d_psa_open_A2"] > 0.0

    bad = subprocess.run(
        [sys.executable, str(REPO_ROOT / "skills" / "native" / "macrocycle-chameleonicity" / "scripts" / "run.py")],
        input=json.dumps({"smiles": "not_a_smiles"}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert bad.returncode == 1
    assert json.loads(bad.stdout)["status"] == "error"


def test_mcts_chameleonic_3d_rollout_smoke():
    from peppilot.design.mcts_physics import (
        SUPPORTED_ROLLOUT_MODES,
        evaluate_chameleonic_3d_physics,
        run_physics_mcts_macrocycle_optimization,
    )
    from peppilot.chemistry.notation import parse_notation

    assert "chameleonic_3d" in SUPPORTED_ROLLOUT_MODES
    comp = parse_notation("cyclo(A-F-L-G-V-K)", verify_rdkit=True)
    ev = evaluate_chameleonic_3d_physics(comp, seed=7, num_conformers=2)
    assert 0.0 <= ev["chameleonic_reward"] <= 1.0
    assert "delta_3d_psa_A2" in ev
    assert "imhb_switch_count" in ev

    res = run_physics_mcts_macrocycle_optimization(
        "cyclo(A-F-L-G-V-K)",
        max_depth=1,
        iterations=5,
        rollout_mode="chameleonic_3d",
        selection_policy="puct",
        seed=7,
        num_conformers=2,
    )
    assert res["rollout_mode"] == "chameleonic_3d"
    assert res["active_evaluators"] == ["chameleonic_3d_psa"]
    assert len(res["top_combinatorial_candidates"]) >= 1
    assert all("delta_3d_psa_A2" in c["physics_metrics"] for c in res["top_combinatorial_candidates"])
