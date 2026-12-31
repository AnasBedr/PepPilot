#!/usr/bin/env python3
"""Reproducible Linux verification script for PepPilot Track #7 (Issue #10).

Executes real (non-mocked) physics pipelines:
1. OpenFF Sage (openff-2.2.0) + Interchange parameterization (NAGL -> AM1-BCC fallback),
   OpenMM XML & GROMACS export, formal charge conservation verification,
   OpenMM L-BFGS energy minimization, and Stage-2 conformer_geometry/1.0 validation on
   PR #4's non-canonical cyclic/stapled/peptoid benchmark peptides:
   - ``ac-A-S5-A-A-A-S5-A-nh2@RCM(2,6)`` (RCM_S5_S5 all-hydrocarbon staple)
   - ``cyclo(Nphe-Nleu-Sar-A-V-F)`` (PEPTOID_BACKBONE cyclic peptoid)
   - ``ac-G-C-A-R-A-C-G-nh2@BTA(2,6)`` (BTA_CYS2 methylene bis-thioacetal)
2. Real Psi4 HF/6-31G* multi-conformer (2-conformer) 2-stage RESP + full 360-deg
   1D torsion-scan sign-off audit on the capped ``BTA_CYS2`` local model
   (bis(methylthio)methane), verified end-to-end by ``validate_qm_resp_signoff_manifest()``
   and ``promote_qm_resp_signoff_manifest()``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

from peppilot.engines.openff_parameterizer import (
    DEFAULT_OPENFF_FORCEFIELD,
    minimize_openff_openmm_system,
    parameterize_peptide_with_openff,
    probe_openff_stack,
    promote_qm_resp_signoff_manifest,
    run_multiconformer_qm_resp_signoff,
    validate_qm_resp_signoff_manifest,
)

BENCHMARK_PEPTIDES: list[dict[str, str]] = [
    {
        "id": "rcm_s5_s5_stapled",
        "bundle": "RCM_S5_S5",
        "notation": "ac-A-S5-A-A-A-S5-A-nh2@RCM(2,6)",
    },
    {
        "id": "peptoid_macrocycle",
        "bundle": "PEPTOID_BACKBONE",
        "notation": "cyclo(Nphe-Nleu-Sar-A-V-F)",
    },
    {
        "id": "bta_cys2_thioacetal",
        "bundle": "BTA_CYS2",
        "notation": "ac-G-C-A-R-A-C-G-nh2@BTA(2,6)",
    },
]


def run_verification(
    work_dir: Path,
    *,
    report_path: Path,
    forcefield: str = DEFAULT_OPENFF_FORCEFIELD,
    charge_method: str = "nagl",
    qm_bundle: str = "BTA_CYS2",
    qm_method: str = "HF/6-31G*",
    qm_conformers: int = 2,
    num_threads: int = 2,
    skip_qm: bool = False,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    stack = probe_openff_stack()
    # Populate runtime module __version__ strings for conda-forge packages without .dist-info
    runtime_versions = {
        k: (None if v == "0.0.0" else v)
        for k, v in dict(stack.get("versions") or {}).items()
    }
    for key, mod_name in (
        ("rdkit", "rdkit"),
        ("openmm", "openmm"),
        ("openff_toolkit", "openff.toolkit"),
        ("openff_interchange", "openff.interchange"),
        ("openff_forcefields", "openff.forcefields"),
        ("openff_nagl", "openff.nagl"),
        ("psi4", "psi4"),
    ):
        try:
            mod = __import__(mod_name, fromlist=["__version__"])
            ver = getattr(mod, "__version__", None)
            if isinstance(ver, str) and ver.strip() and ver.strip() != "0.0.0":
                runtime_versions[key] = ver.strip()
        except Exception:  # noqa: BLE001
            pass
    stack["versions"] = runtime_versions

    peptide_reports: list[dict[str, Any]] = []
    for case in BENCHMARK_PEPTIDES:
        t0 = time.perf_counter()
        case_dir = work_dir / "openff_peptides" / case["id"]
        param = parameterize_peptide_with_openff(
            case["notation"],
            output_dir=case_dir,
            forcefield=forcefield,
            charge_method=charge_method,
            export_formats=("openmm_xml", "gromacs"),
            seed=42,
        )
        t_param = time.perf_counter() - t0

        t1 = time.perf_counter()
        minim = minimize_openff_openmm_system(
            case_dir,
            max_iterations=500,
            tolerance_kj_mol_nm=10.0,
            platform_name="CPU",
            run_stage2_validator=True,
        )
        t_min = time.perf_counter() - t1

        provisional_check = validate_qm_resp_signoff_manifest(param, root_dir=case_dir)
        peptide_reports.append({
            "id": case["id"],
            "expected_bundle": case["bundle"],
            "notation": case["notation"],
            "inferred_parameter_bundles": param["inferred_parameter_bundles"],
            "isomeric_smiles": param["isomeric_smiles"],
            "atom_count": param["atom_count"],
            "forcefield": param["forcefield"],
            "charge_method_requested": param["charge_method_requested"],
            "charge_method_used": param["charge_method_used"],
            "expected_formal_charge_e": param["expected_formal_charge_e"],
            "partial_charge_sum_e": round(float(param["partial_charge_sum_e"]), 8),
            "charge_conservation_delta_e": round(
                abs(float(param["partial_charge_sum_e"]) - float(param["expected_formal_charge_e"])), 10
            ),
            "exported_charge_verification": param["charge_provenance"]["exported_charge_verification"],
            "exported_artifacts": sorted(param["artifacts"].keys()),
            "approved": param["approved"],
            "provisional_eligible_for_approval": provisional_check["eligible_for_approval"],
            "parameterization_seconds": round(t_param, 2),
            "openmm_minimization": {
                "ok": minim["ok"],
                "platform_used": minim["platform_used"],
                "initial_energy_kj_mol": minim["initial_energy_kj_mol"],
                "final_energy_kj_mol": minim["final_energy_kj_mol"],
                "delta_energy_kj_mol": minim["delta_energy_kj_mol"],
                "initial_max_force_kj_mol_nm": minim["initial_max_force_kj_mol_nm"],
                "final_max_force_kj_mol_nm": minim["final_max_force_kj_mol_nm"],
                "nan_coordinate_count": minim["nan_coordinate_count"],
                "heavy_atom_rmsd_angstrom": minim["heavy_atom_rmsd_angstrom"],
                "stage2_conformer_geometry": minim["stage2_conformer_geometry"],
                "minimization_seconds": round(t_min, 2),
            },
        })

    qm_report: dict[str, Any] | None = None
    if not skip_qm:
        t_qm0 = time.perf_counter()
        qm_dir = work_dir / "qm_resp_signoff" / qm_bundle.lower()
        signoff = run_multiconformer_qm_resp_signoff(
            qm_bundle,
            output_dir=qm_dir,
            qm_method=qm_method,
            conformer_count=qm_conformers,
            num_threads=num_threads,
            seed=42,
            promote_approved=False,
        )
        promoted = promote_qm_resp_signoff_manifest(
            signoff,
            root_dir=qm_dir,
            reviewer="track7_automated_verification",
        )
        promoted_check = validate_qm_resp_signoff_manifest(promoted, root_dir=qm_dir)
        t_qm = time.perf_counter() - t_qm0
        qm_report = {
            "bundle_id": signoff["bundle_id"],
            "model_name": signoff["model_name"],
            "smiles": signoff["smiles"],
            "qm_method": signoff["qm_method"],
            "psi4_version": signoff["psi4_version"],
            "conformer_count": signoff["conformer_count"],
            "conformer_summaries": signoff["conformer_summaries"],
            "expected_formal_charge_e": signoff["expected_formal_charge_e"],
            "partial_charge_sum_e": round(float(signoff["partial_charge_sum_e"]), 10),
            "charge_conservation_delta_e": round(float(signoff["charge_conservation_delta_e"]), 12),
            "resp_esp_rrms": signoff["resp_esp_rrms"],
            "resp_esp_rmse_kcal_mol_e": signoff["resp_esp_rmse_kcal_mol_e"],
            "resp_atoms": signoff["resp_atoms"],
            "torsion_scan_verified": signoff["torsion_scan_verified"],
            "torsion_barrier_kcal_mol": signoff["torsion_barrier_kcal_mol"],
            "torsion_fourier_fit": signoff["torsion_fourier_fit"],
            "artifact_count": len(signoff["artifacts"]),
            "default_approved": signoff["approved"],
            "eligible_for_approval": signoff["signoff_validation"]["eligible_for_approval"],
            "promoted_approved": promoted["approved"],
            "promoted_validation_ok": promoted_check["ok"],
            "qm_resp_seconds": round(t_qm, 2),
        }

    all_peptides_ok = all(
        r["openmm_minimization"]["ok"]
        and r["openmm_minimization"]["delta_energy_kj_mol"] < 0.0
        and r["openmm_minimization"]["stage2_conformer_geometry"]["passed"]
        and r["approved"] is False
        and r["provisional_eligible_for_approval"] is False
        for r in peptide_reports
    )
    qm_ok = True if qm_report is None else bool(
        qm_report["default_approved"] is False
        and qm_report["eligible_for_approval"] is True
        and qm_report["promoted_approved"] is True
        and qm_report["promoted_validation_ok"] is True
    )

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "stack": stack,
        },
        "all_checks_passed": bool(all_peptides_ok and qm_ok),
        "openff_openmm_peptides": peptide_reports,
        "qm_resp_signoff": qm_report,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track #7 OpenFF/OpenMM + Psi4 QM/RESP verification.")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/peppilot_track7_verify"))
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(__file__).resolve().parent / "verification_report.json",
    )
    parser.add_argument("--forcefield", default=DEFAULT_OPENFF_FORCEFIELD)
    parser.add_argument("--charge-method", default="nagl", choices=["nagl", "am1bcc"])
    parser.add_argument("--qm-bundle", default="BTA_CYS2")
    parser.add_argument("--qm-method", default="HF/6-31G*")
    parser.add_argument("--qm-conformers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-qm", action="store_true")
    args = parser.parse_args()

    report = run_verification(
        args.work_dir,
        report_path=args.report,
        forcefield=args.forcefield,
        charge_method=args.charge_method,
        qm_bundle=args.qm_bundle,
        qm_method=args.qm_method,
        qm_conformers=args.qm_conformers,
        num_threads=args.threads,
        skip_qm=args.skip_qm,
    )
    print(json.dumps({
        "all_checks_passed": report["all_checks_passed"],
        "peptides": [
            {
                "id": p["id"],
                "charge_method_used": p["charge_method_used"],
                "charge_delta_e": p["charge_conservation_delta_e"],
                "delta_e_kj_mol": p["openmm_minimization"]["delta_energy_kj_mol"],
                "stage2_passed": p["openmm_minimization"]["stage2_conformer_geometry"]["passed"],
            }
            for p in report["openff_openmm_peptides"]
        ],
        "qm_resp": None if report["qm_resp_signoff"] is None else {
            "bundle_id": report["qm_resp_signoff"]["bundle_id"],
            "esp_rrms": report["qm_resp_signoff"]["resp_esp_rrms"],
            "charge_delta_e": report["qm_resp_signoff"]["charge_conservation_delta_e"],
            "torsion_barrier_kcal_mol": report["qm_resp_signoff"]["torsion_barrier_kcal_mol"],
            "eligible_for_approval": report["qm_resp_signoff"]["eligible_for_approval"],
            "promoted_validation_ok": report["qm_resp_signoff"]["promoted_validation_ok"],
        },
        "report_path": str(args.report),
    }, indent=2))
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
