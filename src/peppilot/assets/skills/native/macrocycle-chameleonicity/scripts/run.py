#!/usr/bin/env python3
"""Heavy-CLI entrypoint for the macrocycle chameleonicity & dual-solvent 3D-PSA engine."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _describe() -> dict:
    return {
        "skill": "macrocycle-chameleonicity",
        "version": "1.1.0",
        "actions": ["chameleonicity", "benchmark_pampa"],
        "inputs": [
            "smiles",
            "num_conformers",
            "energy_window_kcal",
            "random_seed",
            "backend",
            "apolar_solvent",
            "include_hexane",
            "csv_path",
            "metric",
            "metrics",
            "max_records",
            "max_workers",
            "stratify_by",
            "source_papers",
            "exact_only",
            "deduplicate_smiles",
        ],
        "backends": ["rdkit_mmff_dielectric", "xtb_gfn2_alpb", "auto"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="PepPilot Macrocycle Chameleonicity & Dual-Solvent 3D-PSA Skill")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps(_describe()))
        return 0

    try:
        payload = (
            json.loads(Path(args.input).read_text(encoding="utf-8"))
            if args.input
            else json.loads(sys.stdin.read() or "{}")
        )
        act = str(payload.get("action", "chameleonicity")).strip().lower()
        if act == "chameleonicity":
            from peppilot.chemistry.chameleonicity import compute_macrocycle_chameleonicity

            out = compute_macrocycle_chameleonicity(
                payload.get("smiles", payload.get("isomeric_smiles", "")),
                num_conformers=int(payload.get("num_conformers", 16)),
                energy_window_kcal=float(payload.get("energy_window_kcal", 5.0)),
                random_seed=int(payload.get("random_seed", 20260401)),
                backend=str(payload.get("backend", "rdkit_mmff_dielectric")),
                apolar_solvent=str(payload.get("apolar_solvent", "chcl3")),
                include_hexane=bool(payload.get("include_hexane", False)),
            )
        elif act == "benchmark_pampa":
            from peppilot.chemistry.chameleonicity import benchmark_pampa_correlation, load_pampa_dataset

            if "records" in payload:
                src = payload["records"]
            else:
                csv_path = payload.get("csv_path")
                if not csv_path:
                    raise ValueError("benchmark_pampa requires 'csv_path' or 'records'.")
                src = load_pampa_dataset(
                    csv_path,
                    max_records=payload.get("max_records"),
                    source_papers=payload.get("source_papers"),
                    exact_only=bool(payload.get("exact_only", False)),
                    deduplicate_smiles=bool(payload.get("deduplicate_smiles", False)),
                )
            out = benchmark_pampa_correlation(
                src,
                metric=str(payload.get("metric", "delta_3d_psa_A2")),
                metrics=payload.get("metrics"),
                num_conformers=int(payload.get("num_conformers", 8)),
                energy_window_kcal=float(payload.get("energy_window_kcal", 5.0)),
                random_seed=int(payload.get("random_seed", 20260401)),
                backend=str(payload.get("backend", "rdkit_mmff_dielectric")),
                apolar_solvent=str(payload.get("apolar_solvent", "chcl3")),
                include_hexane=bool(payload.get("include_hexane", False)),
                max_workers=int(payload.get("max_workers", 1)),
                stratify_by=payload.get("stratify_by"),
            )
        else:
            raise ValueError(f"Unsupported action: {act}")
    except Exception as exc:  # fail-closed error payload with non-zero exit
        print(json.dumps({"status": "error", "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False))
        return 1

    print(json.dumps(out, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
