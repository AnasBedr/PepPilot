#!/usr/bin/env python3
"""Executable Heavy-CLI entrypoint for TBMB/TATA bicyclic scaffold audit, RESP readiness & docking spec."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from peppilot.chemistry.notation import parse_notation
from peppilot.design.generators import detect_crosslink_anchors
from peppilot.jobs.catalog import catalog


def describe() -> dict:
    return {
        "skill_id": "tbmb-bicyclic-docking",
        "tier": "native-engine",
        "engine_modules": [
            "peppilot.engines.tbmb_bicyclic_docking",
            "peppilot.engines.tbmb_parameter_source",
            "peppilot.engines.tbmb_md_build",
            "peppilot.engines.tbmb_md_minimize",
            "peppilot.engines.tbmb_md_equilibrate",
            "peppilot.engines.tbmb_md_production",
        ],
        "registered_engine_stages": [
            "prepare_receptor",
            "parameterize_tbmb_scaffold",
            "detect_pockets",
            "diffdock_screen",
            "relax_complexes",
            "vina_refine",
            "tbmb_md_production",
        ],
        "inputs": {
            "notation": "3-arm bicyclic BILN string (e.g. ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16))",
            "retain_chains": "Receptor polymer chains to retain during PDBFixer cleanup (default ['A'])",
            "pH": "Physiological pH (default 7.4)",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="TBMB bicyclic scaffold & docking/MD contract engine")
    ap.add_argument("--describe", action="store_true")
    args = ap.parse_args()
    if args.describe:
        print(json.dumps(describe(), indent=2))
        return 0

    payload = json.loads(sys.stdin.read() or "{}")
    notation = str(payload.get("notation") or "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)")
    chains = list(payload.get("retain_chains") or ["A"])
    ph = float(payload.get("pH", 7.4))

    spec = parse_notation(notation, pH=ph)
    anchors = sorted(detect_crosslink_anchors(spec))
    repo_root = Path(__file__).resolve().parents[4]
    tbmb_engines = [
        r for r in catalog(repo_root) if "tbmb" in r["source"] or r["name"] in {"detect_pockets", "diffdock_screen", "vina_refine"}
    ]

    loop_lengths = [anchors[1] - anchors[0] - 1, anchors[2] - anchors[1] - 1] if len(anchors) == 3 else []
    anchor_aas = [spec.monomers[p - 1].base_aa for p in anchors if 1 <= p <= spec.length]

    print(
        json.dumps(
            {
                "status": "ok",
                "canonical_biln": spec.canonical_biln,
                "canonical_helm": spec.canonical_helm,
                "chemical_hash": spec.chemical_hash,
                "topology_type": spec.topology_class,
                "locked_anchor_positions": anchors,
                "bicyclic_loop_residue_counts": loop_lengths,
                "physiological_net_charge": spec.total_charge,
                "amber_resp_template_mode": "3x_Met_sulfonium_MSU_TMB (+3 core)"
                if "M" in anchor_aas
                else "3x_Cys_thioether_TMB (neutral core)",
                "retain_chains_policy": chains,
                "hash_pinned_docking_engines": [{"name": e["name"], "sha256": e["source_sha256"][:16]} for e in tbmb_engines],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
