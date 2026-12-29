#!/usr/bin/env python3
"""Executable Heavy-CLI entrypoint for 3D pocket macrocycle construction & pose optimization."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from peppilot.design.pocket_docking import (
    build_and_dock_pocket_macrocycle,
    build_thioether_macrocycle_mol,
)


def describe() -> dict:
    return {
        "skill_id": "pocket-macrocycle-docking",
        "tier": "native-engine",
        "engine_module": "peppilot.design.pocket_docking",
        "inputs": {
            "sequence": "Peptide sequence or BILN (supports dX, meX, internal Cys lariat)",
            "receptor_path": "Optional receptor .mae or .pdb path for 3D pocket pose optimization",
            "target_interactions_json": "Optional target_interactions.json path",
            "output_dir": "Output directory for .sdf / .mae artifacts",
            "optimize_pose": "Boolean (default true when receptor_path is supplied)",
            "seed": "Integer random seed (default 42)",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="3D thioether/lariat macrocycle builder & pocket pose optimizer")
    ap.add_argument("--describe", action="store_true")
    args = ap.parse_args()
    if args.describe:
        print(json.dumps(describe(), indent=2))
        return 0

    payload = json.loads(sys.stdin.read() or "{}")
    seq = str(payload.get("sequence") or "W-dF-N-R-Y-W-S-C")
    rec = payload.get("receptor_path")
    out_dir = Path(payload.get("output_dir") or ".peppilot_workspace/pocket_macrocycle")
    out_dir.mkdir(parents=True, exist_ok=True)

    if rec:
        tgt_json = payload.get("target_interactions_json")
        target_data = json.loads(Path(tgt_json).read_text(encoding="utf-8")) if tgt_json else {}
        res = build_and_dock_pocket_macrocycle(
            sequence=seq,
            receptor_path=Path(rec),
            target_data=target_data,
            output_dir=out_dir,
            candidate_name=str(payload.get("candidate_name") or "cand_1"),
            optimize_pose=bool(payload.get("optimize_pose", True)),
            seed=int(payload.get("seed", 42)),
        )
        print(json.dumps(res, indent=2))
        return 0

    mol, meta = build_thioether_macrocycle_mol(seq, num_confs=4, seed=int(payload.get("seed", 42)))
    from rdkit import Chem

    sdf_path = out_dir / "macrocycle_3d.sdf"
    w = Chem.SDWriter(str(sdf_path))
    w.write(mol, confId=0)
    w.close()
    print(json.dumps({"status": "ok", "sdf_path": str(sdf_path), **meta}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
