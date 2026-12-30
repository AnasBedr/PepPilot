#!/usr/bin/env python3
"""Reproducible CycPeptMPDB PAMPA, 4D-MD & MCTS benchmark for Open Research Track #6 (Issue #9).

Evaluates PepPilot's dual-solvent macrocycle chameleonicity engine
(``peppilot.chemistry.chameleonicity``) on public CycPeptMPDB PAMPA subsets using both:
  1. Deterministic CPU RDKit baseline (``rdkit_mmff_dielectric``)
  2. Optional dual-pool GFN2-xTB ALPB backend (``xtb_gfn2_alpb``) when ``xtb`` is installed

Also supports:
  - Automatic correlation against CycPeptMPDB-4D explicit-solvent MD observables when present
  - Stratified per-series reporting (e.g. ``2015_Wang``, ``2015_Ahlbach``, ``2018_Naylor``, ``2006_Rezai_1``)
  - Optional matched-budget MCTS ``chameleonic_3d`` vs Random / Greedy N-methylation rediscovery benchmark

Example
-------
    python examples/benchmark_chameleonicity_pampa.py \\
        --csv /path/to/CycPeptMPDB_Peptide_Assay_PAMPA.csv \\
        --sources 2015_Wang 2015_Ahlbach 2018_Naylor 2006_Rezai_1 \\
        --backends rdkit_mmff_dielectric xtb_gfn2_alpb \\
        --num-conformers 16 --include-hexane --workers 16 \\
        --run-mcts-benchmark --out-json results_track6.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from peppilot.chemistry.chameleonicity import (  # noqa: E402
    benchmark_pampa_correlation,
    load_pampa_dataset,
)
from peppilot.design.mcts_physics import benchmark_mcts_vs_baselines  # noqa: E402


def _fmt(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:+.3f}"
    return str(val)


def main() -> int:
    ap = argparse.ArgumentParser(description="PepPilot Track #6 (Issue #9) Chameleonicity Benchmark")
    ap.add_argument("--csv", required=True, help="Path to CycPeptMPDB PAMPA CSV, CPMP split CSV, or cycpeptmpdb_master.csv.gz")
    ap.add_argument("--sources", nargs="*", default=None, help="Optional list of source_paper / Source names to filter")
    ap.add_argument("--exact-only", action="store_true", help="Filter to is_exact_measurement==1 when column exists")
    ap.add_argument("--deduplicate", action="store_true", help="Deduplicate identical SMILES rows")
    ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument(
        "--backends",
        nargs="+",
        default=["rdkit_mmff_dielectric"],
        choices=["rdkit_mmff_dielectric", "xtb_gfn2_alpb", "auto"],
    )
    ap.add_argument("--num-conformers", type=int, default=16)
    ap.add_argument("--apolar-solvent", default="chcl3", choices=["chcl3", "hexane"])
    ap.add_argument("--include-hexane", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stratify-by", default="source_paper")
    ap.add_argument("--run-mcts-benchmark", action="store_true")
    ap.add_argument("--mcts-parent", default="cyclo(L-F-L-G-V-L)")
    ap.add_argument("--mcts-budget", type=int, default=24)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    records = load_pampa_dataset(
        args.csv,
        max_records=args.max_records,
        source_papers=args.sources,
        exact_only=args.exact_only,
        deduplicate_smiles=args.deduplicate,
    )
    print(f"Loaded {len(records)} PAMPA records from {args.csv}")

    report: dict[str, Any] = {
        "csv": str(args.csv),
        "n_loaded": len(records),
        "sources": args.sources,
        "num_conformers": args.num_conformers,
        "apolar_solvent": args.apolar_solvent,
        "include_hexane": args.include_hexane,
        "xtb_available": shutil.which("xtb") is not None,
        "backends": {},
    }

    for bk in args.backends:
        if bk == "xtb_gfn2_alpb" and shutil.which("xtb") is None:
            print(f"[skip] backend={bk}: 'xtb' binary not found on PATH")
            continue
        t0 = time.perf_counter()
        res = benchmark_pampa_correlation(
            records,
            metric="3d_psa_closed_A2",
            num_conformers=args.num_conformers,
            backend=bk,
            apolar_solvent=args.apolar_solvent,
            include_hexane=args.include_hexane,
            max_workers=args.workers,
            stratify_by=args.stratify_by if any(args.stratify_by in r for r in records) else None,
        )
        res["wall_time_sec"] = round(time.perf_counter() - t0, 2)
        report["backends"][bk] = res
        print(f"\n=== Backend: {bk} (n_scored={res['n_scored']}/{res['n_records']}, {res['wall_time_sec']}s) ===")
        for mname, st in res["all_metrics_summary"].items():
            print(f"  {mname:44s} n={st['n']:4d}  rho={_fmt(st['spearman_rho'])}  r={_fmt(st['pearson_r'])}  R2={st['r2']}")
        if "md_4d_validation" in res:
            print("  --- Explicit-Solvent 4D-MD Validation ---")
            for k, st in res["md_4d_validation"].items():
                print(f"  {k:44s} n={st['n']:4d}  rho={_fmt(st['spearman_rho'])}  r={_fmt(st['pearson_r'])}  R2={st['r2']}")

    if args.run_mcts_benchmark:
        print(f"\n=== Matched-Budget MCTS (chameleonic_3d) on {args.mcts_parent} (budget={args.mcts_budget}) ===")
        mcts_bench = benchmark_mcts_vs_baselines(
            args.mcts_parent,
            eval_budget=args.mcts_budget,
            max_depth=3,
            num_conformers=4,
            batch_size=2,
            max_workers=min(4, args.workers),
            rollout_mode="chameleonic_3d",
            seed=42,
        )
        report["mcts_chameleonic_3d_benchmark"] = mcts_bench
        for name, m in mcts_bench["methods"].items():
            print(
                f"  {name:20s}: best={m['best_reward']:.4f} (delta={m['delta_vs_parent']:+.4f}) "
                f"top3={m['mean_top3_reward']:.4f} best_biln={m['best_candidate_biln']}"
            )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWrote benchmark report to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
