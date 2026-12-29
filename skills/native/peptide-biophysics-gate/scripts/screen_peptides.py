#!/usr/bin/env python3
"""Local zero-dependency biophysical & developability screening gate for peptides/AMPs."""
from __future__ import annotations
import sys as _s, json as _j
if "--describe" in _s.argv:
    print(_j.dumps({"skill": "peptide-biophysics-gate", "status": "ready"}))
    raise SystemExit(0)


import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

# Eisenberg consensus hydrophobicity scale
_EISENBERG: dict[str, float] = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29,
    "Q": -0.85, "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38,
    "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12,
    "S": -0.18, "T": -0.05, "W": 0.81, "Y": 0.26, "V": 1.08,
}

# Boman solubility / protein-binding potential scale (kcal/mol)
_BOMAN: dict[str, float] = {
    "L": -4.92, "I": -4.92, "V": -4.04, "F": -2.98, "M": -2.35,
    "W": -2.33, "A": -1.81, "C": -1.28, "G": -0.94, "Y": 0.14,
    "T": 2.57, "S": 3.40, "H": 4.66, "Q": 5.54, "K": 5.55,
    "N": 6.64, "E": 6.81, "D": 8.72, "R": 14.92, "P": 0.00,
}

_HYDROPHOBIC = frozenset("AILMFWVY")
_AROMATIC = frozenset("FWY")


def _hydrophobic_moment(seq: str, angle_deg: float = 100.0) -> float:
    if not seq:
        return 0.0
    rad = math.radians(angle_deg)
    sx = sum(_EISENBERG.get(aa, 0.0) * math.sin(i * rad) for i, aa in enumerate(seq))
    sy = sum(_EISENBERG.get(aa, 0.0) * math.cos(i * rad) for i, aa in enumerate(seq))
    return math.hypot(sx, sy) / len(seq)


def _longest_hydrophobic_run(seq: str) -> int:
    best = 0
    cur = 0
    for aa in seq:
        if aa in _HYDROPHOBIC:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def evaluate_peptide(
    seq: str,
    *,
    max_trypsin_sites: int = 8,
    max_hemolysis_risk: float = 0.72,
    max_hydrophobic_run: int = 6,
) -> dict[str, Any]:
    s = seq.strip().upper()
    n = max(1, len(s))
    net_charge = sum(1.0 if aa in {"K", "R"} else (-1.0 if aa in {"D", "E"} else (0.1 if aa == "H" else 0.0)) for aa in s)
    mean_h = sum(_EISENBERG.get(aa, 0.0) for aa in s) / n
    mu_h = _hydrophobic_moment(s, 100.0)
    boman = sum(_BOMAN.get(aa, 0.0) for aa in s) / n
    arom_frac = sum(1 for aa in s if aa in _AROMATIC) / n
    cys_count = s.count("C")
    trypsin = sum(1 for i, aa in enumerate(s) if aa in {"K", "R"} and (i + 1 >= n or s[i + 1] != "P"))
    chymotrypsin = sum(1 for i, aa in enumerate(s) if aa in {"F", "W", "Y"} and (i + 1 >= n or s[i + 1] != "P"))
    h_run = _longest_hydrophobic_run(s)

    # Heuristic hemolytic risk proxy (high mean hydrophobicity + high aromaticity + long hydrophobic stretch)
    hemolysis_risk = max(
        0.0,
        min(
            1.0,
            0.35 * max(0.0, mean_h + 0.1)
            + 0.35 * max(0.0, mu_h - 0.35)
            + 0.25 * max(0.0, arom_frac - 0.15) * 2.5
            + 0.08 * max(0, h_run - 3),
        ),
    )

    flags: list[str] = []
    if h_run > max_hydrophobic_run:
        flags.append(f"aggregation_hydrophobic_run={h_run}")
    if hemolysis_risk > max_hemolysis_risk:
        flags.append(f"high_hemolysis_risk={hemolysis_risk:.2f}")
    if trypsin > max_trypsin_sites:
        flags.append(f"protease_labile_trypsin={trypsin}")
    if cys_count % 2 == 1:
        flags.append(f"unpaired_cysteine={cys_count}")
    if net_charge < 1.0:
        flags.append(f"low_cationic_charge={net_charge:.1f}")

    # Composite developability score in [0, 1] favoring balanced cationic amphipathic AMPs
    charge_term = math.exp(-0.5 * ((net_charge - 4.5) / 3.0) ** 2)
    amph_term = math.exp(-0.5 * ((mu_h - 0.45) / 0.25) ** 2)
    protease_pen = max(0.0, 1.0 - 0.06 * trypsin - 0.04 * chymotrypsin)
    dev_score = max(
        0.0,
        min(
            1.0,
            0.35 * charge_term + 0.25 * amph_term + 0.20 * protease_pen + 0.20 * (1.0 - hemolysis_risk),
        ),
    )

    hard_reject = (h_run > max_hydrophobic_run + 1) or (hemolysis_risk > max_hemolysis_risk + 0.12)
    status = "reject" if hard_reject else ("warn" if flags else "pass")
    return {
        "sequence": s,
        "length": len(s),
        "net_charge_ph74": round(net_charge, 2),
        "mean_hydrophobicity": round(mean_h, 4),
        "hydrophobic_moment_100deg": round(mu_h, 4),
        "boman_index": round(boman, 3),
        "aromatic_fraction": round(arom_frac, 4),
        "trypsin_sites": trypsin,
        "chymotrypsin_sites": chymotrypsin,
        "longest_hydrophobic_run": h_run,
        "hemolysis_risk_proxy": round(hemolysis_risk, 4),
        "developability_score": round(dev_score, 4),
        "status": status,
        "flags": flags,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Local CPU peptide biophysical & developability gate")
    parser.add_argument("--input", type=Path, default=None, help="JSON payload file (or read from stdin)")
    args = parser.parse_args()

    raw = args.input.read_text(encoding="utf-8") if args.input is not None else sys.stdin.read()
    data = json.loads(raw)
    cands = data.get("candidates") or []
    max_tryp = int(data.get("max_trypsin_sites", 8))
    max_hemo = float(data.get("max_hemolysis_risk", 0.72))
    max_hrun = int(data.get("max_hydrophobic_run", 6))

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(cands, start=1):
        if isinstance(item, str):
            cid, seq = f"cand_{idx:02d}", item
        else:
            cid = str(item.get("id") or item.get("candidate_id") or f"cand_{idx:02d}")
            seq = str(item.get("sequence") or "")
        ev = evaluate_peptide(
            seq,
            max_trypsin_sites=max_tryp,
            max_hemolysis_risk=max_hemo,
            max_hydrophobic_run=max_hrun,
        )
        results.append({"id": cid, **ev})

    results.sort(key=lambda r: r["developability_score"], reverse=True)
    out = {
        "schema": "peppilot-peptide-biophysics-gate-v1",
        "backend": "local_cpu",
        "total_screened": len(results),
        "passed_ids": [r["id"] for r in results if r["status"] == "pass"],
        "warned_ids": [r["id"] for r in results if r["status"] == "warn"],
        "rejected_ids": [r["id"] for r in results if r["status"] == "reject"],
        "ranked_candidates": results,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
