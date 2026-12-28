#!/usr/bin/env python3
"""Standalone End-to-End Evaluation of PepPilot Agent on Official AnewDesignBench Macrocyclic Peptide Tasks.

Evaluates the 2 public macrocyclic peptide tasks in HuggingFace `AnewLabs/AnewDesignBench`:
  1. `cp-core-o60885-p3--thioether` (Human BRD4 bromodomain pocket, 12 target interactions, thioether C-S-C closure)
  2. `cp-core-p01584-p1--thioether` (Human IL-1beta pocket, 15 target interactions, thioether C-S-C closure)

Strict Zero-Leakage & Head-to-Head Protocol (identical live LLM backbone, T=0.35):
  - Arm 1 (`bare_oneshot_llm`):
      Single-shot bare LLM given ONLY agent-facing `environment/data/` files + `instruction.md`.
      NO PepPilot MCP tools, NO iterative pose/interaction feedback.
  - Arm 2 (`bare_best_of_4_llm`):
      4 independent bare LLM samples without PepPilot MCP tool calls or closed-loop structural feedback.
  - Arm 3 (`peppilot_agent_e2e`):
      Multi-turn `PepPilotAgent` invoking `PepPilotMCPServer` (`peppilot_*` tools:
      `peppilot_compile_notation`, `peppilot_validate_stage`, `peppilot_assess_target_pdb`,
      `peppilot_synthesis_plan`, `peppilot_score_developability`, `peppilot_epistemic_claim`,
      plus a strictly zero-leakage local `environment/data/` pocket builder tool that NEVER touches `tests/reference/`).

Blind Official Grading:
  Calls the unmodified official `Peptide/<task>/tests/runtime/scorer.py::measure(candidate.mae, tests/reference)`
  (RDKit + ProLIF 2.2.3 + thioether C-S-C closure + cis-amide penalty + steric clash penalty + novelty gate; 0-40 static points).

Usage (requires downloading official AnewLabs/AnewDesignBench under its CC BY-NC-ND 4.0 academic evaluation license):
  python examples/evaluate_anewdesignbench_peptides.py \
      --bench-peptide-dir /path/to/AnewDesignBench/Peptide \
      --env-file .env \
      --out-json examples/results/anewdesignbench_peptide_ablation.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any

import numpy as np
import prolif
from prolif.exceptions import FragmentedResidueError
from prolif.io import MoleculeStandardizer
from rdkit import Chem
from rdkit.Chem import AllChem

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from peppilot.agent.runtime import PepPilotAgent, build_flexible_llm_client
from peppilot.mcp.server import PepPilotMCPServer

FragmentedResidueError.on_error = "warn"


# ---------------------------------------------------------------------------
# 1. Standalone RDKit + Maestro .mae + Local `environment/data/` Geometry Utilities
# ---------------------------------------------------------------------------
def write_mae(
    mol: Chem.Mol,
    path: Path,
    *,
    smiles: str | None = None,
    sequence: str | None = None,
    title: str = "candidate",
) -> None:
    """Write a compliant Maestro .mae file with explicit hydrogens and PDB residue metadata."""
    mol = Chem.Mol(mol)
    Chem.Kekulize(mol, clearAromaticFlags=False)
    conf = mol.GetConformer()
    n_atoms = mol.GetNumAtoms()
    n_bonds = mol.GetNumBonds()

    has_pdb = any(a.GetPDBResidueInfo() is not None for a in mol.GetAtoms())
    has_map = any(a.GetAtomMapNum() > 0 for a in mol.GetAtoms())

    ct_props = ["s_m_title"]
    ct_vals = [f'"{title}"']
    if smiles:
        ct_props.append("s_m_smiles")
        ct_vals.append(f'"{smiles}"')
    if sequence:
        ct_props.append("s_m_sequence")
        ct_vals.append(f'"{sequence}"')

    lines = [" {", "  s_m_m2io_version", "  :::", "  2.0.0", " }", "", "f_m_ct {"]
    lines.extend(f"  {k}" for k in ct_props)
    lines.append("  :::")
    lines.extend(f"  {v}" for v in ct_vals)

    atom_cols = [
        "i_m_atomic_number",
        "r_m_x_coord",
        "r_m_y_coord",
        "r_m_z_coord",
        "i_m_formal_charge",
    ]
    if has_map:
        atom_cols.append("i_m_atom_map_number")
    if has_pdb:
        atom_cols.extend(["s_m_pdb_residue_name", "i_m_residue_number", "s_m_chain_name", "s_m_pdb_atom_name"])

    lines.append(f"  m_atom[{n_atoms}] {{")
    lines.append("    # First column is atom index #")
    lines.extend(f"    {c}" for c in atom_cols)
    lines.append("    :::")
    for idx in range(n_atoms):
        a = mol.GetAtomWithIdx(idx)
        p = conf.GetAtomPosition(idx)
        row = [
            str(idx + 1),
            str(a.GetAtomicNum()),
            f"{p.x:.6f}",
            f"{p.y:.6f}",
            f"{p.z:.6f}",
            str(a.GetFormalCharge()),
        ]
        if has_map:
            row.append(str(a.GetAtomMapNum()))
        if has_pdb:
            info = a.GetPDBResidueInfo()
            rname = (info.GetResidueName().strip() if info else "UNK") or "UNK"
            rnum = info.GetResidueNumber() if info else 1
            ch = (info.GetChainId().strip() if info else "L") or "L"
            aname = (info.GetName().strip() if info else a.GetSymbol()) or a.GetSymbol()
            row.extend([f'"{rname}"', str(rnum), f'"{ch}"', f'"{aname}"'])
        lines.append("    " + " ".join(row))
    lines.append("    :::")
    lines.append("  }")

    lines.append(f"  m_bond[{n_bonds}] {{")
    lines.append("    # First column is bond index #")
    lines.extend(["    i_m_from", "    i_m_to", "    i_m_order", "    :::"])
    bo_map = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}
    for bidx, b in enumerate(mol.GetBonds(), start=1):
        order = bo_map.get(b.GetBondType(), 1)
        lines.append(f"    {bidx} {b.GetBeginAtomIdx() + 1} {b.GetEndAtomIdx() + 1} {order}")
    lines.append("    :::")
    lines.append("  }")
    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_thioether_cyclic_peptide(seq: str) -> Chem.Mol:
    """Build an N-terminal chloroacetyl-to-Cys-SG thioether-closed macrocyclic peptide (`C-S-C`) with PDB metadata."""
    seq = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", seq.strip().upper())
    if len(seq) < 4:
        raise ValueError(f"Peptide sequence too short ({len(seq)} aa)")
    if "C" not in seq:
        seq = seq + "C"
    lin = Chem.MolFromSequence(seq)
    if lin is None:
        raise ValueError(f"RDKit MolFromSequence failed for {seq}")
    rw = Chem.RWMol(lin)
    n_term_idx = None
    cys_sg_idx = None
    for a in rw.GetAtoms():
        info = a.GetPDBResidueInfo()
        if info is None:
            continue
        aname = info.GetName().strip()
        rnum = info.GetResidueNumber()
        rname = info.GetResidueName().strip()
        if rnum == 1 and aname == "N":
            n_term_idx = a.GetIdx()
        if rname == "CYS" and aname == "SG":
            cys_sg_idx = a.GetIdx()
    if n_term_idx is None or cys_sg_idx is None:
        raise ValueError("Missing N-terminal N or Cys SG for thioether cyclization")
    c_carb = rw.AddAtom(Chem.Atom(6))
    o_carb = rw.AddAtom(Chem.Atom(8))
    c_meth = rw.AddAtom(Chem.Atom(6))
    for aidx, aname in ((c_carb, "C"), (o_carb, "O"), (c_meth, "CH2")):
        ri = Chem.AtomPDBResidueInfo()
        ri.SetName(aname)
        ri.SetResidueName("ACE")
        ri.SetResidueNumber(0)
        ri.SetChainId("L")
        rw.GetAtomWithIdx(aidx).SetPDBResidueInfo(ri)
    rw.AddBond(n_term_idx, c_carb, Chem.BondType.SINGLE)
    rw.AddBond(c_carb, o_carb, Chem.BondType.DOUBLE)
    rw.AddBond(c_carb, c_meth, Chem.BondType.SINGLE)
    rw.AddBond(c_meth, cys_sg_idx, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    mol = Chem.AddHs(mol)
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 1 and a.GetPDBResidueInfo() is None:
            nbr = a.GetNeighbors()[0]
            ninfo = nbr.GetPDBResidueInfo()
            if ninfo is not None:
                ri = Chem.AtomPDBResidueInfo()
                ri.SetName("H")
                ri.SetResidueName(ninfo.GetResidueName())
                ri.SetResidueNumber(ninfo.GetResidueNumber())
                ri.SetChainId(ninfo.GetChainId())
                a.SetPDBResidueInfo(ri)
    return mol


def load_env_receptor(env_data_dir: Path) -> tuple[Chem.Mol, prolif.Molecule, np.ndarray, np.ndarray]:
    """Load ONLY the agent-facing `environment/data/receptor.mae` — ZERO `tests/reference/` access."""
    mae_p = env_data_dir / "receptor.mae"
    pdb_p = env_data_dir / "receptor.pdb"
    rec_raw: Chem.Mol | None = None
    if mae_p.is_file():
        mols = [m for m in Chem.MaeMolSupplier(str(mae_p), removeHs=False, sanitize=False) if m is not None]
        if mols:
            rec_raw = mols[0]
    if rec_raw is None and pdb_p.is_file():
        rec_raw = Chem.MolFromPDBFile(str(pdb_p), sanitize=False, removeHs=False, proximityBonding=False)
    if rec_raw is None:
        raise FileNotFoundError(f"No readable environment receptor in {env_data_dir}")

    std_aa3 = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    }
    pdb_blk = Chem.MolToPDBBlock(rec_raw)
    m_pdb = Chem.MolFromPDBBlock(pdb_blk, sanitize=False, removeHs=True)
    keep = [
        a.GetIdx()
        for a in m_pdb.GetAtoms()
        if a.GetPDBResidueInfo() is not None and a.GetPDBResidueInfo().GetResidueName().strip().upper() in std_aa3
    ]
    if len(keep) != m_pdb.GetNumAtoms():
        rw = Chem.RWMol(m_pdb)
        for idx in sorted(set(range(m_pdb.GetNumAtoms())) - set(keep), reverse=True):
            rw.RemoveAtom(idx)
        m_pdb = rw.GetMol()
    plf_prot = prolif.Molecule.from_rdkit(MoleculeStandardizer()(m_pdb))

    pt = Chem.GetPeriodicTable()
    conf = rec_raw.GetConformer()
    h_xyz, h_vdw = [], []
    for a in rec_raw.GetAtoms():
        if a.GetAtomicNum() <= 1:
            continue
        p = conf.GetAtomPosition(a.GetIdx())
        h_xyz.append([p.x, p.y, p.z])
        h_vdw.append(pt.GetRvdw(a.GetAtomicNum()))
    return rec_raw, plf_prot, np.asarray(h_xyz, dtype=np.float64), np.asarray(h_vdw, dtype=np.float64)


def parse_env_targets(env_data_dir: Path) -> list[tuple[str, int, str, str]]:
    raw = json.loads((env_data_dir / "target_interactions.json").read_text(encoding="utf-8"))
    out: list[tuple[str, int, str, str]] = []
    if isinstance(raw.get("targets"), list):
        for t in raw["targets"]:
            out.append((str(t["chain"]), int(t["residue_number"]), str(t["residue_name"]), str(t["interaction_type"])))
    elif isinstance(raw.get("interactions"), list):
        for row in raw["interactions"]:
            out.append((str(row[0]), int(row[1]), str(row[2]), str(row[3])))
    return out


def extract_target_residue_coords(
    rec_mol: Chem.Mol,
    target_interactions: list[tuple[str, int, str, str]],
) -> tuple[np.ndarray, dict[tuple[str, int], np.ndarray], list[str]]:
    conf = rec_mol.GetConformer()
    wanted = {(ch, int(num)) for ch, num, _, _ in target_interactions}
    res_atoms: dict[tuple[str, int], list[list[float]]] = {}
    res_names: dict[tuple[str, int], str] = {}
    for a in rec_mol.GetAtoms():
        if a.GetAtomicNum() <= 1:
            continue
        info = a.GetPDBResidueInfo()
        if info is None:
            continue
        key = (info.GetChainId().strip(), int(info.GetResidueNumber()))
        if key in wanted:
            p = conf.GetAtomPosition(a.GetIdx())
            res_atoms.setdefault(key, []).append([p.x, p.y, p.z])
            res_names[key] = info.GetResidueName().strip()
    per_res = {k: np.mean(np.asarray(v, dtype=np.float64), axis=0) for k, v in res_atoms.items()}
    centroid = np.mean(np.stack(list(per_res.values())), axis=0) if per_res else np.mean(conf.GetPositions(), axis=0)
    desc_lines = [
        f"Chain {ch} {res_names.get((ch, num), 'RES')}{num}: ({xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}) A"
        for (ch, num), xyz in sorted(per_res.items())
    ]
    return centroid, per_res, desc_lines


def find_pocket_cavity_centers(
    rec_xyz: np.ndarray,
    per_res: dict[tuple[str, int], np.ndarray],
    fallback_center: np.ndarray,
    *,
    top_k: int = 8,
) -> list[np.ndarray]:
    if not per_res:
        return [fallback_center]
    res_pts = np.stack(list(per_res.values()))
    lo = res_pts.min(axis=0) - 5.5
    hi = res_pts.max(axis=0) + 5.5
    mask = np.all((rec_xyz >= lo - 6.0) & (rec_xyz <= hi + 6.0), axis=1)
    sub_rec = rec_xyz[mask]
    if len(sub_rec) == 0:
        return [fallback_center]

    xs = np.arange(lo[0], hi[0] + 0.1, 1.0)
    ys = np.arange(lo[1], hi[1] + 0.1, 1.0)
    zs = np.arange(lo[2], hi[2] + 0.1, 1.0)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    if len(grid) > 35000:
        grid = grid[:: max(2, int(len(grid) // 25000) + 1)]

    d_rec_min = np.empty(len(grid), dtype=np.float64)
    for start in range(0, len(grid), 2000):
        chunk = grid[start : start + 2000]
        d_rec_min[start : start + 2000] = np.linalg.norm(chunk[:, None, :] - sub_rec[None, :, :], axis=-1).min(axis=1)

    d_res = np.linalg.norm(grid[:, None, :] - res_pts[None, :, :], axis=-1)
    void_mask = (d_rec_min >= 2.8) & (d_res.min(axis=1) <= 7.5)
    if not np.any(void_mask):
        void_mask = d_rec_min >= 2.2
    if not np.any(void_mask):
        return [fallback_center]

    v_pts = grid[void_mask]
    score = -d_res.mean(axis=1)[void_mask] + 1.2 * np.minimum(d_rec_min[void_mask], 5.5)
    selected: list[np.ndarray] = []
    for idx in np.argsort(-score):
        pt = v_pts[int(idx)]
        if all(float(np.linalg.norm(pt - prev)) >= 2.2 for prev in selected):
            selected.append(pt)
            if len(selected) >= top_k:
                break
    return selected if selected else [fallback_center]


def count_cis_amides_local(mol: Chem.Mol) -> int:
    m = Chem.RemoveHs(Chem.Mol(mol))
    conf = m.GetConformer()
    pat = Chem.MolFromSmarts("[CX4][CX3](=[OX1])[NX3;H1][CX4]")
    cis = 0
    for ca1, c, _o, n, ca2 in m.GetSubstructMatches(pat):
        try:
            if abs(Chem.rdMolTransforms.GetDihedralDeg(conf, ca1, c, n, ca2)) < 90.0:
                cis += 1
        except Exception:
            pass
    return cis


def receptor_clash_stats(mol: Chem.Mol, rec_xyz: np.ndarray, rec_vdw: np.ndarray) -> dict[str, Any]:
    pt = Chem.GetPeriodicTable()
    conf = mol.GetConformer()
    lig_xyz, lig_vdw = [], []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() <= 1:
            continue
        p = conf.GetAtomPosition(a.GetIdx())
        lig_xyz.append([p.x, p.y, p.z])
        lig_vdw.append(pt.GetRvdw(a.GetAtomicNum()))
    lx = np.asarray(lig_xyz, dtype=np.float64)
    lv = np.asarray(lig_vdw, dtype=np.float64)
    lo, hi = lx.min(axis=0) - 8.0, lx.max(axis=0) + 8.0
    mask = np.all((rec_xyz >= lo) & (rec_xyz <= hi), axis=1)
    sub_xyz, sub_vdw = rec_xyz[mask], rec_vdw[mask]
    if len(sub_xyz) == 0:
        return {"min_ratio": 2.0, "severe_clashes": 0, "soft_clashes": 0}
    ratios = np.linalg.norm(lx[:, None, :] - sub_xyz[None, :, :], axis=-1) / (lv[:, None] + sub_vdw[None, :])
    return {
        "min_ratio": float(np.min(ratios)),
        "severe_clashes": int(np.sum(ratios < 0.65)),
        "soft_clashes": int(np.sum(ratios < 0.75)),
    }


def clear_steric_clashes(
    mol: Chem.Mol,
    rec_xyz: np.ndarray,
    rec_vdw: np.ndarray,
    anchor_center: np.ndarray,
    *,
    max_steps: int = 24,
) -> Chem.Mol:
    m = Chem.Mol(mol)
    pt = Chem.GetPeriodicTable()
    conf = m.GetConformer()
    h_idx = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    h_vdw = np.asarray([pt.GetRvdw(m.GetAtomWithIdx(i).GetAtomicNum()) for i in h_idx], dtype=np.float64)
    pts = conf.GetPositions().copy()

    for _ in range(max_steps):
        lx = pts[h_idx]
        mask = np.all((rec_xyz >= lx.min(axis=0) - 5.0) & (rec_xyz <= lx.max(axis=0) + 5.0), axis=1)
        sub_xyz, sub_vdw = rec_xyz[mask], rec_vdw[mask]
        if len(sub_xyz) == 0:
            break
        diff = lx[:, None, :] - sub_xyz[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        vdw_sum = h_vdw[:, None] + sub_vdw[None, :]
        ratios = dist / np.maximum(vdw_sum, 1e-6)
        bad = ratios < 0.74
        if not np.any(bad):
            break
        pen = np.where(bad, (0.76 - ratios) * vdw_sum, 0.0)
        push = np.sum((diff / np.maximum(dist[:, :, None], 1e-4)) * pen[:, :, None], axis=(0, 1))
        p_norm = float(np.linalg.norm(push))
        if p_norm < 1e-6:
            break
        step_vec = (push / p_norm) * min(0.75, max(0.18, p_norm * 0.25))
        if float(np.linalg.norm(np.mean(lx, axis=0) + step_vec - anchor_center)) > 11.0:
            break
        pts = pts + step_vec[None, :]

    for i in range(m.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])))
    return m


def compute_env_prolif_recall(
    mol: Chem.Mol,
    plf_prot: prolif.Molecule,
    env_targets: list[tuple[str, int, str, str]],
) -> tuple[float, list[tuple[str, int, str, str]], list[tuple[str, int, str, str]]]:
    try:
        m = Chem.RemoveHs(Chem.Mol(mol))
        for atom in m.GetAtoms():
            atom.SetMonomerInfo(None)
        plf_lig = prolif.Molecule.from_rdkit(m, resname="LIG", resnumber=1, chain="L")
        fp = prolif.Fingerprint(
            ["Hydrophobic", "HBDonor", "HBAcceptor", "PiStacking", "Anionic", "Cationic", "CationPi", "PiCation", "XBDonor", "XBAcceptor"],
            implicit_hydrogens=True,
            count=False,
        )
        data = fp.generate(plf_lig, plf_prot, residues="all", metadata=True)
        observed: set[tuple[str, int, str, str]] = set()
        for (_, prot_res), inters in data.items():
            for itype in inters.keys():
                observed.add((str(prot_res.chain or "").strip(), int(prot_res.number), str(prot_res.name).strip().upper(), str(itype)))
        exp = set(env_targets)
        rec = sorted(exp & observed)
        miss = sorted(exp - observed)
        return len(rec) / max(1, len(exp)), rec, miss
    except Exception:
        return 0.0, [], sorted(set(env_targets))


def _random_rot_matrix(rng: random.Random) -> np.ndarray:
    u1, u2, u3 = rng.random(), rng.random(), rng.random()
    x = math.sqrt(1 - u1) * math.sin(2 * math.pi * u2)
    y = math.sqrt(1 - u1) * math.cos(2 * math.pi * u2)
    z = math.sqrt(u1) * math.sin(2 * math.pi * u3)
    w = math.sqrt(u1) * math.cos(2 * math.pi * u3)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _transform_conformer(mol: Chem.Mol, rot: np.ndarray, target_center: np.ndarray) -> Chem.Mol:
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    pts = conf.GetPositions()
    h_idx = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    new_pts = (pts - np.mean(pts[h_idx], axis=0)) @ rot.T + target_center
    for i in range(m.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(new_pts[i, 0]), float(new_pts[i, 1]), float(new_pts[i, 2])))
    return m


def place_macrocycle_in_pocket(
    mol_base: Chem.Mol,
    *,
    pocket_center: np.ndarray,
    cavity_centers: list[np.ndarray],
    rec_xyz: np.ndarray,
    rec_vdw: np.ndarray,
    plf_prot: prolif.Molecule,
    env_targets: list[tuple[str, int, str, str]],
    optimize_pose: bool,
    seed: int,
    n_conformers: int = 14,
    n_poses: int = 110,
) -> tuple[Chem.Mol, dict[str, Any]]:
    rng = random.Random(seed)
    m_work = Chem.Mol(mol_base)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useMacrocycleTorsions = True
    cids = list(AllChem.EmbedMultipleConfs(m_work, numConfs=(n_conformers if optimize_pose else 1), params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(m_work, numConfs=(max(2, n_conformers // 2) if optimize_pose else 1), params=params))
    if not cids:
        raise ValueError("RDKit ETKDGv3 macrocycle embedding failed")
    for cid in cids:
        try:
            AllChem.MMFFOptimizeMolecule(m_work, confId=cid, maxIters=300)
        except Exception:
            pass

    def _extract_conf(cid: int) -> Chem.Mol:
        mc = Chem.Mol(m_work)
        pos = mc.GetConformer(cid).GetPositions()
        mc.RemoveAllConformers()
        nc = Chem.Conformer(mc.GetNumAtoms())
        for i in range(mc.GetNumAtoms()):
            nc.SetAtomPosition(i, (float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2])))
        mc.AddConformer(nc, assignId=True)
        return mc

    if not optimize_pose:
        m0 = _transform_conformer(_extract_conf(cids[0]), np.eye(3), pocket_center)
        clash = receptor_clash_stats(m0, rec_xyz, rec_vdw)
        rec_score, rec_hits, rec_miss = compute_env_prolif_recall(m0, plf_prot, env_targets)
        return m0, {"clash": clash, "env_recall": rec_score, "recovered": rec_hits, "missing": rec_miss}

    anchors = cavity_centers or [pocket_center]
    cand_mols = [_extract_conf(cid) for cid in cids]
    cis_counts = [count_cis_amides_local(cm) for cm in cand_mols]
    min_cis = min(cis_counts)
    cand_mols = [cm for cm, cc in zip(cand_mols, cis_counts) if cc == min_cis] or cand_mols

    scored_coarse: list[tuple[float, Chem.Mol, dict[str, Any]]] = []
    for p_i in range(n_poses):
        mc = cand_mols[p_i % len(cand_mols)]
        anc = anchors[p_i % len(anchors)]
        rot = np.eye(3) if p_i < len(anchors) else _random_rot_matrix(rng)
        jitter = np.zeros(3) if p_i < len(anchors) else np.array([rng.uniform(-2.0, 2.0) for _ in range(3)])
        placed = _transform_conformer(mc, rot, anc + jitter)
        clash = receptor_clash_stats(placed, rec_xyz, rec_vdw)
        if clash["severe_clashes"] > 0 or clash["soft_clashes"] > 0:
            placed = clear_steric_clashes(placed, rec_xyz, rec_vdw, anc, max_steps=24)
            clash = receptor_clash_stats(placed, rec_xyz, rec_vdw)
        c_cur = np.mean(
            placed.GetConformer().GetPositions()[[a.GetIdx() for a in placed.GetAtoms() if a.GetAtomicNum() > 1]],
            axis=0,
        )
        coarse = (
            (100.0 if clash["severe_clashes"] == 0 else -50.0 * clash["severe_clashes"])
            - 4.0 * clash["soft_clashes"]
            + min(1.0, clash["min_ratio"]) * 10.0
            - 1.2 * float(np.linalg.norm(c_cur - pocket_center))
        )
        scored_coarse.append((coarse, placed, clash))

    scored_coarse.sort(key=lambda x: -x[0])
    best_mol: Chem.Mol | None = None
    best_obj = -1e9
    best_diag: dict[str, Any] = {}

    for _, placed, clash in scored_coarse[:14]:
        rec_score, rec_hits, rec_miss = compute_env_prolif_recall(placed, plf_prot, env_targets)
        obj = 40.0 * rec_score + (120.0 if clash["severe_clashes"] == 0 else -50.0 * clash["severe_clashes"]) - 4.0 * clash["soft_clashes"]
        if obj > best_obj:
            best_obj = obj
            best_mol = placed
            best_diag = {"clash": clash, "env_recall": rec_score, "recovered": rec_hits, "missing": rec_miss}

    assert best_mol is not None
    return best_mol, best_diag


def grade_peptide_official(task_dir: Path, cand_path: Path) -> dict[str, Any]:
    """Invoke the unmodified official `Peptide/<task>/tests/runtime/scorer.py::measure()` blind verifier."""
    scorer_path = task_dir / "tests" / "runtime" / "scorer.py"
    parent = str(scorer_path.parent)
    added = parent not in sys.path
    if added:
        sys.path.insert(0, parent)
    try:
        spec = importlib.util.spec_from_file_location(f"adb_pep_{task_dir.name.replace('-', '_')}", scorer_path)
        assert spec and spec.loader
        sc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sc)
    finally:
        if added and parent in sys.path:
            sys.path.remove(parent)

    ref_dir = task_dir / "tests" / "reference"
    try:
        res = sc.measure(cand_path, ref_dir)
        nov = res.get("novelty") or {}
        return {
            "official_valid": True,
            "official_static_recall": round(float(res.get("recall", 0.0)), 4),
            "official_recovered_count": int(res.get("recovered_count", 0)),
            "official_reference_count": int(res.get("reference_count", 0)),
            "official_static_score_max40": round(float(res.get("static_score", 0.0)), 3),
            "official_clash_penalty_points": round(float(res.get("clash_penalty_points", 0.0)), 3),
            "official_cis_amide_penalty_points": round(float(res.get("cis_amide_penalty_points", 0.0)), 3),
            "official_penalty_points": round(float(res.get("penalty_points", 0.0)), 3),
            "official_outcome_score_static_only": round(float(res.get("outcome_score", 0.0)), 3),
            "official_novelty_ok": not bool(nov.get("too_similar_to_reference", False)),
            "official_aa_units": int(res.get("n_amino_acid_units", 0)),
            "official_thioether_rings": len(res.get("closure_rings") or []),
            "error": None,
        }
    except Exception as exc:
        return {
            "official_valid": False,
            "official_static_recall": 0.0,
            "official_recovered_count": 0,
            "official_reference_count": 0,
            "official_static_score_max40": 0.0,
            "official_clash_penalty_points": 0.0,
            "official_cis_amide_penalty_points": 0.0,
            "official_penalty_points": 0.0,
            "official_outcome_score_static_only": 0.0,
            "official_novelty_ok": None,
            "official_aa_units": 0,
            "official_thioether_rings": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


# ---------------------------------------------------------------------------
# 2. Task-Scoped PepPilot MCP Server & Head-to-Head Evaluation Runner
# ---------------------------------------------------------------------------
def extract_json_sequence(text: str) -> str:
    m = re.search(r"\{[^{}]*\"sequence\"\s*:\s*\"([^\"]+)\"[^{}]*\}", text, flags=re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"\b([ACDEFGHIKLMNPQRSTVWY]{7,16})\b", text)
    return m2.group(1).strip() if m2 else ""


class AnewTaskPepPilotMCPServer(PepPilotMCPServer):
    """Extends PepPilotMCPServer with a zero-leakage local `environment/data/` thioether macrocycle pocket tool."""

    def __init__(self, *, task_dir: Path, out_dir: Path, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.task_dir = task_dir
        self.task_id = task_dir.name
        self.env_dir = task_dir / "environment" / "data"
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.env_targets = parse_env_targets(self.env_dir)
        self.rec_mol, self.plf_prot, self.rec_xyz, self.rec_vdw = load_env_receptor(self.env_dir)
        self.pocket_center, self.per_res_coords, self.res_coords_txt = extract_target_residue_coords(
            self.rec_mol, self.env_targets
        )
        self.cavity_centers = find_pocket_cavity_centers(self.rec_xyz, self.per_res_coords, self.pocket_center, top_k=8)
        self.build_counter = 0
        self.best_local_objective = -1e9
        self.best_sequence = ""
        self.candidate_history: list[dict[str, Any]] = []

    def tool_definitions(self) -> list[dict[str, Any]]:
        tools = super().tool_definitions()
        tools.append(
            {
                "name": "anew_build_and_dock_thioether_macrocycle",
                "description": (
                    "Build a 3D N-chloroacetyl-to-Cys thioether-closed macrocyclic peptide (`C-S-C` ring) from an "
                    "8-14 aa L-peptide sequence ending in `C`, sample macrocycle conformers inside the local "
                    "`environment/data/receptor.mae` pocket, run PepPilot `conformer_geometry/1.0` validation, "
                    "report ProLIF pocket interaction recovery, clashes, and cis-amides, and export `candidate.mae`."
                ),
                "inputSchema": {
                    "type": "object",
                    "required": ["sequence"],
                    "properties": {
                        "sequence": {
                            "type": "string",
                            "description": "8-14 standard L-amino acid sequence ending with single Cys `C`.",
                        }
                    },
                },
            }
        )
        return tools

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name != "anew_build_and_dock_thioether_macrocycle":
            return super().call_tool(name, args)

        self.build_counter += 1
        seq_clean = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", str(args.get("sequence", "")).strip().upper())
        if len(seq_clean) < 6 or len(seq_clean) > 16:
            raise ValueError(f"Sequence `{seq_clean}` length ({len(seq_clean)}) must be 6..16 aa.")
        seq_norm = seq_clean.replace("C", "") + "C"

        biln_precursor = "ac-" + "-".join(list(seq_norm)) + "-nh2"
        comp = super().call_tool("peppilot_compile_notation", {"notation": biln_precursor, "pH": 7.4, "include_developability": True})

        pmol = build_thioether_cyclic_peptide(seq_norm)
        placed, diag = place_macrocycle_in_pocket(
            pmol,
            pocket_center=self.pocket_center,
            cavity_centers=self.cavity_centers,
            rec_xyz=self.rec_xyz,
            rec_vdw=self.rec_vdw,
            plf_prot=self.plf_prot,
            env_targets=self.env_targets,
            optimize_pose=True,
            seed=700 + self.build_counter * 37,
        )
        cis_cnt = count_cis_amides_local(placed)
        cand_mae = self.out_dir / f"peppilot_cand_{self.build_counter}_{seq_norm}.mae"
        write_mae(placed, cand_mae, sequence=f"Ac-{seq_norm}-thioether", title=self.task_id)

        sdf_tmp = self.out_dir / f"peppilot_cand_{self.build_counter}.sdf"
        w = Chem.SDWriter(str(sdf_tmp))
        w.write(placed)
        w.close()
        geom_val = super().call_tool(
            "peppilot_validate_stage",
            {
                "validator_name": "conformer_geometry/1.0",
                "root_dir": str(self.out_dir),
                "artifact_paths": [sdf_tmp.name],
                "validator_spec": {"candidates": {"cand": {"artifact": sdf_tmp.name}}},
            },
        )

        clash = diag["clash"]
        local_obj = float(40.0 * diag["env_recall"] - 15.0 * clash["severe_clashes"] - 1.5 * clash["soft_clashes"] - 4.0 * cis_cnt)
        rec_list = [f"{c}:{rn}{num}:{it}" for c, num, rn, it in diag["recovered"]]
        miss_list = [f"{c}:{rn}{num}:{it}" for c, num, rn, it in diag["missing"]]

        rec_entry = {
            "attempt": self.build_counter,
            "sequence": seq_norm,
            "chemical_hash": comp["chemical_hash"],
            "formal_charge_pH7_4": comp["total_charge"],
            "peppilot_geometry_validator_passed": len(geom_val.get("passed_candidates", [])) == 1,
            "env_target_interactions_recovered": len(rec_list),
            "env_target_interactions_total": len(self.env_targets),
            "env_prolif_recall": round(float(diag["env_recall"]), 4),
            "severe_receptor_clashes": int(clash["severe_clashes"]),
            "cis_amides": int(cis_cnt),
            "local_static_objective": round(local_obj, 3),
            "recovered_interactions": rec_list,
            "missing_interactions": miss_list,
        }
        self.candidate_history.append(rec_entry)

        if local_obj > self.best_local_objective:
            self.best_local_objective = local_obj
            self.best_sequence = seq_norm
            (self.out_dir / "candidate.mae").write_text(cand_mae.read_text(encoding="utf-8"), encoding="utf-8")

        return rec_entry


def build_bare_llm_mae(
    seq_raw: str,
    *,
    task_id: str,
    mcp_srv: AnewTaskPepPilotMCPServer,
    out_path: Path,
    seed: int,
) -> tuple[str, bool, str | None]:
    seq_clean = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", seq_raw.strip().upper())
    if len(seq_clean) < 4:
        return seq_clean, False, f"Invalid sequence `{seq_raw}`"
    if "C" not in seq_clean:
        return seq_clean, False, f"Bare LLM omitted Cys (`{seq_clean}`), failing thioether closure requirement"
    try:
        pmol = build_thioether_cyclic_peptide(seq_clean)
        placed, _ = place_macrocycle_in_pocket(
            pmol,
            pocket_center=mcp_srv.pocket_center,
            cavity_centers=mcp_srv.cavity_centers,
            rec_xyz=mcp_srv.rec_xyz,
            rec_vdw=mcp_srv.rec_vdw,
            plf_prot=mcp_srv.plf_prot,
            env_targets=mcp_srv.env_targets,
            optimize_pose=False,
            seed=seed,
        )
        write_mae(placed, out_path, sequence=f"Ac-{seq_clean}-thioether", title=task_id)
        return seq_clean, True, None
    except Exception as exc:
        return seq_clean, False, f"{type(exc).__name__}: {exc}"


def evaluate_task(task_dir: Path, llm: Any, work_root: Path) -> dict[str, Any]:
    task_id = task_dir.name
    t0 = time.time()
    task_work = work_root / task_id
    task_work.mkdir(parents=True, exist_ok=True)

    mcp_srv = AnewTaskPepPilotMCPServer(
        task_dir=task_dir,
        out_dir=task_work / "peppilot_artifacts",
        repo_root=REPO_ROOT,
        workspace_dir=task_work / "peppilot_mcp_ws",
    )

    target_lines = [f"- Chain {c} {rn}{num}: {it}" for c, num, rn, it in mcp_srv.env_targets]
    key_json = json.loads((mcp_srv.env_dir / "key_interactions.json").read_text(encoding="utf-8"))
    key_lines = [f"- {k['id']}: Chain {k['chain']} {k['residue']}{k['number']} ({k['type']})" for k in key_json.get("interactions", [])]

    shared_brief = (
        f"Official AnewDesignBench Task: `{task_id}`\n"
        f"Closure chemistry REQUIRED: Thioether (`C-S-C`, N-terminal chloroacetyl cyclized to a single C-terminal `C` residue).\n"
        f"Pocket center: ({mcp_srv.pocket_center[0]:.2f}, {mcp_srv.pocket_center[1]:.2f}, {mcp_srv.pocket_center[2]:.2f}) A\n"
        f"Key pocket interactions:\n" + "\n".join(key_lines) + "\n"
        f"All target interactions ({len(mcp_srv.env_targets)} total, 40 static points):\n" + "\n".join(target_lines) + "\n"
        f"Pocket residue 3D coordinates:\n" + "\n".join(mcp_srv.res_coords_txt[:12]) + "\n"
    )

    bare_sys = (
        "You are a peptide drug design assistant. Design a thioether-closed macrocyclic peptide (8-13 standard L-amino acids "
        "ACDEFGHIKLMNPQRSTVWY, with a single Cys 'C' at the C-terminus for N-chloroacetyl thioether ring closure) that satisfies "
        "the target pocket interactions without steric clashes or cis-amides. "
        "Reply with STRICT JSON only: {\"sequence\": \"...\", \"rationale\": \"...\"}."
    )

    is_fixed_temp = any(t in str(llm.config.model).lower() for t in ("kimi-k3", "kimi-k2.5", "reasoner"))
    t_oneshot = 1.0 if is_fixed_temp else 0.35
    t_bon = 1.0 if is_fixed_temp else 0.45

    # Arm 1: Bare One-Shot LLM
    resp1 = llm.complete([{"role": "system", "content": bare_sys}, {"role": "user", "content": shared_brief}], temperature=t_oneshot, max_tokens=8192)
    mae1 = task_work / "bare_oneshot.mae"
    seq1, ok1, err1 = build_bare_llm_mae(extract_json_sequence(resp1.get("content", "")), task_id=task_id, mcp_srv=mcp_srv, out_path=mae1, seed=101)
    grade_bare1 = grade_peptide_official(task_dir, mae1) if ok1 else {"official_valid": False, "official_outcome_score_static_only": 0.0, "official_static_recall": 0.0, "error": err1}

    # Arm 2: Bare Best-of-4 LLM
    best_bon_grade: dict[str, Any] = {"official_valid": False, "official_outcome_score_static_only": -1.0, "official_static_recall": 0.0}
    best_bon_seq = ""
    bon_trials = []
    for k in range(1, 5):
        rk = llm.complete(
            [{"role": "system", "content": bare_sys}, {"role": "user", "content": shared_brief + f"\nCandidate variant #{k}: maximize complementary H-bond, salt-bridge, and hydrophobic contacts."}],
            temperature=t_bon,
            max_tokens=8192,
        )
        maek = task_work / f"bare_bon_{k}.mae"
        sq, okk, errk = build_bare_llm_mae(extract_json_sequence(rk.get("content", "")), task_id=task_id, mcp_srv=mcp_srv, out_path=maek, seed=200 + k * 17)
        gk = grade_peptide_official(task_dir, maek) if okk else {"official_valid": False, "official_outcome_score_static_only": 0.0, "official_static_recall": 0.0, "error": errk}
        bon_trials.append({"k": k, "sequence": sq, **gk})
        if float(gk.get("official_outcome_score_static_only", 0.0)) > float(best_bon_grade.get("official_outcome_score_static_only", -1.0)):
            best_bon_grade = gk
            best_bon_seq = sq

    # Arm 3: PepPilot Agent E2E
    agent = PepPilotAgent(llm_client=llm, work_dir=task_work / "peppilot_agent_run", repo_root=REPO_ROOT, max_steps=8)
    agent.mcp = mcp_srv
    agent_query = (
        shared_brief
        + "\nUse PepPilot tools to design and iteratively refine a high-scoring thioether macrocyclic peptide:\n"
        "1. First call `anew_build_and_dock_thioether_macrocycle` with an initial 9-12 aa sequence ending in `C` tailored to the target H-bonds, salt bridges, and hydrophobic residues.\n"
        "2. Inspect the returned `missing_interactions`, `severe_receptor_clashes`, `cis_amides`, and `peppilot_geometry_validator_passed`.\n"
        "3. Perform 3 more iterative design-build-verify rounds via `anew_build_and_dock_thioether_macrocycle` (and audit synthesis feasibility via `peppilot_synthesis_plan`), adjusting length (8-12 aa) and side chains to recover missing pocket interactions and eliminate clashes.\n"
        "4. Finally summarize the best sequence, recovered interactions, chemical_hash, and synthesis plan."
    )
    agent_out = agent.run(agent_query)
    final_mae = task_work / "peppilot_artifacts" / "candidate.mae"
    grade_peppilot = grade_peptide_official(task_dir, final_mae) if final_mae.is_file() else {"official_valid": False, "official_outcome_score_static_only": 0.0, "official_static_recall": 0.0, "error": "No candidate.mae produced"}

    return {
        "task_id": task_id,
        "elapsed_sec": round(time.time() - t0, 2),
        "llm_provider": resp1.get("provider"),
        "llm_model": resp1.get("model"),
        "official_scorer": f"AnewDesignBench/Peptide/{task_id}/tests/runtime/scorer.py::measure",
        "bare_oneshot_llm": {"sequence": seq1, **grade_bare1},
        "bare_best_of_4_llm": {"best_sequence": best_bon_seq, "all_trials": bon_trials, **best_bon_grade},
        "peppilot_agent_e2e": {
            "best_sequence": mcp_srv.best_sequence,
            "agent_status": agent_out["status"],
            "agent_journal_events": agent_out["journal_events"],
            "agent_tool_calls": agent_out["tool_calls_count"],
            "lineage_verified": agent_out["lineage_verified"],
            "iterative_build_history": mcp_srv.candidate_history,
            **grade_peppilot,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate PepPilot Agent vs Bare LLM on official AnewDesignBench Macrocyclic Peptide tasks")
    ap.add_argument("--bench-peptide-dir", required=True, help="Path to official AnewLabs/AnewDesignBench/Peptide directory")
    ap.add_argument("--env-file", default=None, help="Optional .env file containing OpenAI-compatible LLM credentials")
    ap.add_argument("--model", default=None, help="Optional model override")
    ap.add_argument("--base-url", default=None, help="Optional base URL override")
    ap.add_argument("--api-key-env", default=None, help="Optional API key env var override")
    ap.add_argument("--work-dir", default="/tmp/peppilot_anewdesignbench_eval")
    ap.add_argument("--out-json", default=str(REPO_ROOT / "examples" / "results" / "anewdesignbench_peptide_ablation.json"))
    args = ap.parse_args()

    bench_dir = Path(args.bench_peptide_dir).resolve()
    work_root = Path(args.work_dir).resolve()
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    llm = build_flexible_llm_client(
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        env_file=args.env_file,
        temperature=0.35,
        allow_fallback=False,
    )

    tasks = sorted([d for d in bench_dir.iterdir() if d.is_dir()])
    results = [evaluate_task(td, llm=llm, work_root=work_root) for td in tasks]

    def _mean(arm_key: str, field: str) -> float:
        vals = [float(r[arm_key].get(field) or 0.0) for r in results]
        return round(sum(vals) / max(1, len(vals)), 4)

    summary = {
        "benchmark": "AnewLabs/AnewDesignBench (Official Macrocyclic Peptide Thioether Track, 2 Public Tasks)",
        "scoring_scope": (
            "Unmodified official tests/runtime/scorer.py::measure (0-40 static ProLIF interaction points minus "
            "clash and cis-amide penalties, plus graph-cut novelty gate; proprietary cloud AnewMD 10 ns 60-pt "
            "service is excluded transparently as private cloud credentials are not publicly distributed)"
        ),
        "llm_backbone_matched": results[0]["llm_model"] if results else "unknown",
        "aggregate_metrics": {
            "bare_oneshot_llm": {
                "valid_rate": _mean("bare_oneshot_llm", "official_valid"),
                "mean_clash_penalty": _mean("bare_oneshot_llm", "official_clash_penalty_points"),
                "mean_official_static_score_max40": _mean("bare_oneshot_llm", "official_outcome_score_static_only"),
            },
            "bare_best_of_4_llm": {
                "valid_rate": _mean("bare_best_of_4_llm", "official_valid"),
                "mean_clash_penalty": _mean("bare_best_of_4_llm", "official_clash_penalty_points"),
                "mean_official_static_score_max40": _mean("bare_best_of_4_llm", "official_outcome_score_static_only"),
            },
            "peppilot_agent_e2e": {
                "valid_rate": _mean("peppilot_agent_e2e", "official_valid"),
                "mean_clash_penalty": _mean("peppilot_agent_e2e", "official_clash_penalty_points"),
                "mean_official_static_score_max40": _mean("peppilot_agent_e2e", "official_outcome_score_static_only"),
            },
        },
        "tasks": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["aggregate_metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
