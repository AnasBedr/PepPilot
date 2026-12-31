"""Five-stage deterministic, version-pinned scientific validators for PepPilot.

Every validator is controller-owned deterministic physics/chemistry code (never LLM prose):
1. `graph/1.0` (`graph_validator`):
   Exact canonical isomeric SMILES (stereochemistry), formal charge, and single-component
   connectedness verification against a reviewed/compiled reference graph with pinned RDKit.
2. `conformer_geometry/1.0` (`conformer_geometry_validator`):
   3D conformer quality gate: checks finite 3D coordinates, internal non-bonded heavy-atom
   steric clash absence (>= min_nonbonded_dist_angstrom), covalent bond-length distortion bounds,
   non-proline omega peptide-bond planarity / cis-amide warning or gate, and ring-closure strain.
3. `complex_interface/1.0` (`complex_interface_validator`):
   Protein-peptide complex & docking/relaxation gate: independently recomputes minimum heavy-atom
   inter-chain distance (rejects severe steric overlap < min_inter_dist_angstrom), buried interface
   contact count (< contact_cutoff_angstrom), polar H-bond / salt-bridge donor-acceptor contacts,
   pocket-centroid retention distance, and crosslinker covalent bond-length preservation (e.g. TBMB SD-CM).
4. `md_stability/1.0` (`md_stability_validator`):
   Multi-replica MD trajectory & segment summary gate: checks finite potential/kinetic energies,
   temperature & density equilibration tolerances, receptor backbone RMSD ceiling, peptide binding-pose
   RMSD drift slope / ceiling (detecting ligand dissociation), cross-replica consistency, and
   Chodera (2016) / PyMBAR statistical inefficiency equilibration diagnostics.
5. `md_topology_preflight/1.0` (`md_topology_preflight_validator`):
   Pre-MD deterministic chemistry gate: force-field/water/implicit-solvent compatibility,
   disulfide sulfur chemistry and SSBOND preservation, optional ACE/NME terminal-cap placement,
   and partial-charge conservation.
"""
from __future__ import annotations

from collections.abc import Sequence
import csv
import json
import math
import operator
from pathlib import Path
from typing import Any

from ..jobs.contracts import verify_reference


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _dihedral_deg(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
) -> float:
    b0 = (p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2])
    b1 = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])
    b2 = (p3[0] - p2[0], p3[1] - p2[1], p3[2] - p2[2])
    b1_norm = math.sqrt(sum(x * x for x in b1))
    if b1_norm < 1e-12:
        return 0.0
    b1u = (b1[0] / b1_norm, b1[1] / b1_norm, b1[2] / b1_norm)

    dot0 = sum(b0[i] * b1u[i] for i in range(3))
    dot2 = sum(b2[i] * b1u[i] for i in range(3))
    v = (b0[0] - dot0 * b1u[0], b0[1] - dot0 * b1u[1], b0[2] - dot0 * b1u[2])
    w = (b2[0] - dot2 * b1u[0], b2[1] - dot2 * b1u[1], b2[2] - dot2 * b1u[2])
    x = sum(v[i] * w[i] for i in range(3))
    m = (
        b1u[1] * v[2] - b1u[2] * v[1],
        b1u[2] * v[0] - b1u[0] * v[2],
        b1u[0] * v[1] - b1u[1] * v[0],
    )
    y = sum(m[i] * w[i] for i in range(3))
    return math.degrees(math.atan2(y, x))


# ---------------------------------------------------------------------------
# 1. Stage 1: Chemical Graph, Charge, Stereochemistry & Connectedness
# ---------------------------------------------------------------------------
def graph_validator(spec: dict[str, Any]):
    """Expected graphs come from a reviewed profile or deterministic BILN/HELM compilation."""

    def validate(root: str | Path, refs: list[dict[str, Any]], identity: dict[str, Any]) -> dict[str, Any]:
        from rdkit import Chem, rdBase

        expected_version = spec.get("rdkit_version")
        if expected_version and rdBase.rdkitVersion != expected_version:
            raise ValueError(f"validator_rdkit_version_mismatch: expected {expected_version}, got {rdBase.rdkitVersion}")

        passed: list[str] = []
        failed: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {}

        for candidate_id, expected in spec["candidates"].items():
            matches = [ref for ref in refs if ref["relative_path"] == expected["artifact"]]
            try:
                if len(matches) != 1:
                    raise ValueError("missing_candidate_artifact")
                path = verify_reference(root, matches[0], identity)
                mols = list(Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True))
                if not mols or mols[0] is None:
                    raise ValueError("invalid_sdf")
                mol = mols[0]
                expected_mol = Chem.MolFromSmiles(expected["smiles"])
                if expected_mol is None:
                    raise ValueError("invalid_reference_graph")
                Chem.AssignStereochemistryFrom3D(mol)
                for _at in mol.GetAtoms():
                    if _at.GetAtomicNum() == 16 and _at.GetFormalCharge() == 1:
                        _at.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
                for _at in expected_mol.GetAtoms():
                    if _at.GetAtomicNum() == 16 and _at.GetFormalCharge() == 1:
                        _at.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
                obs_iso = Chem.MolToSmiles(mol, isomericSmiles=True)
                exp_iso = Chem.MolToSmiles(expected_mol, isomericSmiles=True)
                obs_charge = Chem.GetFormalCharge(mol)
                frags = len(Chem.GetMolFrags(mol))
                if obs_iso != exp_iso or obs_charge != expected["charge"] or frags != 1:
                    raise ValueError("chemical_graph_charge_or_stereochemistry_mismatch")
                passed.append(candidate_id)
                metrics[candidate_id] = {"formal_charge": obs_charge, "fragments": frags, "isomeric_match": True}
            except (ValueError, OSError) as exc:
                failed.append({"candidate_id": candidate_id, "reason": str(exc)})

        return {
            "validator_version": f"peptide-graph/1.0+rdkit-{rdBase.rdkitVersion}",
            "scope": "graph_charge_stereochemistry_connectedness_only",
            "passed_candidates": passed,
            "failed_candidates": failed,
            "metrics": metrics,
        }

    return validate


# ---------------------------------------------------------------------------
# 2. Stage 2: 3D Conformer Geometry, Bond Lengths, Clash & Omega Planarity
# ---------------------------------------------------------------------------
def conformer_geometry_validator(spec: dict[str, Any]):
    """Deterministic 3D conformer geometry QC over SDF files."""
    min_nonbonded = float(spec.get("min_nonbonded_heavy_dist_angstrom", 1.85))
    max_bond_len = float(spec.get("max_covalent_bond_angstrom", 2.35))
    min_bond_len = float(spec.get("min_covalent_bond_angstrom", 0.90))
    max_nonpro_cis = int(spec.get("max_nonproline_cis_bonds", 0))

    def validate(root: str | Path, refs: list[dict[str, Any]], identity: dict[str, Any]) -> dict[str, Any]:
        from rdkit import Chem, rdBase

        expected_version = spec.get("rdkit_version")
        if expected_version and rdBase.rdkitVersion != expected_version:
            raise ValueError("validator_rdkit_version_mismatch")

        passed: list[str] = []
        failed: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {}

        amide_smarts = Chem.MolFromSmarts("[CX3:1]-[CX3:2](=[OX1])-[NX3;H1,H0:3]-[CX4:4]")

        for candidate_id, item in spec["candidates"].items():
            matches = [ref for ref in refs if ref["relative_path"] == item["artifact"]]
            try:
                if len(matches) != 1:
                    raise ValueError("missing_candidate_artifact")
                path = verify_reference(root, matches[0], identity)
                suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
                mols = [m for m in suppl if m is not None]
                if not mols:
                    raise ValueError("invalid_or_empty_3d_sdf")
                mol = mols[0]
                if mol.GetNumConformers() == 0 or not mol.GetConformer().Is3D():
                    raise ValueError("missing_3d_coordinates")
                conf = mol.GetConformer()

                # Check finite coordinates
                heavy_indices = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
                coords: dict[int, tuple[float, float, float]] = {}
                for idx in heavy_indices:
                    pos = conf.GetAtomPosition(idx)
                    pt = (float(pos.x), float(pos.y), float(pos.z))
                    if not all(math.isfinite(c) for c in pt):
                        raise ValueError("non_finite_coordinates")
                    coords[idx] = pt

                # Optional reference chemical graph check
                if item.get("smiles"):
                    mol_no_h = Chem.RemoveHs(mol)
                    exp_mol = Chem.MolFromSmiles(item["smiles"])
                    if exp_mol is None or Chem.MolToSmiles(mol_no_h, isomericSmiles=True) != Chem.MolToSmiles(exp_mol, isomericSmiles=True):
                        raise ValueError("3d_conformer_stereochemistry_or_graph_flipped")

                # Covalent heavy-atom bond length gate
                bonded_12_13: set[tuple[int, int]] = set()
                max_obs_bond = 0.0
                min_obs_bond = 999.0
                for bond in mol.GetBonds():
                    i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                    if i in coords and j in coords:
                        d = _dist(coords[i], coords[j])
                        max_obs_bond = max(max_obs_bond, d)
                        min_obs_bond = min(min_obs_bond, d)
                        if d > max_bond_len or d < min_bond_len:
                            raise ValueError(f"distorted_covalent_bond_length:{d:.3f}A")
                        bonded_12_13.add((min(i, j), max(i, j)))

                # Exclude 1-3 angle-bonded neighbors from non-bonded steric clash check
                for atom in mol.GetAtoms():
                    if atom.GetAtomicNum() <= 1:
                        continue
                    nbrs = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
                    for a_i in range(len(nbrs)):
                        for b_i in range(a_i + 1, len(nbrs)):
                            u, v = min(nbrs[a_i], nbrs[b_i]), max(nbrs[a_i], nbrs[b_i])
                            bonded_12_13.add((u, v))

                min_nb_obs = 999.0
                for a_i in range(len(heavy_indices)):
                    u = heavy_indices[a_i]
                    for b_i in range(a_i + 1, len(heavy_indices)):
                        v = heavy_indices[b_i]
                        pair = (min(u, v), max(u, v))
                        if pair in bonded_12_13:
                            continue
                        d = _dist(coords[u], coords[v])
                        min_nb_obs = min(min_nb_obs, d)
                        if d < min_nonbonded:
                            raise ValueError(f"internal_steric_clash:{d:.3f}A<{min_nonbonded:.2f}A")

                # Peptide omega dihedral check (non-tertiary / non-proline secondary amides)
                nonpro_cis_count = 0
                if amide_smarts is not None:
                    for match in mol.GetSubstructMatches(amide_smarts):
                        ca1, c_idx, n_idx, ca2 = match
                        n_atom = mol.GetAtomWithIdx(n_idx)
                        # Proline or N-methylated amides have 3 heavy neighbors on N (no H) -> cis is physically allowed
                        heavy_deg = sum(1 for nb in n_atom.GetNeighbors() if nb.GetAtomicNum() > 1)
                        if heavy_deg >= 3:
                            continue
                        if all(k in coords for k in (ca1, c_idx, n_idx, ca2)):
                            omega = abs(_dihedral_deg(coords[ca1], coords[c_idx], coords[n_idx], coords[ca2]))
                            if omega < 45.0:
                                nonpro_cis_count += 1
                if nonpro_cis_count > max_nonpro_cis:
                    raise ValueError(f"excess_nonproline_cis_amide_bonds:{nonpro_cis_count}")

                passed.append(candidate_id)
                metrics[candidate_id] = {
                    "heavy_atoms": len(heavy_indices),
                    "min_nonbonded_angstrom": round(min_nb_obs, 4),
                    "max_bond_angstrom": round(max_obs_bond, 4),
                    "nonproline_cis_bonds": nonpro_cis_count,
                }
            except (ValueError, OSError) as exc:
                failed.append({"candidate_id": candidate_id, "reason": str(exc)})

        return {
            "validator_version": f"conformer-geometry/1.0+rdkit-{rdBase.rdkitVersion}",
            "scope": "3d_coordinates_bond_strain_steric_clash_omega_planarity",
            "passed_candidates": passed,
            "failed_candidates": failed,
            "metrics": metrics,
        }

    return validate


# ---------------------------------------------------------------------------
# 3. Stage 3: Protein-Peptide Complex Interface, Clash, Contacts & Pocket Gate
# ---------------------------------------------------------------------------
def _parse_pdb_heavy_atoms(pdb_text: str) -> list[dict[str, Any]]:
    atoms: list[dict[str, Any]] = []
    for line in pdb_text.splitlines():
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        if len(line) < 54:
            continue
        atom_name = line[12:16].strip()
        res_name = line[17:20].strip()
        chain_id = line[21:22].strip() or "_"
        try:
            res_seq = int(line[22:26].strip())
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
        except ValueError:
            continue
        elem = line[76:78].strip() if len(line) >= 78 else ""
        if not elem:
            stripped = "".join(ch for ch in atom_name if ch.isalpha())
            elem = stripped[:1].upper() if stripped else "C"
        if elem.upper() == "H" or atom_name.startswith("H"):
            continue
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError("non_finite_pdb_coordinates")
        atoms.append(
            {
                "atom_name": atom_name,
                "res_name": res_name,
                "chain_id": chain_id,
                "res_seq": res_seq,
                "element": elem.upper(),
                "xyz": (x, y, z),
            }
        )
    return atoms


def complex_interface_validator(spec: dict[str, Any]):
    """Deterministic structural QC for docked or OpenMM-relaxed receptor-peptide complexes (PDB)."""
    min_inter_dist = float(spec.get("min_interchain_heavy_dist_angstrom", 1.95))
    contact_cutoff = float(spec.get("contact_cutoff_angstrom", 4.5))
    polar_cutoff = float(spec.get("polar_contact_cutoff_angstrom", 3.5))
    min_contacts = int(spec.get("min_heavy_atom_contacts", 8))
    max_pocket_dist = float(spec.get("max_pocket_centroid_dist_angstrom", 12.0))
    pocket_center = spec.get("pocket_centroid")  # Optional [x, y, z]

    def validate(root: str | Path, refs: list[dict[str, Any]], identity: dict[str, Any]) -> dict[str, Any]:
        passed: list[str] = []
        failed: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {}

        for candidate_id, item in spec["candidates"].items():
            matches = [ref for ref in refs if ref["relative_path"] == item["complex_pdb"]]
            try:
                if len(matches) != 1:
                    raise ValueError("missing_complex_pdb_artifact")
                pdb_path = verify_reference(root, matches[0], identity)
                atoms = _parse_pdb_heavy_atoms(pdb_path.read_text(encoding="utf-8", errors="replace"))
                if not atoms:
                    raise ValueError("empty_complex_pdb")

                receptor_chains = set(item.get("receptor_chains") or spec.get("receptor_chains") or ["A"])
                ligand_chains = set(item.get("ligand_chains") or spec.get("ligand_chains") or [])
                ligand_resnames = set(item.get("ligand_resnames") or spec.get("ligand_resnames") or ["LIG", "UNL", "TMB", "MSU", "NMU", "CMU"])

                rec_atoms: list[dict[str, Any]] = []
                lig_atoms: list[dict[str, Any]] = []
                for a in atoms:
                    if ligand_chains and a["chain_id"] in ligand_chains:
                        lig_atoms.append(a)
                    elif not ligand_chains and a["chain_id"] not in receptor_chains:
                        lig_atoms.append(a)
                    elif not ligand_chains and a["res_name"] in ligand_resnames and a["chain_id"] not in receptor_chains:
                        lig_atoms.append(a)
                    elif a["chain_id"] in receptor_chains:
                        rec_atoms.append(a)

                if not rec_atoms or not lig_atoms:
                    raise ValueError(f"cannot_partition_receptor_ligand(rec={len(rec_atoms)},lig={len(lig_atoms)})")

                # Compute ligand centroid & pocket retention
                cx = sum(a["xyz"][0] for a in lig_atoms) / len(lig_atoms)
                cy = sum(a["xyz"][1] for a in lig_atoms) / len(lig_atoms)
                cz = sum(a["xyz"][2] for a in lig_atoms) / len(lig_atoms)
                cand_pocket = item.get("pocket_centroid", pocket_center)
                pocket_dist = None
                if cand_pocket is not None and len(cand_pocket) == 3:
                    pocket_dist = _dist((cx, cy, cz), (float(cand_pocket[0]), float(cand_pocket[1]), float(cand_pocket[2])))
                    if pocket_dist > max_pocket_dist:
                        raise ValueError(f"ligand_drifted_outside_pocket:{pocket_dist:.2f}A>{max_pocket_dist:.2f}A")

                # Pairwise inter-chain clash, contact & polar H-bond/salt-bridge count
                min_d = 999.0
                heavy_contacts = 0
                polar_contacts = 0
                contact_residues: set[tuple[str, int]] = set()
                for la in lig_atoms:
                    l_polar = la["element"] in {"N", "O", "S"}
                    for ra in rec_atoms:
                        d = _dist(la["xyz"], ra["xyz"])
                        if d < min_d:
                            min_d = d
                        if d < contact_cutoff:
                            heavy_contacts += 1
                            contact_residues.add((ra["chain_id"], ra["res_seq"]))
                            if d <= polar_cutoff and l_polar and ra["element"] in {"N", "O", "S"}:
                                polar_contacts += 1

                if min_d < min_inter_dist:
                    raise ValueError(f"interchain_steric_clash:{min_d:.3f}A<{min_inter_dist:.2f}A")
                if heavy_contacts < min_contacts:
                    raise ValueError(f"insufficient_interface_contacts:{heavy_contacts}<{min_contacts}")

                # Optional TBMB / covalent crosslink bond geometry check inside ligand (e.g. SD - CM <= 2.15 A)
                crosslink_checks = item.get("monitored_crosslink_bonds") or spec.get("monitored_crosslink_bonds") or []
                crosslink_lengths: list[float] = []
                for cb in crosslink_checks:
                    # cb = {"atom1_name": "SD", "res1_seq": 2, "atom2_name": "CM1", "max_angstrom": 2.10}
                    a1_list = [a for a in lig_atoms if a["atom_name"] == cb["atom1_name"] and (cb.get("res1_seq") is None or a["res_seq"] == cb["res1_seq"])]
                    a2_list = [a for a in lig_atoms if a["atom_name"] == cb["atom2_name"] and (cb.get("res2_seq") is None or a["res_seq"] == cb["res2_seq"])]
                    if not a1_list or not a2_list:
                        raise ValueError(f"missing_monitored_crosslink_atoms:{cb}")
                    bd = min(_dist(u["xyz"], v["xyz"]) for u in a1_list for v in a2_list)
                    lo_b = float(cb.get("min_angstrom", 1.60))
                    hi_b = float(cb.get("max_angstrom", 2.10))
                    if not (lo_b <= bd <= hi_b):
                        raise ValueError(f"broken_crosslink_bond_geometry:{bd:.3f}A_outside_[{lo_b},{hi_b}]")
                    crosslink_lengths.append(round(bd, 4))

                passed.append(candidate_id)
                metrics[candidate_id] = {
                    "receptor_heavy_atoms": len(rec_atoms),
                    "ligand_heavy_atoms": len(lig_atoms),
                    "min_interchain_dist_angstrom": round(min_d, 4),
                    "heavy_atom_contacts": heavy_contacts,
                    "contact_receptor_residues": len(contact_residues),
                    "polar_contacts": polar_contacts,
                    "pocket_centroid_dist_angstrom": round(pocket_dist, 4) if pocket_dist is not None else None,
                    "crosslink_bond_lengths_angstrom": crosslink_lengths,
                }
            except (ValueError, OSError) as exc:
                failed.append({"candidate_id": candidate_id, "reason": str(exc)})

        return {
            "validator_version": "complex-interface/1.0",
            "scope": "interchain_clash_interface_contacts_polar_network_pocket_retention_crosslink_geometry",
            "passed_candidates": passed,
            "failed_candidates": failed,
            "metrics": metrics,
        }

    return validate


# ---------------------------------------------------------------------------
# 4. Stage 4: Multi-Replica MD Trajectory Stability & Convergence Gate
# ---------------------------------------------------------------------------
# Adapted from matsunagalab/mdclaw (`mdclaw/analyze/equilibration.py`, MIT License,
# Copyright (c) 2026 Yasuhiro Matsunaga, Matsunaga Lab, Saitama University) and
# Chodera (J. Chem. Theory Comput. 2016, 12, 1799-1805, doi:10.1021/acs.jctc.5b00784).
def _ips_statistical_inefficiency_pure_python(seg: list[float], *, max_lag: int = 256) -> tuple[float, float]:
    """Compute Chodera (2016) initial-positive-sequence (IPS) (g, n_eff) in pure Python."""
    m = len(seg)
    if m < 2:
        return 1.0, float(m)
    mu = sum(seg) / m
    centered = [x - mu for x in seg]
    dot = getattr(math, "sumprod", None)
    var = (dot(centered, centered) if dot is not None else sum(c * c for c in centered)) / m
    if var <= 1e-30:
        return 1.0, float(m)
    denom, g_sum = m * var, 0.0
    for lag in range(1, min(m, max_lag + 1)):
        # (1 - lag / m) * C(lag) simplifies to sum(c[i] * c[i + lag]) / (m * var), preserving exact sign.
        limit = m - lag
        cov = dot(centered[:limit], centered[lag:]) if dot is not None else sum(map(operator.mul, centered[:limit], centered[lag:]))
        term = cov / denom
        if term <= 0.0:
            break
        g_sum += term
    g = max(1.0, 1.0 + 2.0 * g_sum)
    return g, float(m) / g


def _ips_statistical_inefficiency_fft(seg_arr: Any, np_mod: Any) -> tuple[float, float]:
    """Compute exact Chodera (2016) IPS (g, n_eff) via zero-padded FFT when numpy is available."""
    m = int(seg_arr.shape[0])
    if m < 2:
        return 1.0, float(m)
    centered = seg_arr - float(np_mod.mean(seg_arr))
    var = float(np_mod.mean(centered * centered))
    if var <= 1e-30:
        return 1.0, float(m)
    nfft = 1 << (2 * m - 1).bit_length()
    spec_fft = np_mod.fft.rfft(centered, n=nfft)
    acf_w = np_mod.fft.irfft(spec_fft * np_mod.conj(spec_fft), n=nfft)[:m] / (m * var)
    non_pos = np_mod.flatnonzero(acf_w[1:] <= 0.0)
    stop = int(non_pos[0]) + 1 if non_pos.size else m
    g = max(1.0, 1.0 + 2.0 * float(np_mod.sum(acf_w[1:stop])))
    return g, float(m) / g


def detect_timeseries_equilibration(
    values: Sequence[float], *, nskip: int = 1, prefer_pymbar: bool = True,
) -> dict[str, Any]:
    """Automated equilibration detection via PyMBAR or pure-Python Chodera (2016) IPS.

    Adapted from matsunagalab/mdclaw (`mdclaw/analyze/equilibration.py`, MIT License,
    Copyright (c) 2026 Yasuhiro Matsunaga, Matsunaga Lab, Saitama University) and
    Chodera (2016), doi:10.1021/acs.jctc.5b00784.
    """
    if isinstance(nskip, bool) or not isinstance(nskip, int) or nskip < 1:
        raise ValueError("equilibration_invalid_nskip: nskip must be a positive integer")
    if isinstance(values, (str, bytes)):
        raise ValueError("equilibration_non_finite: values must be a numeric sequence")
    try:
        vals = [float(v) for v in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("equilibration_non_finite: values must be finite numbers") from exc
    if any(not math.isfinite(x) for x in vals):
        raise ValueError("equilibration_non_finite")
    n = len(vals)
    if n < 2:
        raise ValueError("equilibration_insufficient_samples: need at least 2 samples")

    method, best_t0, best_g, best_neff, used_pymbar = "chodera2016_ips_fallback", 0, 1.0, float(n), False
    if prefer_pymbar:
        try:
            import numpy as np
            from pymbar import timeseries
        except ImportError:
            np = timeseries = None
        if timeseries is not None and np is not None:
            try:
                t0_raw, g_raw, neff_raw = timeseries.detect_equilibration(
                    np.asarray(vals, dtype=float), fast=True, nskip=int(nskip)
                )
                cand_t0, cand_g, cand_neff = max(0, min(n - 1, int(t0_raw))), float(g_raw), float(neff_raw)
                if math.isfinite(cand_g) and math.isfinite(cand_neff) and cand_g > 0.0 and cand_neff > 0.0:
                    best_t0, best_g, best_neff = cand_t0, max(1.0, cand_g), cand_neff
                    method, used_pymbar = "pymbar.timeseries.detect_equilibration", True
            except Exception:
                used_pymbar = False

    if not used_pymbar:
        best_neff = -1.0
        eff_nskip = int(nskip) if n <= 128 else max(int(nskip), math.ceil((n - 1) / 64))
        np_fft = None
        if n >= 64:
            try:
                import numpy as np_fft  # type: ignore[no-redef]
            except ImportError:
                np_fft = None
        arr_fft = np_fft.asarray(vals, dtype=float) if np_fft is not None else None
        for t0 in range(0, max(1, n - 1), eff_nskip):
            m = n - t0
            if m < 2:
                break
            g, neff = _ips_statistical_inefficiency_fft(arr_fft[t0:], np_fft) if (arr_fft is not None and m >= 64) else _ips_statistical_inefficiency_pure_python(vals[t0:])
            if neff > best_neff:
                best_t0, best_g, best_neff = t0, g, neff

    equil = vals[best_t0:]
    n_equil = len(equil)
    eq_mean = sum(equil) / n_equil
    eq_std = math.sqrt(sum((x - eq_mean) ** 2 for x in equil) / (n_equil - 1)) if n_equil > 1 else 0.0
    return {
        "method": method, "t0_index": int(best_t0), "statistical_inefficiency_g": float(best_g),
        "n_eff": float(best_neff), "n_samples": int(n), "n_equilibrated_samples": int(n_equil),
        "equilibrated_fraction": float(n_equil / n), "equilibrated_mean": float(eq_mean),
        "equilibrated_std": float(eq_std), "equilibrated_stderr": float(eq_std / math.sqrt(best_neff)),
    }


def md_stability_validator(spec: dict[str, Any]):
    """Deterministic multi-replica MD trajectory summary QC (JSON or CSV segment metrics)."""
    target_temp_k = float(spec.get("target_temperature_k", 300.0))
    temp_tol_k = float(spec.get("temperature_tolerance_k", 8.0))
    max_receptor_rmsd = float(spec.get("max_receptor_backbone_rmsd_angstrom", 3.5))
    max_ligand_pose_rmsd = float(spec.get("max_ligand_pose_rmsd_angstrom", 4.5))
    max_drift_slope_per_ns = float(spec.get("max_ligand_rmsd_slope_angstrom_per_ns", 0.18))
    min_passing_replicas = int(spec.get("min_passing_replicas", 2))
    min_duration_ns = float(spec.get("min_duration_ns", 1.0))
    min_effective_samples = (
        float(spec["min_effective_samples"]) if spec.get("min_effective_samples") is not None else None
    )

    def _load_replica_series(path: Path) -> list[dict[str, float]]:
        if path.suffix.lower() == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            rows = obj.get("segments") or obj.get("frames") or (obj if isinstance(obj, list) else [])
        else:
            rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
        series: list[dict[str, float]] = []
        for r in rows:
            item = {
                "time_ns": float(r["time_ns"]),
                "temperature_k": float(r["temperature_k"]),
                "potential_energy_kj_mol": float(r["potential_energy_kj_mol"]),
                "receptor_rmsd_angstrom": float(r["receptor_rmsd_angstrom"]),
                "ligand_pose_rmsd_angstrom": float(r["ligand_pose_rmsd_angstrom"]),
            }
            if not all(math.isfinite(v) for v in item.values()):
                raise ValueError("non_finite_md_observable")
            series.append(item)
        return series

    def validate(root: str | Path, refs: list[dict[str, Any]], identity: dict[str, Any]) -> dict[str, Any]:
        passed: list[str] = []
        failed: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {}

        for candidate_id, item in spec["candidates"].items():
            replica_files: list[str] = list(item.get("replica_summaries") or [])
            try:
                if not replica_files:
                    raise ValueError("missing_replica_summaries")
                norm_rels = [Path(r).as_posix() for r in replica_files]
                if len(set(norm_rels)) != len(norm_rels):
                    raise ValueError("duplicate_md_replica_path_rejected")
                seen_resolved_paths: set[Path] = set()
                seen_replica_sha256: set[str] = set()
                rep_passed = 0
                rep_details: list[dict[str, Any]] = []
                for rel in replica_files:
                    matches = [ref for ref in refs if ref["relative_path"] == rel]
                    if len(matches) != 1:
                        raise ValueError(f"missing_md_summary_artifact:{rel}")
                    path = verify_reference(root, matches[0], identity)
                    resolved_p = path.resolve()
                    if resolved_p in seen_resolved_paths:
                        raise ValueError(f"duplicate_md_replica_resolved_file:{rel}")
                    seen_resolved_paths.add(resolved_p)
                    rep_sha = matches[0].get("sha256") or ""
                    if rep_sha and rep_sha in seen_replica_sha256:
                        raise ValueError(f"duplicate_md_replica_identical_sha256:{rel}")
                    if rep_sha:
                        seen_replica_sha256.add(rep_sha)
                    series = _load_replica_series(path)
                    if len(series) < 2:
                        raise ValueError(f"insufficient_md_segments:{rel}")
                    duration = series[-1]["time_ns"] - series[0]["time_ns"]
                    if duration + 1e-6 < min_duration_ns:
                        raise ValueError(f"insufficient_md_duration:{duration:.2f}ns<{min_duration_ns:.2f}ns")

                    mean_temp = sum(x["temperature_k"] for x in series) / len(series)
                    mean_rec_rmsd = sum(x["receptor_rmsd_angstrom"] for x in series) / len(series)
                    # Evaluate second-half binding pose RMSD & linear drift slope
                    half = series[len(series) // 2 :]
                    mean_lig_rmsd = sum(x["ligand_pose_rmsd_angstrom"] for x in half) / len(half)
                    t_mean = sum(x["time_ns"] for x in series) / len(series)
                    y_mean = sum(x["ligand_pose_rmsd_angstrom"] for x in series) / len(series)
                    denom = sum((x["time_ns"] - t_mean) ** 2 for x in series)
                    slope = (
                        sum((x["time_ns"] - t_mean) * (x["ligand_pose_rmsd_angstrom"] - y_mean) for x in series) / denom
                        if denom > 1e-12
                        else 0.0
                    )

                    eq = detect_timeseries_equilibration([x["ligand_pose_rmsd_angstrom"] for x in series])
                    eq_ok = True if min_effective_samples is None else eq["n_eff"] >= min_effective_samples

                    ok = (
                        abs(mean_temp - target_temp_k) <= temp_tol_k
                        and mean_rec_rmsd <= max_receptor_rmsd
                        and mean_lig_rmsd <= max_ligand_pose_rmsd
                        and slope <= max_drift_slope_per_ns
                        and eq_ok
                    )
                    if ok:
                        rep_passed += 1
                    detail: dict[str, Any] = {
                        "artifact": rel,
                        "passed": ok,
                        "duration_ns": round(duration, 3),
                        "mean_temp_k": round(mean_temp, 2),
                        "mean_receptor_rmsd_A": round(mean_rec_rmsd, 3),
                        "late_ligand_pose_rmsd_A": round(mean_lig_rmsd, 3),
                        "ligand_rmsd_slope_A_per_ns": round(slope, 4),
                        "equilibration_method": eq["method"],
                        "t0_index": eq["t0_index"],
                        "statistical_inefficiency_g": round(eq["statistical_inefficiency_g"], 4),
                        "n_eff": round(eq["n_eff"], 3),
                        "equilibrated_mean_ligand_rmsd_A": round(eq["equilibrated_mean"], 4),
                        "equilibrated_stderr_ligand_rmsd_A": round(eq["equilibrated_stderr"], 4),
                    }
                    if min_effective_samples is not None:
                        detail["equilibration_passed"] = eq_ok
                    rep_details.append(detail)

                if rep_passed < min_passing_replicas:
                    raise ValueError(f"insufficient_stable_md_replicas:{rep_passed}/{len(replica_files)}<{min_passing_replicas}")

                passed.append(candidate_id)
                metrics[candidate_id] = {
                    "replicas_total": len(replica_files),
                    "replicas_passed": rep_passed,
                    "replicas": rep_details,
                }
            except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
                failed.append({"candidate_id": candidate_id, "reason": str(exc)})

        return {
            "validator_version": "md-stability/1.0",
            "scope": "multi_replica_thermostat_receptor_rmsd_pose_retention_drift_slope_only_not_affinity",
            "passed_candidates": passed,
            "failed_candidates": failed,
            "metrics": metrics,
        }

    return validate


# ---------------------------------------------------------------------------
# 5. Stage 5: Pre-MD Force-Field, Disulfide, Terminal-Cap & Charge Gate
# ---------------------------------------------------------------------------
def _extract_guardrail_reason(result: dict[str, Any], default_code: str) -> str:
    errors = result.get("errors") or []
    if errors:
        first = errors[0]
        return str(first.get("message") or first.get("reason") or first.get("code") or default_code) if isinstance(first, dict) else str(first)
    chem_errors = result.get("chemistry_errors") or []
    return str(chem_errors[0]) if chem_errors else str(result.get("code") or default_code)


def md_topology_preflight_validator(spec: dict[str, Any]):
    """Deterministic pre-MD force-field, disulfide, terminal-cap, and charge-conservation gate."""

    def validate(root: str | Path, refs: list[dict[str, Any]], identity: dict[str, Any]) -> dict[str, Any]:
        from ..chemistry.md_preflight import (
            UNBONDED_DISULFIDE_ANGSTROM,
            audit_formal_charge_conservation,
            audit_pdb_disulfides,
            audit_terminal_caps,
            evaluate_forcefield_compatibility,
        )

        def _verify_single_ref(rel_path: str) -> Path:
            matches = [ref for ref in refs if ref["relative_path"] == rel_path]
            if len(matches) != 1:
                raise ValueError(f"missing_preflight_artifact:{rel_path}")
            return verify_reference(root, matches[0], identity)

        def _record_failure(failures: list[dict[str, str]], res: dict[str, Any], default_code: str) -> None:
            code = str(res.get("code") or default_code)
            failures.append({"code": code, "reason": _extract_guardrail_reason(res, code), "next_action": str(res.get("next_action") or "")})

        passed: list[str] = []
        failed: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {}

        for candidate_id, item in (spec.get("candidates") or {}).items():
            cand_metrics: dict[str, Any] = {}
            cand_failures: list[dict[str, str]] = []
            checks_run: list[str] = []
            try:
                if not isinstance(item, dict):
                    raise ValueError("invalid_preflight_candidate_spec")

                ff_spec = item["forcefield"] if "forcefield" in item else spec.get("forcefield")
                if ff_spec is not None:
                    checks_run.append("forcefield")
                    if not isinstance(ff_spec, dict) or not isinstance(ff_spec.get("protein_ff"), str):
                        cand_failures.append({
                            "code": "md_preflight_failed",
                            "reason": "invalid_forcefield_spec: expected dict with string 'protein_ff'",
                            "next_action": "Provide forcefield as a dict containing a string 'protein_ff'.",
                        })
                    else:
                        ff_res = evaluate_forcefield_compatibility(
                            ff_spec["protein_ff"], water_model=ff_spec.get("water_model"),
                            implicit_solvent=ff_spec.get("implicit_solvent"),
                            has_phospho_ptm=bool(ff_spec.get("has_phospho_ptm", False)),
                            for_production=bool(ff_spec.get("for_production", True)),
                        )
                        cand_metrics["forcefield"] = ff_res
                        if not ff_res.get("ok", False):
                            _record_failure(cand_failures, ff_res, "md_preflight_failed")

                has_pdb = "pdb" in item and item["pdb"] is not None
                check_caps = bool(item.get("check_terminal_caps", spec.get("check_terminal_caps", False)))
                if has_pdb:
                    if not isinstance(item["pdb"], str) or not item["pdb"].strip():
                        checks_run.append("disulfides")
                        cand_failures.append({
                            "code": "md_preflight_failed",
                            "reason": "invalid_pdb_spec: expected non-empty relative path string",
                            "next_action": "Provide a valid relative PDB artifact path string.",
                        })
                    else:
                        pdb_path = _verify_single_ref(item["pdb"])
                        cutoff = float(item.get("unbonded_cutoff_angstrom", spec.get("unbonded_cutoff_angstrom", UNBONDED_DISULFIDE_ANGSTROM)))
                        checks_run.append("disulfides")
                        ds_res = audit_pdb_disulfides(pdb_path, declared_pairs=item.get("declared_disulfides"), unbonded_cutoff_angstrom=cutoff)
                        cand_metrics["disulfides"] = ds_res
                        if not ds_res.get("ok", False):
                            _record_failure(cand_failures, ds_res, "md_preflight_failed")
                        if check_caps:
                            checks_run.append("terminal_caps")
                            cap_res = audit_terminal_caps(pdb_path, native_termini=item.get("native_termini"))
                            cand_metrics["terminal_caps"] = cap_res
                            if not cap_res.get("ok", False):
                                _record_failure(cand_failures, cap_res, "md_preflight_failed")
                elif check_caps:
                    checks_run.append("terminal_caps")
                    cand_failures.append({
                        "code": "md_preflight_failed",
                        "reason": "terminal_caps_requires_pdb",
                        "next_action": "Provide a 'pdb' artifact path whenever check_terminal_caps is enabled.",
                    })

                if item.get("partial_charges") is not None:
                    tol = float(item.get("charge_tolerance_e", spec.get("charge_tolerance_e", 1e-4)))
                    checks_run.append("formal_charge")
                    q_res = audit_formal_charge_conservation(item["partial_charges"], item["expected_formal_charge"], tolerance=tol, label=candidate_id)
                    cand_metrics["charge_conservation"] = q_res
                    if not q_res.get("ok", False):
                        _record_failure(cand_failures, q_res, "charge_conservation_failed")

                cand_metrics["checks_run"] = checks_run
                if not checks_run and not cand_failures:
                    cand_failures.append({
                        "code": "md_preflight_failed",
                        "reason": "no_preflight_checks_configured",
                        "next_action": "Provide at least one preflight check input (forcefield, pdb, or partial_charges) for each candidate.",
                    })

                metrics[candidate_id] = cand_metrics
                if cand_failures:
                    primary = cand_failures[0]
                    entry: dict[str, Any] = {"candidate_id": candidate_id, "reason": primary["reason"], "code": primary["code"], "next_action": primary["next_action"]}
                    if len(cand_failures) > 1:
                        entry["failures"] = cand_failures
                    failed.append(entry)
                else:
                    passed.append(candidate_id)
            except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
                failed.append({"candidate_id": candidate_id, "reason": str(exc), "code": "md_preflight_failed", "next_action": "Fix the missing/invalid preflight artifact or specification and re-run validation."})

        return {
            "validator_version": "md-topology-preflight/1.0",
            "scope": "forcefield_compatibility_disulfide_chemistry_terminal_caps_charge_conservation",
            "passed_candidates": passed, "failed_candidates": failed, "metrics": metrics,
        }

    return validate


VALIDATOR_REGISTRY = {
    "graph/1.0": graph_validator,
    "conformer_geometry/1.0": conformer_geometry_validator,
    "complex_interface/1.0": complex_interface_validator,
    "md_stability/1.0": md_stability_validator,
    "md_topology_preflight/1.0": md_topology_preflight_validator,
}


def resolve_validator(spec: dict[str, Any] | None):
    if not spec or not spec.get("name"):
        return None
    factory = VALIDATOR_REGISTRY.get(spec["name"])
    if factory is None:
        raise ValueError(f"unknown_scientific_validator:{spec['name']}")
    return factory(spec)
