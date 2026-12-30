"""Macrocycle chameleonicity & dual-solvent 3D-PSA permeability engine (PepPilot Open Research Track #6).

Models the dynamic conformational switch of cyclic/bRo5 macrocycles between an
**open polar state in water** (solubility) and a **closed IMHB-shielded state in an
apolar environment (chloroform / hexane)** by computing:

- ``3d_psa_open_A2``   : solvent-accessible polar surface area (3D-PSA) of the polar (water) ensemble
- ``3d_psa_closed_A2`` : 3D-PSA of the apolar (CHCl3) ensemble
- ``delta_3d_psa_A2``  : ``3d_psa_open_A2 - 3d_psa_closed_A2`` (chameleonic drop)
- ``imhb_switch_count``: number of embedded conformers that gain at least one IMHB in the apolar phase
- radius of gyration (Rg) in both phases, optional hexane phase

Two backends are supported:

1. **Deterministic CPU RDKit baseline** (default, zero external binaries): ETKDGv3 macrocycle
   embedding followed by two independent MMFF94 minimisations of every conformer, one with a
   high dielectric constant (water, eps=78.4) and one with a low dielectric constant
   (CHCl3, eps=4.8; optional hexane eps=1.9). Boltzmann-weighted 3D-PSA / IMHB / Rg are
   computed per phase. Falls back to pure-steric UFF relaxation when MMFF94 parameters are
   unavailable for a molecule.
2. **Optional GFN2-xTB ALPB backend** (``backend="xtb_gfn2_alpb"`` or ``"auto"``): single-point
   ``xtb --gfn 2 --alpb water|chcl3|hexane`` energies on the UFF-relaxed conformer pool,
   used for the Boltzmann weights of each phase. Requires the ``xtb`` binary on ``PATH``;
   when explicitly requested and unavailable, the call fails closed.

All heavy imports (RDKit, numpy for the benchmark statistics) are lazy, and invalid chemistry
(SMILES parse failure, empty string, disconnected graph, exceeding the heavy-atom cap) fails
closed with ``ValueError``.  No experimental permeability or ML affinity is fabricated: the
``chameleonicity_proxy_score`` is a transparent physics-only proxy in [0, 1] and must never
be reported as an experimental PAMPA/Caco-2 readout.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

VERSION = "1.0.0"
DEFAULT_NUM_CONFORMERS = 16
DEFAULT_ENERGY_WINDOW_KCAL = 5.0
DEFAULT_RANDOM_SEED = 20260401
DEFAULT_THREADS = 8
MAX_CACHE_ENTRIES = 256
MAX_HEAVY_ATOMS = 1500
MIN_NUM_CONFORMERS = 1
MAX_NUM_CONFORMERS = 64
MIN_ENERGY_WINDOW_KCAL = 0.5
MAX_ENERGY_WINDOW_KCAL = 20.0

DIELECTRIC_WATER = 78.4
DIELECTRIC_CHCL3 = 4.8
DIELECTRIC_HEXANE = 1.9
SOLVENT_DIELECTRIC = {
    "water": DIELECTRIC_WATER,
    "chcl3": DIELECTRIC_CHCL3,
    "hexane": DIELECTRIC_HEXANE,
}
SUPPORTED_BACKENDS = ("rdkit_mmff_dielectric", "xtb_gfn2_alpb", "auto")

IMHB_MAX_HA_DIST_A = 2.5
IMHB_MAX_DA_DIST_A = 3.5
IMHB_MIN_DHA_ANGLE_DEG = 120.0
IMHB_MIN_GRAPH_BONDS = 3
SASA_EXPOSED_H_THRESHOLD_A2 = 1.0

EH_TO_KCAL = 627.509474
RT_KCAL_MOL_298K = 0.0019872041 * 298.15

# Physics-proxy thresholds (mirrored from the chameleonic 4D-IMHB reward definition).
PROXY_DELTA_3D_PSA_MIN_A2 = 15.0
PROXY_CLOSED_PSA_MAX_A2 = 140.0

_XTB_ETOT_RE = re.compile(r"TOTAL ENERGY\s+([-0-9.]+)\s+Eh")

_CACHE_LOCK = threading.Lock()
_RESULT_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _resolve_xtb_bin() -> str | None:
    return shutil.which("xtb")


def _xtb_gfn2_alpb_single_point(
    xtb_bin: str, mol: Any, conf_id: int, charge: int, solvent: str
) -> tuple[float | None, float | None]:
    """Run a deterministic single-point GFN2-xTB ALPB calculation in water / chcl3 / hexane."""
    if solvent not in SOLVENT_DIELECTRIC:
        raise ValueError(f"Unsupported ALPB solvent: {solvent!r}")
    conf = mol.GetConformer(conf_id)
    lines = [str(mol.GetNumAtoms()), "mol"]
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        lines.append(f"{atom.GetSymbol()} {pos.x:.6f} {pos.y:.6f} {pos.z:.6f}")
    xyz_text = "\n".join(lines) + "\n"

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    with tempfile.TemporaryDirectory(prefix="peppilot_cham_") as td:
        xyz_path = Path(td) / "mol.xyz"
        xyz_path.write_text(xyz_text, encoding="utf-8")
        proc = subprocess.run(
            [xtb_bin, str(xyz_path), "--chrg", str(charge), "--gfn", "2", "--alpb", solvent, "-P", "1"],
            cwd=td,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        if proc.returncode != 0:
            return None, None
        m_tot = _XTB_ETOT_RE.search(proc.stdout)
        e_tot = float(m_tot.group(1)) * EH_TO_KCAL if m_tot else None
        return e_tot, None


def _validate_inputs(
    smiles: str,
    num_conformers: int,
    energy_window_kcal: float,
    random_seed: int,
    backend: str,
    apolar_solvent: str,
    include_hexane: bool,
) -> tuple[str, int, float, int, str, str, bool]:
    """Fail-closed scalar argument validation (before any RDKit call)."""
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("smiles must be a nonempty string.")
    if not isinstance(backend, str) or backend.strip().lower() not in SUPPORTED_BACKENDS:
        raise ValueError(f"backend must be one of {SUPPORTED_BACKENDS}, got {backend!r}")
    if not isinstance(apolar_solvent, str) or apolar_solvent.strip().lower() not in ("chcl3", "hexane"):
        raise ValueError("apolar_solvent must be 'chcl3' or 'hexane'.")
    try:
        n_conf = int(num_conformers)
    except (TypeError, ValueError) as exc:
        raise ValueError("num_conformers must be an integer.") from exc
    if isinstance(num_conformers, bool) or not (MIN_NUM_CONFORMERS <= n_conf <= MAX_NUM_CONFORMERS):
        raise ValueError(f"num_conformers must be between {MIN_NUM_CONFORMERS} and {MAX_NUM_CONFORMERS}.")
    try:
        e_win = float(energy_window_kcal)
    except (TypeError, ValueError) as exc:
        raise ValueError("energy_window_kcal must be a number.") from exc
    if not math.isfinite(e_win) or not (MIN_ENERGY_WINDOW_KCAL <= e_win <= MAX_ENERGY_WINDOW_KCAL):
        raise ValueError(
            f"energy_window_kcal must be between {MIN_ENERGY_WINDOW_KCAL} and {MAX_ENERGY_WINDOW_KCAL}."
        )
    try:
        seed = int(random_seed)
    except (TypeError, ValueError) as exc:
        raise ValueError("random_seed must be an integer.") from exc
    if isinstance(random_seed, bool) or not (1 <= seed <= 2147483647):
        raise ValueError("random_seed must be a positive 32-bit integer.")
    return (
        smiles.strip(),
        n_conf,
        e_win,
        seed,
        backend.strip().lower(),
        apolar_solvent.strip().lower(),
        bool(include_hexane),
    )


def _parse_molecule(smiles: str) -> tuple[Any, str]:
    """Parse & canonicalise SMILES, failing closed on invalid/disconnected chemistry."""
    from rdkit import Chem

    mol_raw = Chem.MolFromSmiles(smiles)
    if mol_raw is None:
        raise ValueError(f"Invalid molecular SMILES: {smiles[:120]!r}")
    if mol_raw.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
        raise ValueError(f"Molecule exceeds {MAX_HEAVY_ATOMS} heavy atoms.")
    if len(Chem.GetMolFrags(mol_raw)) != 1:
        raise ValueError("Expected one connected molecular graph.")
    mol_2d = Chem.RemoveHs(mol_raw)
    canonical = Chem.MolToSmiles(mol_2d, canonical=True, isomericSmiles=True)
    return mol_2d, canonical


def _embed_uff_pool(
    mol_2d: Any,
    num_conformers: int,
    random_seed: int,
) -> tuple[Any, list[int], bool]:
    """ETKDGv3 macrocycle embedding + pure-steric UFF relaxation (returns mol with Hs, conf ids)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(mol_2d)
    params = AllChem.ETKDGv3()
    params.useMacrocycleTorsions = True
    params.useBasicKnowledge = True
    params.randomSeed = random_seed
    params.numThreads = DEFAULT_THREADS
    params.pruneRmsThresh = -1.0

    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params))
    used_random_coords = False
    if not conf_ids:
        params.useRandomCoords = True
        used_random_coords = True
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params))
    if not conf_ids:
        raise ValueError("RDKit ETKDGv3 failed to embed any 3D conformers for this molecule.")

    uff_res = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=DEFAULT_THREADS, maxIters=150)
    valid_cids = [
        int(cid)
        for cid, (not_conv, energy) in zip(conf_ids, uff_res)
        if not_conv != -1 and math.isfinite(float(energy))
    ]
    if not valid_cids:
        valid_cids = [int(cid) for cid in conf_ids]
    return mol, valid_cids, used_random_coords


def _identify_amide_chemistry(mol: Any) -> tuple[set[int], set[int], set[int]]:
    """Return (amide_N_indices, n_substituted_amide_N_indices, n_methyl_amide_N_indices)."""
    from rdkit import Chem

    amide_n: set[int] = set()
    carbonyl_c: set[int] = set()
    for carbon in mol.GetAtoms():
        if carbon.GetAtomicNum() != 6:
            continue
        has_carbonyl_o = any(
            b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(carbon).GetAtomicNum() == 8
            for b in carbon.GetBonds()
        )
        if not has_carbonyl_o:
            continue
        for bond in carbon.GetBonds():
            neighbor = bond.GetOtherAtom(carbon)
            if neighbor.GetAtomicNum() == 7 and bond.GetBondType() == Chem.BondType.SINGLE:
                amide_n.add(neighbor.GetIdx())
                carbonyl_c.add(carbon.GetIdx())

    n_subst: set[int] = set()
    n_me: set[int] = set()
    for idx in amide_n:
        nitrogen = mol.GetAtomWithIdx(idx)
        heavy_nbs = [nb for nb in nitrogen.GetNeighbors() if nb.GetAtomicNum() > 1]
        h_nbs = [nb for nb in nitrogen.GetNeighbors() if nb.GetAtomicNum() == 1]
        if len(h_nbs) == 0 and len(heavy_nbs) >= 3:
            n_subst.add(idx)
        for nb in heavy_nbs:
            if nb.GetAtomicNum() != 6 or nb.GetIdx() in carbonyl_c:
                continue
            bond = mol.GetBondBetweenAtoms(idx, nb.GetIdx())
            if bond is None or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            c_heavy = sum(1 for x in nb.GetNeighbors() if x.GetAtomicNum() > 1)
            c_h = sum(1 for x in nb.GetNeighbors() if x.GetAtomicNum() == 1)
            if c_heavy == 1 and c_h == 3:
                n_me.add(idx)
    return amide_n, n_subst, n_me


def _identify_donors_and_acceptors(mol: Any, amide_n: set[int]) -> tuple[list[tuple[int, int, bool]], list[int]]:
    """Return donor (D_idx, H_idx, is_amide_nh) pairs and acceptor heavy-atom indices."""
    donors: list[tuple[int, int, bool]] = []
    acceptors: list[int] = []
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        an = atom.GetAtomicNum()
        if an not in (7, 8):
            continue
        is_amide = idx in amide_n
        for nb in atom.GetNeighbors():
            if nb.GetAtomicNum() == 1:
                donors.append((idx, nb.GetIdx(), is_amide))
        if (an == 8 and atom.GetFormalCharge() <= 0) or (
            an == 7 and atom.GetFormalCharge() <= 0 and atom.GetTotalDegree() <= 3
        ):
            acceptors.append(idx)
    return donors, acceptors


def _analyze_conformer(
    mol: Any,
    conf_id: int,
    donors: list[tuple[int, int, bool]],
    acceptors: list[int],
    dist_mat: Any,
    radii: list[float],
    sasa_opts: Any,
    polar_atom_indices: set[int],
    total_amide_n: int,
    n_subst_amide_count: int,
    total_amide_nh_h: int,
    tpsa_2d: float,
) -> dict[str, Any]:
    """3D IMHB + Shrake-Rupley SASA-based 3D-PSA metrics for one conformer."""
    from rdkit.Chem import Descriptors3D, rdFreeSASA

    conf = mol.GetConformer(conf_id)
    coords = conf.GetPositions()

    imhb_pairs = 0
    shielded_donor_h: set[int] = set()
    shielded_amide_nh_h: set[int] = set()

    for d_idx, h_idx, is_amide in donors:
        p_d = coords[d_idx]
        p_h = coords[h_idx]
        u_x, u_y, u_z = p_d[0] - p_h[0], p_d[1] - p_h[1], p_d[2] - p_h[2]
        u_norm = math.sqrt(u_x * u_x + u_y * u_y + u_z * u_z)
        if u_norm < 1e-6:
            continue
        for a_idx in acceptors:
            if a_idx == d_idx or dist_mat[d_idx][a_idx] < IMHB_MIN_GRAPH_BONDS:
                continue
            p_a = coords[a_idx]
            vx, vy, vz = p_a[0] - p_h[0], p_a[1] - p_h[1], p_a[2] - p_h[2]
            ha_dist = math.sqrt(vx * vx + vy * vy + vz * vz)
            if ha_dist > IMHB_MAX_HA_DIST_A or ha_dist < 1e-6:
                continue
            dx, dy, dz = p_a[0] - p_d[0], p_a[1] - p_d[1], p_a[2] - p_d[2]
            da_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if da_dist > IMHB_MAX_DA_DIST_A:
                continue
            cos_ang = max(-1.0, min(1.0, (u_x * vx + u_y * vy + u_z * vz) / (u_norm * ha_dist)))
            if math.degrees(math.acos(cos_ang)) >= IMHB_MIN_DHA_ANGLE_DEG:
                imhb_pairs += 1
                shielded_donor_h.add(h_idx)
                if is_amide:
                    shielded_amide_nh_h.add(h_idx)

    # Note: 3D-PSA here is the solvent-accessible polar surface area in square angstrom (A^2).
    total_sasa = float(rdFreeSASA.CalcSASA(mol, radii, confIdx=conf_id, opts=sasa_opts))
    polar_sasa = sum(float(mol.GetAtomWithIdx(idx).GetProp("SASA")) for idx in polar_atom_indices)
    apolar_sasa = max(0.0, total_sasa - polar_sasa)

    sasa_exposed_amide_nh = 0
    for _, h_idx, is_amide in donors:
        if not is_amide or h_idx in shielded_amide_nh_h:
            continue
        if float(mol.GetAtomWithIdx(h_idx).GetProp("SASA")) > SASA_EXPOSED_H_THRESHOLD_A2:
            sasa_exposed_amide_nh += 1

    amide_shielded_nh = len(shielded_amide_nh_h)
    exposed_amide_nh = max(0, total_amide_nh_h - amide_shielded_nh)
    nh_only_shielded_frac = (amide_shielded_nh / total_amide_nh_h) if total_amide_nh_h > 0 else 1.0
    eff_total_shielded_frac = (
        min(1.0, (n_subst_amide_count + amide_shielded_nh) / total_amide_n) if total_amide_n > 0 else 1.0
    )
    eff_exposed_amide_frac = (exposed_amide_nh / total_amide_n) if total_amide_n > 0 else 0.0
    psa_ratio = (polar_sasa / tpsa_2d) if tpsa_2d > 1e-6 else 0.0
    polar_frac = (polar_sasa / total_sasa) if total_sasa > 1e-6 else 0.0
    rg = float(Descriptors3D.RadiusOfGyration(mol, confId=conf_id))

    return {
        "imhb_count": imhb_pairs,
        "imhb_unique_donor_h": len(shielded_donor_h),
        "amide_nh_imhb_count": amide_shielded_nh,
        "nh_only_imhb_shielded_fraction": nh_only_shielded_frac,
        "effective_total_amide_shielded_fraction": eff_total_shielded_frac,
        "effective_exposed_amide_fraction": eff_exposed_amide_frac,
        "exposed_amide_nh_count": exposed_amide_nh,
        "sasa_exposed_amide_nh_count": sasa_exposed_amide_nh,
        "polar_sasa_A2": polar_sasa,
        "total_sasa_A2": total_sasa,
        "apolar_sasa_A2": apolar_sasa,
        "polar_sasa_fraction": polar_frac,
        "psa_3d_to_2d_tpsa_ratio": psa_ratio,
        "radius_of_gyration_A": rg,
    }


def _prepare_conformer_context(mol: Any) -> dict[str, Any]:
    """Pre-compute topology-level IMHB / SASA context shared across solvent phases."""
    from rdkit import Chem
    from rdkit.Chem import rdFreeSASA, rdMolDescriptors

    amide_n, n_subst_n, _n_me_n = _identify_amide_chemistry(mol)
    donors, acceptors = _identify_donors_and_acceptors(mol, amide_n)
    total_amide_n = len(amide_n)
    n_subst_count = len(n_subst_n)
    total_amide_nh_h = sum(1 for _, _, is_amide in donors if is_amide)
    dist_mat = Chem.GetDistanceMatrix(mol)
    radii = list(rdFreeSASA.classifyAtoms(mol))
    sasa_opts = rdFreeSASA.SASAOpts(
        rdFreeSASA.SASAAlgorithm.ShrakeRupley, rdFreeSASA.SASAClassifier.Protor
    )
    polar_atom_indices: set[int] = {
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() in (7, 8)
        or (atom.GetAtomicNum() == 1 and any(nb.GetAtomicNum() in (7, 8) for nb in atom.GetNeighbors()))
    }
    tpsa_2d = float(rdMolDescriptors.CalcTPSA(mol))
    return {
        "donors": donors,
        "acceptors": acceptors,
        "dist_mat": dist_mat,
        "radii": radii,
        "sasa_opts": sasa_opts,
        "polar_atom_indices": polar_atom_indices,
        "total_amide_n": total_amide_n,
        "n_subst_count": n_subst_count,
        "total_amide_nh_h": total_amide_nh_h,
        "tpsa_2d": tpsa_2d,
    }


def _conformer_metrics(mol: Any, conf_id: int, ctx: dict[str, Any]) -> dict[str, Any]:
    return _analyze_conformer(
        mol,
        conf_id,
        ctx["donors"],
        ctx["acceptors"],
        ctx["dist_mat"],
        ctx["radii"],
        ctx["sasa_opts"],
        ctx["polar_atom_indices"],
        ctx["total_amide_n"],
        ctx["n_subst_count"],
        ctx["total_amide_nh_h"],
        ctx["tpsa_2d"],
    )


def _boltzmann_phase_summary(
    entries: list[tuple[float, dict[str, Any]]],
    energy_window_kcal: float,
) -> dict[str, Any]:
    """Boltzmann-weight conformer metrics within ``energy_window_kcal`` of the phase minimum."""
    if not entries:
        raise ValueError("Cannot summarise an empty Boltzmann ensemble.")
    entries_sorted = sorted(entries, key=lambda x: x[0])
    e_min = entries_sorted[0][0]
    in_win = [(e, m) for e, m in entries_sorted if (e - e_min) <= energy_window_kcal]
    if not in_win:
        in_win = [entries_sorted[0]]
    raw_w = [math.exp(-(e - e_min) / RT_KCAL_MOL_298K) for e, _ in in_win]
    z = sum(raw_w)
    ws = [w / z for w in raw_w]

    def _bm(key: str, digits: int = 3) -> float:
        return round(sum(w * m[key] for (_, m), w in zip(in_win, ws)), digits)

    g_eff = _effective_free_energy([e for e, _ in entries])
    return {
        "polar_sasa_A2": _bm("polar_sasa_A2", 2),
        "total_sasa_A2": _bm("total_sasa_A2", 2),
        "apolar_sasa_A2": _bm("apolar_sasa_A2", 2),
        "polar_sasa_fraction": _bm("polar_sasa_fraction", 4),
        "imhb_count_mean": _bm("imhb_count", 3),
        "imhb_unique_donor_h_mean": _bm("imhb_unique_donor_h", 3),
        "amide_nh_imhb_count_mean": _bm("amide_nh_imhb_count", 3),
        "effective_total_amide_shielded_fraction": _bm("effective_total_amide_shielded_fraction", 4),
        "exposed_amide_nh_count_mean": _bm("exposed_amide_nh_count", 3),
        "radius_of_gyration_A": _bm("radius_of_gyration_A", 3),
        "imhb_max": int(max(m["imhb_count"] for _, m in in_win)),
        "effective_free_energy_kcal": round(g_eff, 3),
        "num_in_window": len(in_win),
        "num_total": len(entries),
    }


def _effective_free_energy(energies: list[float]) -> float:
    e_min = min(energies)
    return e_min - RT_KCAL_MOL_298K * math.log(sum(math.exp(-(e - e_min) / RT_KCAL_MOL_298K) for e in energies))


def _mmff_phase_ensemble(
    base_mol: Any,
    conf_ids: list[int],
    dielectric: float,
    ctx: dict[str, Any],
    max_iters: int = 250,
) -> tuple[list[tuple[float, dict[str, Any]]], list[int]]:
    """Minimise every conformer in a fixed-dielectric MMFF94 phase and score its 3D metrics.

    Returns ``(entries, imhb_per_conf)`` where ``entries`` is ``[(energy_kcal, metrics), ...]``
    sorted by conformer order and ``imhb_per_conf`` aligns 1:1 with ``conf_ids``.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    env_mol = Chem.Mol(base_mol)
    props = AllChem.MMFFGetMoleculeProperties(env_mol, mmffVariant="MMFF94")
    entries: list[tuple[float, dict[str, Any]]] = []
    imhb_per_conf: list[int] = []
    if props is None:
        return [], []

    props.SetMMFFDielectricConstant(float(dielectric))
    for cid in conf_ids:
        ff = AllChem.MMFFGetMoleculeForceField(env_mol, props, confId=cid)
        if ff is None:
            continue
        try:
            ff.Minimize(maxIts=int(max_iters))
            e_val = float(ff.CalcEnergy())
        except Exception:  # pragma: no cover - RDKit FF failure is molecule-specific
            continue
        if not math.isfinite(e_val):
            continue
        metrics = _conformer_metrics(env_mol, cid, ctx)
        entries.append((e_val, metrics))
        imhb_per_conf.append(int(metrics["imhb_count"]))
    return entries, imhb_per_conf


def _uff_phase_ensemble(
    base_mol: Any,
    conf_ids: list[int],
    ctx: dict[str, Any],
) -> tuple[list[tuple[float, dict[str, Any]]], list[int]]:
    """Pure-steric UFF fallback ensemble (same geometry pool for both dielectrics)."""
    from rdkit.Chem import AllChem

    entries: list[tuple[float, dict[str, Any]]] = []
    imhb_per_conf: list[int] = []
    for cid in conf_ids:
        ff = AllChem.UFFGetMoleculeForceField(base_mol, confId=cid)
        if ff is None:
            continue
        try:
            ff.Minimize(maxIts=150)
            e_val = float(ff.CalcEnergy())
        except Exception:  # pragma: no cover
            continue
        if not math.isfinite(e_val):
            continue
        metrics = _conformer_metrics(base_mol, cid, ctx)
        entries.append((e_val, metrics))
        imhb_per_conf.append(int(metrics["imhb_count"]))
    return entries, imhb_per_conf


def _xtb_phase_ensemble(
    xtb_bin: str,
    base_mol: Any,
    conf_ids: list[int],
    ctx: dict[str, Any],
    solvents: list[str],
) -> dict[str, list[tuple[float, dict[str, Any]]]]:
    """GFN2-xTB ALPB single-point energies per solvent on the shared UFF-relaxed pool.

    Only conformers that produced a finite energy in *every* requested solvent are kept, so
    the per-solvent entry lists stay aligned 1:1 (enabling paired IMHB switch counting).
    """
    import copy as _copy

    from rdkit import Chem

    charge = int(Chem.GetFormalCharge(base_mol))
    jobs = [(cid, solv) for cid in conf_ids for solv in solvents]
    with ThreadPoolExecutor(max_workers=min(DEFAULT_THREADS, max(1, len(jobs)))) as pool:
        results = list(pool.map(lambda j: _xtb_gfn2_alpb_single_point(xtb_bin, base_mol, j[0], charge, j[1]), jobs))
    out: dict[str, list[tuple[float, dict[str, Any]]]] = {s: [] for s in solvents}
    n_solv = len(solvents)
    for idx, cid in enumerate(conf_ids):
        chunk = results[n_solv * idx : n_solv * (idx + 1)]
        if not all(e is not None and math.isfinite(float(e)) for e, _ in chunk):
            continue
        # SASA writes per-atom "SASA" atom props; copy so each phase owns its own metrics dict
        metrics = _conformer_metrics(base_mol, cid, ctx)
        for s_idx, solv in enumerate(solvents):
            e_val, _ = chunk[s_idx]
            out[solv].append((float(e_val), _copy.deepcopy(metrics)))
    return out


def score_chameleonicity_physics(
    metrics: dict[str, Any],
    *,
    delta_min: float = PROXY_DELTA_3D_PSA_MIN_A2,
    closed_psa_max: float = PROXY_CLOSED_PSA_MAX_A2,
) -> dict[str, float]:
    """Transparent physics-only chameleonicity proxy score in [0, 1].

    Mirrors the chameleonic axes of the cyclic-peptide 4D-IMHB reward (Delta-3D-PSA margin,
    low-dielectric closed-state 3D-PSA shielding, and IMHB modulator) **without** any
    permeability ML term.  This is a physics proxy, not an experimental PAMPA/Caco-2 claim.
    """
    delta = float(metrics.get("delta_3d_psa_A2", 0.0))
    if metrics.get("hexane_3d_psa_A2") is not None:
        closed_psa = float(metrics["hexane_3d_psa_A2"])
    else:
        closed_psa = float(metrics.get("3d_psa_closed_A2", 0.0))
    imhb_closed_max = float(metrics.get("imhb_max_closed", metrics.get("imhb_count_closed_mean", 0.0)))
    f_delta = _sigmoid((delta - float(delta_min)) / 6.0)
    f_shield = _sigmoid((float(closed_psa_max) - closed_psa) / 20.0)
    f_imhb = 0.85 + 0.15 * min(1.0, max(0.0, imhb_closed_max) / 2.0)
    score = (f_delta ** 0.35) * (f_shield ** 0.25) * f_imhb
    return {
        "chameleonicity_proxy_score": round(float(min(1.0, max(0.0, score))), 4),
        "f_delta_3d_psa": round(float(f_delta), 4),
        "f_closed_psa_shielding": round(float(f_shield), 4),
        "f_imhb": round(float(f_imhb), 4),
    }


def _compute_uncached(
    mol_2d: Any,
    canonical: str,
    *,
    num_conformers: int,
    energy_window_kcal: float,
    random_seed: int,
    backend: str,
    apolar_solvent: str,
    include_hexane: bool,
) -> dict[str, Any]:
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors

    rings = [list(r) for r in Chem.GetSymmSSSR(mol_2d)]
    largest_ring = max(map(len, rings), default=0)
    is_macrocycle = largest_ring >= 8

    mol_h, valid_cids, used_random_coords = _embed_uff_pool(mol_2d, num_conformers, random_seed)
    ctx = _prepare_conformer_context(mol_h)
    tpsa_2d = float(rdMolDescriptors.CalcTPSA(mol_2d))

    xtb_bin = _resolve_xtb_bin()
    if backend == "auto":
        effective_backend = "xtb_gfn2_alpb" if xtb_bin is not None else "rdkit_mmff_dielectric"
    else:
        effective_backend = backend
    if effective_backend == "xtb_gfn2_alpb" and xtb_bin is None:
        raise RuntimeError(
            "backend='xtb_gfn2_alpb' requested but the 'xtb' binary was not found on PATH. "
            "Install xtb / GFN2-xTB or use backend='rdkit_mmff_dielectric'."
        )

    solvents = ["water", apolar_solvent]
    if include_hexane and "hexane" not in solvents:
        solvents.append("hexane")

    relaxation = "rdkit-mmff94-dielectric-minimisation"
    backend_label = "rdkit-mmff94-dielectric"
    phase_entries: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    phase_imhb: dict[str, list[int]] = {}

    if effective_backend == "xtb_gfn2_alpb":
        assert xtb_bin is not None
        phase_entries = _xtb_phase_ensemble(xtb_bin, mol_h, valid_cids, ctx, solvents)
        if not phase_entries["water"] or not phase_entries[apolar_solvent]:
            raise RuntimeError("GFN2-xTB ALPB single-point scoring failed for all conformers.")
        # Entry lists are aligned 1:1 across solvents (same conformer ordering & metrics)
        for solv in solvents:
            phase_imhb[solv] = [int(m["imhb_count"]) for _, m in phase_entries[solv]]
        relaxation = "uff-steric-relaxation+xtb-gfn2-alpb-single-point"
        backend_label = "xtb-gfn2-alpb"
    else:
        water_entries, water_imhb = _mmff_phase_ensemble(mol_h, valid_cids, DIELECTRIC_WATER, ctx)
        apolar_entries, apolar_imhb = _mmff_phase_ensemble(
            mol_h, valid_cids, SOLVENT_DIELECTRIC[apolar_solvent], ctx
        )
        if water_entries and apolar_entries:
            phase_entries["water"] = water_entries
            phase_imhb["water"] = water_imhb
            phase_entries[apolar_solvent] = apolar_entries
            phase_imhb[apolar_solvent] = apolar_imhb
        else:
            # Pure-steric UFF fallback: identical geometry pool, no dielectric screening possible
            uff_entries, uff_imhb = _uff_phase_ensemble(mol_h, valid_cids, ctx)
            if not uff_entries:
                raise ValueError("No valid conformer could be scored for this molecule.")
            for solv in solvents:
                phase_entries[solv] = [(e, m) for e, m in uff_entries]
                phase_imhb[solv] = list(uff_imhb)
            relaxation = "uff-steric-relaxation"
            backend_label = "rdkit-uff-steric-fallback"

        if include_hexane and "hexane" in solvents and apolar_solvent != "hexane":
            if backend_label == "rdkit-mmff94-dielectric":
                hex_entries, hex_imhb = _mmff_phase_ensemble(mol_h, valid_cids, DIELECTRIC_HEXANE, ctx)
                if hex_entries:
                    phase_entries["hexane"] = hex_entries
                    phase_imhb["hexane"] = hex_imhb
            elif "hexane" not in phase_entries:
                phase_entries["hexane"] = list(phase_entries[apolar_solvent])
                phase_imhb["hexane"] = list(phase_imhb[apolar_solvent])

    open_boltz = _boltzmann_phase_summary(phase_entries["water"], energy_window_kcal)
    closed_boltz = _boltzmann_phase_summary(phase_entries[apolar_solvent], energy_window_kcal)

    psa_open = float(open_boltz["polar_sasa_A2"])
    psa_closed = float(closed_boltz["polar_sasa_A2"])
    delta_psa = round(psa_open - psa_closed, 2)

    # IMHB switch count: paired conformers (same embedded geometry index) where the apolar phase
    # gains at least one IMHB relative to the polar phase.
    n_pairs = min(len(phase_imhb["water"]), len(phase_imhb[apolar_solvent]))
    imhb_switch_count = sum(
        1 for i in range(n_pairs) if phase_imhb[apolar_solvent][i] > phase_imhb["water"][i]
    )
    imhb_switch_ratio = round(imhb_switch_count / max(1, n_pairs), 4)

    hexane_psa = None
    delta_psa_hexane = None
    if "hexane" in phase_entries:
        hex_boltz = _boltzmann_phase_summary(phase_entries["hexane"], energy_window_kcal)
        hexane_psa = float(hex_boltz["polar_sasa_A2"])
        delta_psa_hexane = round(psa_open - hexane_psa, 2)
    else:
        hex_boltz = None

    dg_transfer = round(float(closed_boltz["effective_free_energy_kcal"]) - float(open_boltz["effective_free_energy_kcal"]), 3)
    dg_transfer_hexane = (
        round(float(hex_boltz["effective_free_energy_kcal"]) - float(open_boltz["effective_free_energy_kcal"]), 3)
        if hex_boltz is not None
        else None
    )

    imhb_max_closed = max(
        [int(m["imhb_count"]) for _, m in phase_entries[apolar_solvent]] or [0]
    )
    rg_open = float(open_boltz["radius_of_gyration_A"])
    rg_closed = float(closed_boltz["radius_of_gyration_A"])

    body: dict[str, Any] = {
        "status": "ok",
        "tool": "compute_macrocycle_chameleonicity",
        "version": VERSION,
        "rdkit_version": rdBase.rdkitVersion,
        "canonical_smiles": canonical,
        "is_macrocycle": bool(is_macrocycle),
        "largest_ring_size": int(largest_ring),
        "backend": backend_label,
        "polar_solvent": "water",
        "apolar_solvent": apolar_solvent,
        "3d_psa_open_A2": round(psa_open, 2),
        "3d_psa_closed_A2": round(psa_closed, 2),
        "delta_3d_psa_A2": delta_psa,
        "imhb_switch_count": int(imhb_switch_count),
        "imhb_switch_ratio": imhb_switch_ratio,
        "imhb_count_open_mean": float(open_boltz["imhb_count_mean"]),
        "imhb_count_closed_mean": float(closed_boltz["imhb_count_mean"]),
        "imhb_max_closed": int(imhb_max_closed),
        "radius_of_gyration_open_A": round(rg_open, 3),
        "radius_of_gyration_closed_A": round(rg_closed, 3),
        "delta_radius_of_gyration_A": round(rg_open - rg_closed, 3),
        "hexane_3d_psa_A2": round(hexane_psa, 2) if hexane_psa is not None else None,
        "delta_3d_psa_water_minus_hexane_A2": delta_psa_hexane,
        "solvent_contrast": {
            "backend": backend_label,
            "dg_transfer_water_to_apolar_kcal": dg_transfer,
            "dg_transfer_per_heavy_atom_kcal": round(dg_transfer / max(1, mol_2d.GetNumHeavyAtoms()), 4),
            "dg_transfer_water_to_hexane_kcal": dg_transfer_hexane,
            "water_phase_imhb_count_mean": float(open_boltz["imhb_count_mean"]),
            "apolar_phase_imhb_count_mean": float(closed_boltz["imhb_count_mean"]),
            "chameleonic_polar_sasa_drop_water_to_apolar_A2": delta_psa,
        },
        "descriptors_2d_ref": {
            "TPSA_2D_A2": round(tpsa_2d, 2),
            "HeavyAtomCount": int(mol_2d.GetNumHeavyAtoms()),
            "LargestSymmSSSRRingSize": int(largest_ring),
        },
        "open_state_boltzmann": open_boltz,
        "closed_state_boltzmann": closed_boltz,
        "ensemble": {
            "embedding": "ETKDGv3(useMacrocycleTorsions=True)",
            "relaxation": relaxation,
            "solvation_backend": backend_label,
            "used_random_coords_fallback": bool(used_random_coords),
            "random_seed": random_seed,
            "num_requested": num_conformers,
            "num_valid": len(valid_cids),
            "num_scored_open": len(phase_entries["water"]),
            "num_scored_closed": len(phase_entries[apolar_solvent]),
            "energy_window_kcal": energy_window_kcal,
            "include_hexane": bool(include_hexane),
        },
        "criteria": {
            "dielectric_water": DIELECTRIC_WATER,
            "dielectric_apolar": SOLVENT_DIELECTRIC[apolar_solvent],
            "dielectric_hexane": DIELECTRIC_HEXANE,
            "boltzmann_temperature_K": 298.15,
            "sasa_algorithm": "rdFreeSASA ShrakeRupley (Protor radii)",
            "imhb_definition": "H..A <= 2.5 A, D..A <= 3.5 A, D-H..A >= 120 deg, >= 3 graph bonds",
            "proxy_delta_3d_psa_min_A2": PROXY_DELTA_3D_PSA_MIN_A2,
            "proxy_closed_psa_max_A2": PROXY_CLOSED_PSA_MAX_A2,
        },
        "limitations": [
            "Physically interpretable dual-dielectric / implicit-solvent conformer ensemble; not a direct experimental PAMPA/Caco-2 measurement.",
            "RDKit baseline uses MMFF94 minimisation with constant dielectric screening; GFN2-xTB ALPB single points improve solvation energetics when xtb is installed.",
            "Implicit solvent models do not capture active efflux (P-gp), paracellular transport, or kinetic conformational barriers.",
        ],
    }
    body["physics_score"] = score_chameleonicity_physics(body)
    return body


def compute_macrocycle_chameleonicity(
    smiles: str,
    *,
    num_conformers: int = DEFAULT_NUM_CONFORMERS,
    energy_window_kcal: float = DEFAULT_ENERGY_WINDOW_KCAL,
    random_seed: int = DEFAULT_RANDOM_SEED,
    backend: str = "rdkit_mmff_dielectric",
    apolar_solvent: str = "chcl3",
    include_hexane: bool = False,
) -> dict[str, Any]:
    """Compute dual-solvent 3D-PSA chameleonicity descriptors for one cyclic/macrocyclic peptide.

    Parameters
    ----------
    smiles:
        Explicit (isomeric) SMILES of a single connected molecule.
    num_conformers:
        Number of ETKDGv3 conformers (1-64, default 16).
    energy_window_kcal:
        Boltzmann energy window above the phase minimum (0.5-20 kcal/mol, default 5.0).
    random_seed:
        Deterministic ETKDGv3 seed (default 20260401).
    backend:
        ``"rdkit_mmff_dielectric"`` (default, CPU RDKit baseline), ``"xtb_gfn2_alpb"``
        (requires ``xtb``, fails closed if absent), or ``"auto"`` (prefers xtb when present).
    apolar_solvent:
        ``"chcl3"`` (default) or ``"hexane"``.
    include_hexane:
        Also evaluate a hexane phase for ``hexane_3d_psa_A2``.

    Raises
    ------
    ValueError
        On invalid chemistry or invalid arguments (fail-closed).
    RuntimeError
        When an explicitly requested ``xtb`` backend is unavailable or fails.
    """
    (
        smiles_s,
        n_conf,
        e_win,
        seed,
        backend_s,
        apolar_s,
        inc_hex,
    ) = _validate_inputs(
        smiles, num_conformers, energy_window_kcal, random_seed, backend, apolar_solvent, include_hexane
    )
    mol_2d, canonical = _parse_molecule(smiles_s)

    cache_key = (canonical, n_conf, round(e_win, 4), seed, backend_s, apolar_s, inc_hex)
    with _CACHE_LOCK:
        cached = _RESULT_CACHE.get(cache_key)
        if cached is not None:
            _RESULT_CACHE.move_to_end(cache_key)
            base_body = copy.deepcopy(cached)
        else:
            base_body = None

    if base_body is None:
        computed = _compute_uncached(
            mol_2d,
            canonical,
            num_conformers=n_conf,
            energy_window_kcal=e_win,
            random_seed=seed,
            backend=backend_s,
            apolar_solvent=apolar_s,
            include_hexane=inc_hex,
        )
        with _CACHE_LOCK:
            _RESULT_CACHE[cache_key] = copy.deepcopy(computed)
            _RESULT_CACHE.move_to_end(cache_key)
            while len(_RESULT_CACHE) > MAX_CACHE_ENTRIES:
                _RESULT_CACHE.popitem(last=False)
        base_body = computed

    base_body["source_smiles_sha256"] = hashlib.sha256(smiles_s.encode()).hexdigest()
    # evidence id is deterministic over the canonical physics content (exclude the raw input hash so
    # equivalent SMILES spellings share the same physics evidence id)
    content_for_id = {k: v for k, v in base_body.items() if k not in ("source_smiles_sha256", "evidence_id")}
    base_body["evidence_id"] = "calculation:sha256:" + hashlib.sha256(
        json.dumps(content_for_id, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    return base_body


# Backwards-friendly short alias
compute_chameleonicity = compute_macrocycle_chameleonicity


# ---------------------------------------------------------------------------
# CycPeptMPDB PAMPA benchmark correlation (Spearman rho / R^2)
# ---------------------------------------------------------------------------
def load_pampa_dataset(csv_path: str | Path, *, max_records: int | None = None) -> list[dict[str, Any]]:
    """Load SMILES + PAMPA log P_app records from CycPeptMPDB assay or CPMP split CSV files.

    Supports:
    - ``CycPeptMPDB_Peptide_Assay_PAMPA.csv`` (columns ``SMILES`` and ``PAMPA``)
    - CPMP split files (``pampa_train/val/test.csv`` with columns ``smiles`` and ``y``)
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"PAMPA dataset not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return []
        fields = set(reader.fieldnames)
        if "SMILES" in fields and "PAMPA" in fields:
            smiles_col, y_col = "SMILES", "PAMPA"
        elif "smiles" in fields and "y" in fields:
            smiles_col, y_col = "smiles", "y"
        else:
            raise ValueError(
                f"Unrecognised PAMPA CSV schema in {path.name}: expected SMILES/PAMPA or smiles/y columns."
            )
        id_col = next((c for c in ("CycPeptMPDB_ID", "id", "ID") if c in fields), None)
        for row in reader:
            smi = (row.get(smiles_col) or "").strip()
            raw_y = (row.get(y_col) or "").strip()
            if not smi or not raw_y:
                continue
            try:
                y_val = float(raw_y)
            except ValueError:
                continue
            if not math.isfinite(y_val):
                continue
            rec: dict[str, Any] = {"smiles": smi, "pampa_log_papp": y_val}
            if id_col is not None:
                rec["id"] = (row.get(id_col) or "").strip()
            records.append(rec)
            if max_records is not None and len(records) >= int(max_records):
                break
    return records


def _average_ranks(values: list[float]) -> list[float]:
    """Tie-aware average ranks (1-based) without external dependencies."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _pearson_r(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 1e-12 or syy <= 1e-12:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def _spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    return _pearson_r(_average_ranks(xs), _average_ranks(ys))


def benchmark_pampa_correlation(
    records: list[dict[str, Any]] | str | Path,
    *,
    metric: str = "delta_3d_psa_A2",
    num_conformers: int = 8,
    energy_window_kcal: float = DEFAULT_ENERGY_WINDOW_KCAL,
    random_seed: int = DEFAULT_RANDOM_SEED,
    backend: str = "rdkit_mmff_dielectric",
    apolar_solvent: str = "chcl3",
    include_hexane: bool = False,
    max_records: int | None = None,
) -> dict[str, Any]:
    """Benchmark one chameleonicity descriptor against CycPeptMPDB PAMPA log P_app.

    Parameters
    ----------
    records:
        Either a list of ``{"smiles": ..., "pampa_log_papp": ...}`` dicts, or a path to a
        CycPeptMPDB / CPMP PAMPA CSV file (parsed via :func:`load_pampa_dataset`).
    metric:
        Chameleonicity output field to correlate (default ``delta_3d_psa_A2``; also e.g.
        ``3d_psa_closed_A2``, ``3d_psa_open_A2``, ``imhb_switch_count``).

    Returns
    -------
    dict with ``n_records``, ``n_scored``, ``n_failed``, ``metric``, ``spearman_rho``,
    ``pearson_r``, ``r2`` (squared Pearson r of the single-descriptor linear fit), and
    ``per_record`` samples.  Correlation is *not* an experimental claim for any single molecule.
    """
    if isinstance(records, (str, Path)):
        recs = load_pampa_dataset(records, max_records=max_records)
    else:
        recs = list(records)
        if max_records is not None:
            recs = recs[: int(max_records)]

    xs: list[float] = []
    ys: list[float] = []
    n_failed = 0
    failed_examples: list[str] = []
    for rec in recs:
        smi = rec.get("smiles")
        y_raw = rec.get("pampa_log_papp", rec.get("y"))
        if not smi or y_raw is None:
            n_failed += 1
            continue
        try:
            y_val = float(y_raw)
        except (TypeError, ValueError):
            n_failed += 1
            continue
        try:
            out = compute_macrocycle_chameleonicity(
                str(smi),
                num_conformers=num_conformers,
                energy_window_kcal=energy_window_kcal,
                random_seed=random_seed,
                backend=backend,
                apolar_solvent=apolar_solvent,
                include_hexane=include_hexane,
            )
        except (ValueError, RuntimeError) as exc:
            n_failed += 1
            if len(failed_examples) < 5:
                failed_examples.append(f"{str(smi)[:40]}...: {exc}")
            continue
        val = out.get(metric)
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            n_failed += 1
            continue
        xs.append(float(val))
        ys.append(y_val)

    pearson = _pearson_r(xs, ys)
    spearman = _spearman_rho(xs, ys)
    r2 = round(pearson * pearson, 4) if pearson is not None else None
    return {
        "metric": metric,
        "n_records": len(recs),
        "n_scored": len(xs),
        "n_failed": int(n_failed),
        "spearman_rho": round(spearman, 4) if spearman is not None else None,
        "pearson_r": round(pearson, 4) if pearson is not None else None,
        "r2": r2,
        "failed_examples": failed_examples,
        "backend": backend,
        "num_conformers": int(num_conformers),
        "limitations": [
            "Correlation against CycPeptMPDB PAMPA log P_app is a benchmark statistic, not a molecule-level experimental permeability claim.",
            "CycPeptMPDB PAMPA values are experimental log P_app (10^-6 cm/s); higher (less negative) is more permeable.",
        ],
    }
